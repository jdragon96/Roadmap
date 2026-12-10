# 6장. 3D instance 분할

> **이 장의 목표**: 이 장을 다 읽으면 semantic·instance·panoptic 분할을 구분하고, offset 투표 후 반경 군집화(bottom-up), 3D box 후 mask(top-down), query와 Hungarian matching(query 기반) 세 계열의 계산을 작은 예제로 손으로 해 볼 수 있습니다.
>
> **선수 장**: [2장 치아 해부와 FDI 번호](02_FDINumbering.md), [5장 graph와 mesh 신경망](05_GraphMeshNets.md) · **소요 시간**: 약 60분 · **난이도**: ★★★

## 0. 먼저 풀어 보기

**문제 0-1.** 운동장에 학생들이 반별로 서 있는데, 반과 반 사이에 틈이 거의 없습니다. 위에서 사진을 찍어 "반이 몇 개인지" 세려고 합니다. 학생들에게 "각자 자기 반 반장 쪽으로 세 걸음 걸어가세요"라고 한 뒤 다시 찍으면 무엇이 쉬워질까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

반마다 학생들이 반장 주위로 모이면서 반 사이에 빈 공간이 생겨, 무리를 세기 쉬워집니다. 이것이 PointGroup의 offset 투표입니다. 점마다 "자기 instance 중심까지의 벡터"를 예측해 그만큼 옮기면, 붙어 있던 치아들이 중심 주위로 뭉치면서 사이가 벌어집니다(3.2절).

</details>

**문제 0-2.** 예측 상자 3개와 정답 3개를 짝지으려 합니다. 매번 "남은 것 중 가장 잘 맞는 짝"부터 고르면 항상 전체가 가장 잘 맞는 짝짓기가 될까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

아닙니다. 처음에 가장 좋은 짝을 고르면 남은 것들이 나쁜 짝만 갖게 될 수 있습니다. 예제 5-2에서 이런 greedy 방식은 총비용 1.3, 최적 짝짓기는 0.7입니다. 전체 합을 최소로 하는 짝짓기를 찾는 문제가 할당 문제이고, Hungarian 알고리즘이 이를 정확히 풉니다(3.4절).

</details>

## 1. 한 장으로 보기

```mermaid
flowchart TD
    A["IOS 점 집합<br/>backbone으로 점별 특징"] --> B{"instance를 어떻게 만드나"}
    B -->|"bottom-up"| C["점별 semantic + 중심 offset"]
    C --> C2["Q = P + offset<br/>반경 r로 군집화"]
    C2 --> C3["점수 매기기 + NMS<br/>(PointGroup, SoftGroup)"]
    B -->|"top-down"| D["3D box 후보 검출"]
    D --> D2["box 안 점에 이진 mask<br/>(Mask-MCNet)"]
    B -->|"query 기반"| E["학습되는 query M개"]
    E --> E2["query와 점 특징 내적 = mask<br/>+ 클래스"]
    E2 --> E3["학습: Hungarian matching<br/>예측 mask와 정답 1:1<br/>(Mask3D, OneFormer3D)"]
    C3 --> F["치아 instance + FDI 번호"]
    D2 --> F
    E3 --> F
    F --> G["치아 사전지식으로 정리<br/>최대 16개/악궁, 치열 순서"]
```

## 2. 직관

**비유 1: 사진 속 사람 세기.** "사람 영역을 칠하기"(semantic)는 쉬워도, 서로 어깨를 맞댄 사람들을 "한 명씩 나누기"(instance)는 어렵습니다. 방법은 세 가지입니다. ① 얼굴(중심)을 먼저 찾고 각 픽셀을 가까운 얼굴에 붙이거나(bottom-up), ② 사람마다 상자를 그린 뒤 상자 안을 칠하거나(top-down), ③ "사람 1번 담당", "사람 2번 담당"처럼 칸을 여러 개 만들어 각 칸이 한 사람을 통째로 칠하게 합니다(query 기반).

- **맞는 부분**: 세 계열의 사고방식이 정확히 이렇습니다.
- **틀리는 부분**: query 기반에서 "1번 칸"이 미리 특정 사람에게 정해져 있지 않습니다. 학습 때마다 어떤 칸이 어떤 정답과 짝인지 매번 새로 정합니다(Hungarian matching). 반면 치아는 FDI 번호라는 정해진 자리가 있어서, 칸을 번호에 고정하는 설계도 가능합니다(연습문제 8-7).

**비유 2: 짝 맞추기 시험.** 학생 3명에게 과제 3개를 하나씩 줄 때, 학생마다 과제별 예상 실수 점수가 있습니다. 전체 실수 합이 가장 작게 배정하는 것이 목표입니다. 이 배정이 Hungarian matching이고, "누가 어느 과제를 맡았는가"가 정해진 뒤에야 각자의 성적(손실)을 매길 수 있습니다.

정확히 말하면, 3D instance 분할은 **점 집합을 "어느 물체에 속하는가"로 나누고 물체마다 클래스를 붙이는 문제**이며, 출력 instance의 개수와 순서가 정해져 있지 않기 때문에 군집화나 matching 같은 별도 장치가 필요합니다.

## 3. 개념 설명

### 3.1 semantic, instance, panoptic

- **왜 필요한가**: 로봇이 "36번 치아"에 작업하려면 "치아인가"가 아니라 "어느 치아인가"를 알아야 합니다. 출력 형태가 다르면 손실과 평가도 달라집니다.
- **무엇인가**: **semantic 분할**은 점마다 클래스 하나를 붙입니다. 같은 클래스의 두 물체는 구분하지 않습니다. **instance 분할**은 물체 하나하나를 나누고 각각에 클래스를 붙입니다. 벽·바닥처럼 셀 수 없는 배경(stuff)은 보통 제외합니다. **panoptic 분할**은 둘을 합쳐, 모든 점에 클래스를 주고 셀 수 있는 물체(thing)에는 instance 번호까지 줍니다.
- **어떻게 하나**: IOS에서는 잇몸이 stuff, 치아가 thing입니다. FDI 번호 32개를 semantic 클래스로 두면 semantic 분할만으로도 치아가 나뉘는 것처럼 보이지만, 같은 번호가 두 군데 나오거나 한 치아가 두 번호로 쪼개지는 오류를 막을 장치가 없습니다. 그래서 많은 IOS 방법은 "치아/잇몸 + instance"를 먼저 구하고 번호는 instance 단위로 붙입니다(→ [8장](08_ToothSegPipelines.md)). 실제로 [TSGCNet](../2021/2021_Zhang_TSGCNet.md)과 [CrossTooth](../2025/2025_CrossTooth.md)(2025, CVPR)는 semantic만 하고, [3DTeethSeg'22](../2023/2023_BenHamadou_3DTeethSeg22.md)는 instance + FDI 번호를 평가합니다.

### 3.2 bottom-up: offset 투표와 군집화 (PointGroup, SoftGroup)

- **왜 필요한가**: 같은 클래스 점을 원래 좌표에서 "가까운 것끼리" 묶으면 붙어 있는 물체가 한 덩어리가 됩니다. IOS에서는 이웃 치아가 접촉점에서 맞닿고 모든 치아가 잇몸으로 이어져 있어서, 원래 좌표 묶기는 치열 전체를 하나로 만들기 쉽습니다.
- **무엇인가**: [PointGroup](../2020/2020_Jiang_PointGroup.md)(Jiang et al., CVPR 2020)은 점마다 semantic 라벨과 **자기 instance 중심까지의 3D offset** $o_i$를 예측합니다. 점을 $q_i = x_i + o_i$로 옮기면 같은 instance 점들이 중심 근처로 모이고 instance 사이에 틈이 생깁니다. 군집화는 원래 좌표 P와 이동 좌표 Q 두 집합에서 각각 "반경 $r$ 안의 같은 라벨 점을 BFS로 잇기"를 하고(dual-set), 두 쪽 후보를 모두 모아 ScoreNet이 후보별 품질(GT와의 IoU)을 점수화한 뒤 NMS로 중복을 지웁니다. 리뷰에 따르면 ScanNet val에서 P만 쓰면 AP50 50.7, Q만 52.9, 둘 다 56.9입니다(기본 $r$ = 3 cm, 최소 50점, NMS IoU 0.3).
- **어떻게 하나**: PointGroup은 hard 라벨(argmax)로 묶기 때문에, 한 물체 일부의 클래스가 틀리면 그 부분이 떨어져 나갑니다. [SoftGroup](../2022/2022_Vu_SoftGroup.md)(Vu et al., CVPR 2022)은 클래스별로 "점수가 $\tau = 0.2$를 넘는 점"을 모두 후보에 넣는 **soft grouping**으로 한 점이 여러 클래스 후보에 들어가게 하고, 후보마다 작은 네트워크로 instance 분류·mask·mask 점수를 다시 예측하는 **top-down 정제**로 잘못된 후보를 버립니다. IOS로 옮길 때는 반경 같은 값을 mm 단위 치아 크기에 맞춰 다시 정해야 합니다. 3DTeethSeg'22 1위 CGIP도 offset으로 옮긴 점을 DBSCAN으로 묶는 이 계열입니다.

```mermaid
xychart-beta
    title "PointGroup dual-set ablation, ScanNet v2 val AP50"
    x-axis ["P만 군집", "Q만 군집", "P와 Q 둘 다"]
    y-axis "AP50" 40 --> 60
    bar [50.7, 52.9, 56.9]
```

### 3.3 top-down: 3D box를 먼저 찾고 mask (Mask-MCNet)

- **왜 필요한가**: 2D에서 Mask R-CNN이 "상자 검출 → 상자 안 mask"로 성공했습니다. 상자는 물체 하나를 감싸므로, 상자 안에서는 "이 물체인가 아닌가"의 이진 분할만 하면 됩니다.
- **무엇인가**: [Mask-MCNet](../2021/2021_Zanjani_MaskMCNet.md)(Zanjani et al., Neurocomputing 2021)은 이 구조를 IOS point cloud로 옮겼습니다. 표면 점의 특징을 Monte Carlo convolution으로 3D 격자 node(치아 속 빈 공간 포함)에 퍼뜨린 뒤, 3D anchor를 분류·회귀해 치아 box를 찾고 box 안 점에 이진 mask를 예측합니다. 점군을 patch로 잘라 원래 해상도로 처리하고, 겹치는 검출은 DBSCAN으로 치아당 하나로 합칩니다.
- **어떻게 하나**: 리뷰에 따르면 자체 데이터(120 스캔, 5-fold)에서 mIoU 0.98을 보고했지만 스캔당 14.6 s로 느리고, 치아 번호는 출력하지 않습니다. top-down의 약점은 **상자를 놓치면 그 치아 전체를 잃는다**는 것입니다. 중심점을 먼저 찾는 2단계 IOS 방법도 같은 약점이 있어서, 3DTeethSeg'22에서는 치아 누락이 주된 실패 유형이었습니다.

### 3.4 query 기반: Mask3D, OneFormer3D와 Hungarian matching

- **왜 필요한가**: bottom-up은 반경, 최소 점 수, NMS 임계값 같은 손 튜닝 값에 민감하고, 손실도 mask가 아니라 offset 같은 대리 목표에 걸려 있습니다. mask를 직접 예측하고 직접 학습하고 싶습니다.
- **무엇인가**: [Mask3D](../2023/2023_Schult_Mask3D.md)(Schult et al., ICRA 2023)는 instance마다 **query**(학습되는 벡터) 하나를 둡니다. Transformer decoder가 query를 점 특징에 반복해서 attention시키고(→ [9장](09_TransformersSparseConv.md)), 마지막에 query와 점 특징의 내적에 sigmoid를 씌워 0.5를 넘는 점을 그 instance의 mask로 삼습니다. query마다 클래스(배경 "no-object" 포함)도 냅니다. 논문은 query 100개를 씁니다. 학습 때는 예측 100개와 GT instance 몇 개를 **1:1로 짝지어야** 손실을 계산할 수 있으므로, mask·클래스 비용 행렬에 Hungarian 알고리즘을 적용합니다. 짝이 없는 query는 no-object로 학습합니다.
- **어떻게 하나**: Hungarian 알고리즘은 $n \times n$ 할당 문제를 $O(n^3)$에 정확히 풉니다. 이 장에서는 원리를 보려고 모든 순열($n!$개)을 전수 조사합니다. [OneFormer3D](../2024/2024_Kolodiazhnyi_OneFormer3D.md)(Kolodiazhnyi et al., CVPR 2024)는 query를 superpoint 특징으로 초기화해 "query 하나 = superpoint 하나 = GT 하나"의 대응을 이용하는 disentangled matching으로 Hungarian을 없애고, semantic query를 함께 넣어 instance·semantic·panoptic을 한 모델로 풉니다. IOS에서는 [BATISNet](../2025/2025_BATISNet.md)(2025, 프리프린트)이 learnable query 방식을 치아에 적용했습니다.

### 3.5 치아는 왜 특별한가

- **왜 필요한가**: 범용 3D instance 방법은 실내 장면(의자, 책상)을 위해 만들어졌습니다. 치아에는 일반 물체에 없는 강한 사전지식이 있어서, 이를 쓰면 오류를 크게 줄일 수 있습니다.
- **무엇인가**: ① **개수 상한**: 영구치는 악궁당 최대 16개, 전체 32개입니다([2장](02_FDINumbering.md)). ② **순서**: 치아는 치열궁을 따라 FDI 번호 순으로 늘어서 있어서, 번호가 뒤바뀌거나 중복되면 틀린 것입니다. ③ **붙어 있음**: 실내 물체는 사이에 빈 공간이 있다는 가정이 대체로 맞지만, 치아는 접촉점에서 맞닿고 잇몸으로 이어져 있습니다. ④ **크기가 비슷함**: 치아는 대략 수 mm–1 cm 크기의 볼록한 물체라 중심 기반 표현이 잘 맞습니다.
- **어떻게 하나**: ①은 query 수나 군집 수의 상한으로, ②는 치열궁 곡선을 따라 번호를 다시 매기는 후처리(3DTeethSeg'22 3위 IGIP는 이 후처리로 번호 식별 TIR 1위)로, ③은 Q 공간 군집화나 경계 정제로, ④는 중심 offset 예측으로 활용합니다. 반대로 사랑니 결손, 발치, 과잉치, 교정 장치처럼 사전지식이 깨지는 경우도 흔하므로, 규칙을 강제하기보다 "규칙 위반을 경고"로 쓰는 편이 안전합니다.

## 4. 수식

### 4.1 offset 투표와 이동 좌표

$$
o_i^{*} = m_{j(i)} - x_i, \qquad m_j = \frac{1}{|G_j|} \sum_{l \in G_j} x_l, \qquad q_i = x_i + o_i
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `x_i` | i번째 점의 좌표 | mm |
| `G_j` | j번째 정답 instance에 속한 점 집합 | 집합 |
| `m_j` | j번째 instance 중심 (점들의 평균 좌표) | mm |
| `j(i)` | 점 i가 속한 정답 instance 번호 | 정수 |
| `o_i*, o_i` | 정답 offset, 예측 offset | mm, 3차원 |
| `q_i` | 예측 offset으로 옮긴 좌표 (집합 Q) | mm |
| `r` | 군집화 반경 | mm |

**말로 풀면**: 정답 offset은 "내 instance 중심에서 내 위치를 뺀 벡터"입니다. 네트워크가 이것을 잘 맞히면 $q_i$는 모두 자기 instance 중심 근처에 모입니다. 그다음 반경 $r$ 안의 점을 이어 군집을 만듭니다. 잇몸 점은 중심이 없으므로 offset 손실과 군집화에서 뺍니다.

### 4.2 Hungarian matching

$$
\hat{\pi} = \arg\min_{\pi} \sum_{t=1}^{T} \mathcal{L}_{match}\big(P_{\pi(t)}, G_t\big), \qquad
\mathcal{L}_{match} = \lambda_{cls}\,\mathcal{L}_{cls} + \lambda_{bce}\,\mathcal{L}_{bce} + \lambda_{dice}\,\mathcal{L}_{dice}
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `M` | 예측(query) 개수 (Mask3D는 100) | 정수 |
| `T` | 정답 instance 개수 (치아 수), `T ≤ M` | 정수 |
| `P_m, G_t` | m번째 예측 mask, t번째 정답 mask | 점 집합 |
| `pi` | 정답 t를 예측 pi(t)에 1:1로 배정하는 함수 | 서로 다른 예측 T개 선택 |
| `L_match` | 한 쌍의 비용 (클래스 + mask 비용) | 0 이상 |
| `lambda_*` | 비용 가중치 (Mask3D: cls 2.0, BCE 5.0, Dice 2.0) | 양수 |

**말로 풀면**: 모든 가능한 1:1 배정 중에서 비용 합이 가장 작은 것을 고릅니다. 배정이 정해지면 짝지어진 쌍마다 mask 손실과 클래스 손실을 계산하고, 짝이 없는 예측은 "no-object" 클래스로 학습합니다(→ [7장](07_LossAndMetrics.md)). 배정 자체는 미분하지 않고, 정해진 배정 아래에서 손실만 미분합니다.

## 5. 손으로 풀어 보는 예제

**예제 5-1. offset으로 옮긴 뒤 반경 군집화.** 치열궁을 따라 편 1차원 좌표(mm)로 단순화합니다. 붙어 있는 치아 두 개에서 점 6개를 뽑았습니다. 점 1–3은 치아 A, 점 4–6은 치아 B입니다.

| 점 | `x_i` | 예측 `o_i` | `q_i = x_i + o_i` |
| --- | --- | --- | --- |
| 1 | 1.0 | +1.4 | 2.4 |
| 2 | 3.0 | −0.4 | 2.6 |
| 3 | 4.8 | −2.1 | 2.7 |
| 4 | 5.2 | +2.2 | 7.4 |
| 5 | 7.0 | +0.4 | 7.4 |
| 6 | 9.0 | −1.3 | 7.7 |

**1단계: 원래 좌표 P에서 군집화** ($r = 2.1$) — 이웃한 점 사이 거리는 2.0, 1.8, 0.4, 1.8, 2.0으로 모두 2.1 이하입니다. BFS로 이으면 6점이 **한 군집**이 됩니다. 두 치아 사이(점 3과 4)가 0.4 mm밖에 떨어져 있지 않기 때문입니다.

**2단계: 이동 좌표 Q에서 군집화** ($r = 1.0$) — Q를 정렬하면 2.4, 2.6, 2.7, 7.4, 7.4, 7.7이고 이웃 간격은 0.2, 0.1, **4.7**, 0.0, 0.3입니다. 4.7만 1.0을 넘으므로 {1, 2, 3}과 {4, 5, 6} **두 군집**으로 나뉩니다.

**3단계: 군집 중심** — 군집 1: $(2.4 + 2.6 + 2.7)/3 = 2.567$, 군집 2: $(7.4 + 7.4 + 7.7)/3 = 7.5$.

offset 예측이 완벽하지 않아도(점마다 조금씩 어긋나도) 두 치아 사이 틈이 0.4 mm에서 4.7 mm로 벌어져 쉽게 나뉩니다.

**예제 5-2. Hungarian matching을 전수 조사로.** 예측 mask 3개(p1–p3)와 정답 치아 3개(g1–g3)의 비용(1 − IoU)이 아래와 같습니다.

| | g1 | g2 | g3 |
| --- | --- | --- | --- |
| p1 | 0.1 | 0.2 | 0.9 |
| p2 | 0.2 | 0.9 | 0.9 |
| p3 | 0.9 | 0.9 | 0.3 |

1:1 배정은 $3! = 6$가지입니다.

| 배정 | 비용 합 |
| --- | --- |
| p1→g1, p2→g2, p3→g3 | 0.1 + 0.9 + 0.3 = 1.3 |
| p1→g1, p2→g3, p3→g2 | 0.1 + 0.9 + 0.9 = 1.9 |
| **p1→g2, p2→g1, p3→g3** | **0.2 + 0.2 + 0.3 = 0.7** |
| p1→g2, p2→g3, p3→g1 | 0.2 + 0.9 + 0.9 = 2.0 |
| p1→g3, p2→g1, p3→g2 | 0.9 + 0.2 + 0.9 = 2.0 |
| p1→g3, p2→g2, p3→g1 | 0.9 + 0.9 + 0.9 = 2.7 |

- 최적 배정은 p1→g2, p2→g1, p3→g3로 합 0.7입니다.
- greedy(전체에서 가장 작은 칸 0.1을 먼저 고르고 그 행·열을 지우기를 반복)는 p1→g1(0.1)을 고른 탓에 p2가 0.9짜리만 남아 합 1.3이 됩니다.

## 6. 코드로 확인

```python
import numpy as np
from itertools import permutations

# (1) offset 투표 + 반경 군집화 (치열궁을 따라 편 1차원 좌표, mm)
x = np.array([1.0, 3.0, 4.8, 5.2, 7.0, 9.0])        # 붙어 있는 치아 2개의 점 6개
o = np.array([1.4, -0.4, -2.1, 2.2, 0.4, -1.3])     # 예측 offset (중심까지)
q = x + o                                            # 이동한 좌표 Q
def cluster(pts, r):                                 # 반경 r 이내를 BFS로 연결
    lab, cur = -np.ones(len(pts), int), 0
    for s in range(len(pts)):
        if lab[s] >= 0: continue
        lab[s], queue = cur, [s]
        while queue:
            i = queue.pop()
            for j in np.where((np.abs(pts - pts[i]) <= r) & (lab < 0))[0]:
                lab[j] = cur; queue.append(j)
        cur += 1
    return lab
print("Q =", q.round(2))
print("P에서 군집(r=2.1):", cluster(x, 2.1), " Q에서 군집(r=1.0):", cluster(q, 1.0))
print("Q 군집 중심:", [q[cluster(q, 1.0) == c].mean().round(3) for c in range(2)])

# (2) Hungarian matching을 전수 조사로: 비용 = 1 - IoU
C = np.array([[0.1, 0.2, 0.9],
              [0.2, 0.9, 0.9],
              [0.9, 0.9, 0.3]])                      # 행 = 예측, 열 = 정답
for perm in permutations(range(3)):
    print("예측→정답", [f"p{i+1}→g{j+1}" for i, j in enumerate(perm)],
          "합 =", round(C[range(3), perm].sum(), 2))
best = min(permutations(range(3)), key=lambda p: C[range(3), p].sum())
g, tot = C.copy(), 0.0                               # 비교: 가장 작은 칸부터 고르는 greedy
for _ in range(3):
    i, j = np.unravel_index(g.argmin(), g.shape); tot += C[i, j]; g[i, :] = g[:, j] = np.inf
print("최적:", [f"p{i+1}→g{j+1}" for i, j in enumerate(best)], " greedy 합 =", round(tot, 2))

# 출력:
# Q = [2.4 2.6 2.7 7.4 7.4 7.7]
# P에서 군집(r=2.1): [0 0 0 0 0 0]  Q에서 군집(r=1.0): [0 0 0 1 1 1]
# Q 군집 중심: [2.567, 7.5]
# 예측→정답 ['p1→g1', 'p2→g2', 'p3→g3'] 합 = 1.3
# 예측→정답 ['p1→g1', 'p2→g3', 'p3→g2'] 합 = 1.9
# 예측→정답 ['p1→g2', 'p2→g1', 'p3→g3'] 합 = 0.7
# 예측→정답 ['p1→g2', 'p2→g3', 'p3→g1'] 합 = 2.0
# 예측→정답 ['p1→g3', 'p2→g1', 'p3→g2'] 합 = 2.0
# 예측→정답 ['p1→g3', 'p2→g2', 'p3→g1'] 합 = 2.7
# 최적: ['p1→g2', 'p2→g1', 'p3→g3']  greedy 합 = 1.3
```

5절 두 예제와 같은 결과입니다. 실제 구현에서 군집화는 ball query로 이웃을 미리 구한 뒤 GPU에서 BFS를 돌리고(PointGroup), matching은 `scipy.optimize.linear_sum_assignment`(Hungarian 계열 알고리즘)를 씁니다. query 100개와 치아 16개 사이 순열을 전수 조사하는 것은 불가능하기 때문입니다.

## 7. 자주 하는 오해

- ❌ **오해**: FDI 번호 32개를 semantic 클래스로 두면 instance 분할은 필요 없다.
  ✅ **실제**: semantic 분할은 "같은 번호가 한 덩어리"라는 보장을 하지 않습니다. 한 치아가 두 번호로 쪼개지거나, 좌우 대칭 치아가 같은 번호를 받아도 막을 장치가 없습니다. 치아별 개수·순서 검사를 하려면 instance 단위 출력이 필요합니다.
- ❌ **오해**: offset 투표는 중심을 정확히 맞혀야 작동한다.
  ✅ **실제**: 예제 5-1처럼 이동한 점들이 "다른 instance와 $r$보다 멀리" 모이기만 하면 됩니다. 다만 큰 물체의 가장자리 점은 offset 오차가 커서 잘려 나가기 쉽고, PointGroup은 이를 원래 좌표 군집(P)과 함께 써서 보완합니다.
- ❌ **오해**: query 기반 모델의 query 1번은 항상 같은 치아(예: 11번)를 맡는다.
  ✅ **실제**: Hungarian matching은 매 학습 단계마다 짝을 새로 정하므로, query 번호와 치아 번호 사이에 고정된 관계가 없습니다. 클래스는 query가 따로 예측합니다. OneFormer3D의 semantic query처럼 순서를 고정한 query는 예외입니다.
- ❌ **오해**: Hungarian matching은 예측과 정답의 개수가 같아야 한다.
  ✅ **실제**: 보통 예측(100개)이 정답(치아 16개 이하)보다 많습니다. 비용 행렬이 직사각형이어도 알고리즘이 작동하며, 짝을 못 찾은 예측은 no-object로 학습합니다(연습문제 8-4).
- ❌ **오해**: top-down 방법은 box가 있으니 경계도 정확하다.
  ✅ **실제**: box는 위치를 잡을 뿐이고, 경계 정확도는 box 안 mask 예측에 달려 있습니다. 또 box를 놓치면 치아 전체가 사라지므로, 누락률을 따로 재야 합니다.

## 8. 연습문제

**문제 8-1 (★).** 로봇이 "36번 치아의 협측면"에 접근하려 합니다. semantic 분할(치아/잇몸 2클래스), semantic 분할(FDI 32클래스), instance 분할 + FDI 번호 중 어떤 출력이 필요한가요? 이유와 함께 답하세요.

<details><summary>정답과 풀이</summary>

instance 분할 + FDI 번호가 필요합니다. 2클래스 semantic은 어느 치아인지 모르고, 32클래스 semantic은 "36번 점들이 한 덩어리의 치아 하나"라는 보장이 없어 36번이 두 조각이거나 37번 일부가 섞여 있어도 알 수 없습니다. instance 출력이면 치아 하나를 한 덩어리로 받아 개수·순서 검사를 할 수 있고, 거기에 번호를 붙여 목표 치아를 정확히 고를 수 있습니다.

</details>

**문제 8-2 (★).** 예제 5-1에서 원래 좌표 P로 군집화하면 왜 두 치아가 합쳐지나요? 반경 $r$을 1.0으로 줄여 P에서 군집화하면 어떻게 되나요?

<details><summary>정답과 풀이</summary>

두 치아가 맞닿은 곳(점 3과 4)의 거리가 0.4 mm로, 같은 치아 안 점 간격(1.8–2.0 mm)보다 작기 때문입니다. 같은 치아 점을 잇기에 충분한 반경이면 경계 너머도 이어집니다. $r = 1.0$이면 점 3과 4만 이어지고 나머지는 모두 따로 떨어져, 결과는 {1}, {2}, {3, 4}, {5}, {6}의 다섯 군집입니다(코드 검산: `[0 1 2 2 3 4]`). 두 치아의 경계 점만 묶은 잘못된 군집이 생기고 나머지는 조각납니다. 어떤 $r$로도 P에서는 올바르게 나눌 수 없습니다.

</details>

**문제 8-3 (★★).** 예제 5-1의 Q에서 반경을 (a) $r = 0.25$, (b) $r = 5.0$으로 바꾸면 군집이 어떻게 되나요? 최소 점 수를 2로 두면 (a)의 결과는 어떻게 되나요?

<details><summary>정답과 풀이</summary>

- (a) Q 간격 0.2, 0.1, 4.7, 0.0, 0.3 중 0.25 이하만 이어집니다. 결과는 {1, 2, 3}, {4, 5}, {6}입니다(코드 검산: `[0 0 0 1 1 2]`). 최소 점 수 2를 적용하면 {6}이 버려져 점 6은 어느 치아에도 속하지 않습니다.
- (b) 4.7도 5.0 이하라서 6점이 다시 **한 군집**이 됩니다.

반경이 작으면 치아가 조각나거나 점이 버려지고, 크면 치아가 합쳐집니다. PointGroup 리뷰의 반경 ablation(2 cm에서 AP50 50.1, 3 cm 56.9, 4 cm 55.2)도 같은 경향입니다.

</details>

**문제 8-4 (★★).** 예측이 4개, 정답이 3개입니다. 예제 5-2의 비용 행렬에 4번째 예측 p4의 비용 행 (0.5, 0.6, 0.4)를 추가했습니다. 최적 배정과 비용 합을 구하고, 짝을 못 찾은 예측은 무엇으로 학습하는지 답하세요.

<details><summary>정답과 풀이</summary>

정답 3개에 서로 다른 예측 3개를 고르는 경우는 $4 \times 3 \times 2 = 24$가지입니다. 비용이 작은 후보를 보면 p2→g1, p1→g2, p3→g3가 0.2 + 0.2 + 0.3 = **0.7**로 최소입니다. p4를 쓰는 배정은 p4→g1, p1→g2, p3→g3가 0.5 + 0.2 + 0.3 = 1.0, p2→g1, p1→g2, p4→g3가 0.2 + 0.2 + 0.4 = 0.8로 모두 더 큽니다. 짝이 없는 **p4는 no-object(배경) 클래스로 학습**하고, mask 손실은 받지 않습니다. 코드(`permutations(range(4), 3)`)로 24가지를 모두 검산한 값입니다.

</details>

**문제 8-5 (★★).** 예제 5-1에서 치아 A의 정답 점은 1, 2, 3, 치아 B는 4, 5, 6입니다. 각 치아의 중심 $m_j$와 점별 정답 offset $o_i^*$를 구하고, 예측 offset과 비교해 오차가 가장 큰 점을 찾으세요.

<details><summary>정답과 풀이</summary>

- 중심: $m_A = (1.0 + 3.0 + 4.8)/3 = 2.9333$, $m_B = (5.2 + 7.0 + 9.0)/3 = 7.0667$
- 정답 offset: A는 $(1.9333, -0.0667, -1.8667)$, B는 $(1.8667, 0.0667, -1.9333)$
- 예측과의 차이(절댓값): 점 1 $|1.4 - 1.9333| = 0.5333$, 점 2 0.3333, 점 3 0.2333, 점 4 0.3333, 점 5 0.3333, 점 6 0.6333

오차가 가장 큰 점은 **점 6**(0.6333)입니다. 그래도 이동한 위치 7.7이 치아 B의 다른 점들과 0.3 이내라 군집 결과는 맞습니다. 중심에서 먼 가장자리 점일수록 offset이 커서 오차도 커지기 쉽습니다. 이 오차를 줄이는 손실은 [7장](07_LossAndMetrics.md)에서 다룹니다.

</details>

**문제 8-6 (★).** Mask3D 같은 query 기반 모델이 PointGroup보다 손 튜닝 값이 적은 이유를 설명하세요. 그래도 남는 튜닝 값을 하나 드세요.

<details><summary>정답과 풀이</summary>

PointGroup은 군집 반경 $r$, 최소 점 수, NMS 임계값 같은 규칙 기반 묶기 단계의 값에 결과가 민감합니다. Mask3D는 query가 mask를 직접 예측하고 Hungarian matching으로 mask 손실을 직접 학습하므로 이런 묶기 단계가 없습니다. 남는 값으로는 query 개수(100), mask 이진화 임계값(0.5), matching 비용 가중치(cls 2.0, BCE 5.0, Dice 2.0) 등이 있습니다.

</details>

**문제 8-7 (★★★, 우리 프로젝트).** 우리 IOS에서 하악 스캔 하나를 넣었더니 치아 instance가 17개 나왔고, 그중 두 개가 모두 "36번"으로 분류되었습니다.
(a) 3.5절의 치아 사전지식 중 어떤 것이 위반되었나요? (b) 이런 출력이 나올 수 있는 원인을 bottom-up과 query 기반 각각에서 하나씩 드세요. (c) 로봇 작업 전에 넣을 자동 검사와 처리 규칙을 제안하세요. (d) query를 FDI 번호 16개에 고정하는 설계(query t = 번호 t)의 장단점을 말하세요.

<details><summary>정답과 풀이</summary>

- (a) 개수 상한(악궁당 최대 16개)과 번호 중복 금지(치열 순서)가 위반되었습니다. 과잉치가 실제로 있을 수도 있으므로 반드시 오류라고 단정할 수는 없습니다.
- (b) bottom-up: 큰 대구치(36번)의 가장자리 점 offset이 부정확해 Q에서 두 군집으로 쪼개지고, 두 조각이 각각 36번으로 분류되었을 수 있습니다(반경이 너무 작은 경우). query 기반: 두 query가 같은 치아를 나눠 맡았고 NMS나 중복 제거가 약해 둘 다 남았을 수 있습니다.
- (c) 예: ① 같은 번호 instance가 둘 이상이면 서로 인접한지 확인해 인접하면 병합 후보, 떨어져 있으면 번호 재할당 후보로 표시합니다. ② 치열궁 곡선을 따라 instance 중심을 정렬해 번호가 단조 순서인지 검사합니다. ③ 위반이 하나라도 있으면 해당 치아에 대한 로봇 동작을 막고 사람 확인을 요청합니다. ④ instance별 점수(ScoreNet, mask 점수)가 낮은 것도 같이 표시합니다.
- (d) 장점: 번호 중복이 구조적으로 불가능하고, matching이 필요 없어 학습이 단순하며, 번호 순서를 query 사이 관계로 학습할 수 있습니다. 단점: 결손치·발치 공간에서 해당 query가 "없음"을 잘 내야 하고, 좌우 대칭 치아가 비슷해 query가 엉뚱한 쪽 치아를 잡으면 번호 오류가 instance 오류로 번지며, 과잉치처럼 17번째 치아를 표현할 자리가 없습니다.

</details>

## 9. 정리

- ☐ semantic, instance, panoptic 분할의 출력 차이와 IOS에서 잇몸·치아가 각각 무엇에 해당하는지 설명할 수 있다
- ☐ offset 투표로 점을 옮긴 뒤 반경 군집화를 손으로 해 보고, P와 Q 군집의 차이를 설명할 수 있다
- ☐ PointGroup, SoftGroup, Mask-MCNet, Mask3D, OneFormer3D가 각각 어느 계열이며 무엇을 개선했는지 말할 수 있다
- ☐ 작은 비용 행렬로 Hungarian matching의 최적 배정을 전수 조사로 구하고, greedy와 차이를 보일 수 있다
- ☐ 치아의 개수 상한, 순서, 접촉이라는 성질을 후처리와 설계에 어떻게 쓰는지 설명할 수 있다

## 10. 더 알아보기

- 논문 리뷰: [PointGroup](../2020/2020_Jiang_PointGroup.md) — offset 투표, dual-set 군집화, ScoreNet. IOS에 옮길 때 스케일 재조정 메모가 있습니다.
- 논문 리뷰: [SoftGroup](../2022/2022_Vu_SoftGroup.md) — soft grouping과 top-down 정제입니다.
- 논문 리뷰: [Mask-MCNet](../2021/2021_Zanjani_MaskMCNet.md) — IOS에 3D Mask R-CNN을 적용한 top-down 방법입니다.
- 논문 리뷰: [Mask3D](../2023/2023_Schult_Mask3D.md) — query와 Hungarian matching 기반 3D instance 분할입니다.
- 논문 리뷰: [OneFormer3D](../2024/2024_Kolodiazhnyi_OneFormer3D.md) — disentangled matching과 instance·semantic·panoptic 통합입니다.
- 논문 리뷰: [TSegNet](../2020/2020_Cui_TSegNet.md), [3DTeethSeg'22](../2023/2023_BenHamadou_3DTeethSeg22.md) — 치아 중심 검출과 offset 군집이 실제 IOS 파이프라인에 들어간 모습입니다(→ [8장](08_ToothSegPipelines.md)).
- 다음 장: [7장 손실 함수와 평가 지표](07_LossAndMetrics.md) — 이 장의 출력을 어떻게 학습하고 평가하는지 다룹니다.
- 용어 정리: [용어집](Glossary.md)
