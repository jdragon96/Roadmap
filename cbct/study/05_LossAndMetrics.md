# 5장. 손실 함수와 평가 지표

> **이 장의 목표**: 이 장을 다 읽으면 cross-entropy, soft Dice 손실과 Dice, IoU, HD95, ASSD, NSD를 작은 예제로 손계산하고, 두 지표가 서로 다른 답을 내는 이유를 voxel 간격(mm)과 함께 설명할 수 있습니다.
>
> **선수 장**: [3장 분할 문제의 종류](03_SegmentationBasics.md), [4장 CNN과 U-Net](04_CNN_UNet.md) · **소요 시간**: 약 60분 · **난이도**: ★★☆

## 0. 먼저 풀어 보기

**문제 0-1.** 치아 마스크 예측이 정답과 거의 완벽히 겹치는데, 정답에서 30 mm 떨어진 곳에 잘못 칠한 voxel 한 개가 있습니다. "겹친 비율"로 재는 점수와 "가장 먼 오차"로 재는 점수 중 어느 쪽이 크게 나빠질까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

"가장 먼 오차" 쪽입니다. voxel 하나는 수만 개 voxel 중 하나라서 Dice는 거의 그대로지만, Hausdorff 거리는 그 voxel까지의 거리(약 30 mm)로 튑니다. 예제 5-1과 5-2에서 직접 계산합니다.

</details>

**문제 0-2.** 볼륨의 99.9%가 배경이고 0.1%가 하치조관(IAC)입니다. 모든 voxel을 "배경"이라고 답하는 모델의 voxel 정확도(accuracy)는 몇 %일까요? 이 모델은 쓸모가 있을까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

정확도는 99.9%지만 IAC를 하나도 찾지 못하므로 쓸모가 없습니다. 이것이 클래스 불균형(class imbalance) 문제이고, 그래서 분할에서는 정확도 대신 Dice 같은 겹침 지표를 쓰고, 손실에도 Dice 항을 넣습니다(3.2절).

</details>

## 1. 한 장으로 보기

```mermaid
flowchart LR
    A["모델 출력<br/>p_ic (softmax)"] --> L["학습: 손실 함수"]
    L --> L1["cross-entropy<br/>voxel마다 -log p"]
    L --> L2["soft Dice 손실<br/>클래스마다 겹침 비율"]
    L1 --> L3["Dice + CE<br/>nnU-Net 기본"]
    L2 --> L3
    A --> M["argmax로 마스크 P<br/>정답 G와 비교"]
    M --> M1["겹침 지표<br/>Dice, IoU, precision, recall"]
    M --> M2["거리 지표 (mm)<br/>HD, HD95, ASSD, NSD"]
    M --> M3["위상 지표<br/>clDice (9장)"]
    M --> M4["instance 지표<br/>PQ, Panoptic-DSC (8장)"]
```

## 2. 직관

**비유 1: 과녁에 붙인 종이 오리기.** 정답 모양 종이(G) 위에 내가 오린 종이(P)를 겹친다고 생각해 봅시다. Dice와 IoU는 "겹친 넓이가 얼마나 되나"를 봅니다. Hausdorff 거리는 "두 종이 테두리 중 서로에게서 가장 멀리 떨어진 곳이 얼마나 먼가"를 봅니다. 종이 한 귀퉁이를 조금 더 오린 것과, 책상 반대편에 종이 부스러기 하나를 떨어뜨린 것은 넓이로는 둘 다 작은 실수지만, 거리로는 부스러기가 압도적으로 큰 실수입니다.

- **맞는 부분**: 겹침 지표는 넓이(부피)의 비율이고, 거리 지표는 경계 사이 거리라는 점이 그대로 맞습니다.
- **틀리는 부분**: 실제 거리 지표는 "가장 먼 한 곳"만 보는 HD 말고도, 95번째 백분위(HD95)나 평균(ASSD)처럼 극단값을 덜 민감하게 보는 변형이 있습니다. 또 거리는 voxel이 아니라 mm로 재야 장비끼리 비교할 수 있습니다.

**비유 2: 시험 점수 매기기.** cross-entropy는 "정답에 얼마나 확신을 걸었나"를 문항마다 채점합니다. 정답 확률을 0.9로 걸면 벌점이 작고, 0.01로 걸면 벌점이 매우 큽니다. 그런데 문항 1,000개 중 999개가 "배경"이면 배경만 잘 맞혀도 평균 벌점이 작아집니다. Dice 손실은 클래스마다 "그 클래스에서 맞힌 비율"을 따로 채점하므로 작은 클래스도 같은 비중을 받습니다.

정확히 말하면, **손실 함수는 학습 중 미분해서 가중치를 고치는 데 쓰는 확률 기반 점수**이고, **평가 지표는 학습이 끝난 뒤 이진 마스크(또는 표면)를 정답과 비교하는 점수**입니다. 둘은 이름이 같아도(Dice 손실과 Dice 지표) 계산 대상이 다릅니다.

## 3. 개념 설명

### 3.1 cross-entropy 손실

- **왜 필요한가**: 모델은 voxel마다 클래스별 확률 $p_{ic}$를 냅니다([3장](03_SegmentationBasics.md)). 정답 클래스의 확률을 1에 가깝게 끌어올리는, 미분 가능한 벌점이 필요합니다.
- **무엇인가**: voxel $i$의 정답 클래스가 $c^*$일 때 $-\log p_{ic^*}$입니다. 정답 확률이 1이면 0, 0.5이면 0.693, 0.09이면 2.41로, 틀린 확신일수록 벌점이 빠르게 커집니다. 모든 voxel의 평균을 냅니다.
- **어떻게 하나**: voxel마다 독립으로 계산하므로 기울기가 안정적이고 학습 초반에 잘 수렴합니다. 대신 voxel 수로 평균하므로 배경처럼 많은 클래스가 손실을 지배합니다. 클래스별 가중치를 주거나(weighted CE), 쉬운 voxel의 벌점을 줄이는 Focal loss를 쓰기도 합니다. ToothFairy 챌린지 참가팀들도 Focal과 Dice를 섞어 썼습니다([리뷰](../2024/2024_Bolelli_ToothFairy.md), Table IV).

### 3.2 soft Dice 손실과 Dice + CE

- **왜 필요한가**: IAC는 볼륨에서 아주 작은 비율입니다. 예를 들어 지름 3 mm, 길이 50 mm 원기둥이라고 가정하면 부피는 약 353 mm³이고, 한 변 100 mm 정육면체 FOV(1,000,000 mm³)의 약 0.035%입니다. CE 평균만 쓰면 IAC를 놓쳐도 손실이 거의 줄지 않습니다.
- **무엇인가**: **soft Dice**는 Dice 지표(3.3절)의 교집합 크기를 "확률 × 정답"의 합으로 바꿔 미분할 수 있게 만든 것입니다. 클래스마다 $\frac{2\sum_i p_{ic} g_{ic}}{\sum_i p_{ic} + \sum_i g_{ic}}$를 계산하고 1에서 빼면 손실이 됩니다(4.2절). 비율이므로 클래스 크기와 무관하게 0~1 범위입니다.
- **어떻게 하나**: soft Dice만 쓰면 학습 초반 기울기가 불안정할 수 있어, nnU-Net은 **Dice 손실과 CE를 1:1로 더한 값**을 기본 손실로 씁니다(Isensee 2021). ToothFairy2 챌린지 1, 2위도 Dice + CE였고, 3위는 보철 클래스 fine-tuning에서 거짓 양성(FP)을 더 무겁게 벌하는 Tversky 손실을 더했습니다([리뷰](../2026/2026_Bolelli_ToothFairy2Challenge.md), Table 3).

### 3.3 겹침 지표: Dice, IoU, precision, recall

- **왜 필요한가**: 학습이 끝나면 argmax로 만든 이진 마스크 $P$를 정답 $G$와 비교해 "얼마나 맞았나"를 하나의 숫자로 보고해야 합니다.
- **무엇인가**: **Dice(DSC)** $= 2|P \cap G| / (|P| + |G|)$, **IoU(Jaccard)** $= |P \cap G| / |P \cup G|$입니다. 둘은 일대일로 바뀝니다: $\text{Dice} = 2\,\text{IoU}/(1 + \text{IoU})$. **precision** $= |P \cap G|/|P|$(예측 중 맞은 비율, FP에 민감), **recall** $= |P \cap G|/|G|$(정답 중 찾은 비율, 놓친 부분 FN에 민감)이고, Dice는 이 둘의 조화평균(F1)입니다.
- **어떻게 하나**: 클래스마다 따로 계산한 뒤 평균합니다(3.5절). Dice는 IoU보다 항상 크거나 같으므로, 논문끼리 비교할 때 어느 쪽인지 반드시 확인합니다. 아래 그림처럼 IoU 0.5는 Dice 0.667, IoU 0.8은 Dice 0.889입니다.

```mermaid
xychart-beta
    title "IoU에 따른 Dice = 2 IoU / (1 + IoU)"
    x-axis "IoU" ["0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "1"]
    y-axis "값" 0 --> 1
    line [0, 0.1818, 0.3333, 0.4615, 0.5714, 0.6667, 0.75, 0.8235, 0.8889, 0.9474, 1]
    line [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
```

위쪽 선이 Dice, 아래쪽 직선이 IoU 자신입니다. 중간 구간에서 Dice가 IoU보다 최대 약 0.17 높게 나옵니다.

### 3.4 거리 지표: HD, HD95, ASSD, NSD와 voxel 간격

- **왜 필요한가**: 로봇이 하치조관을 피해 드릴 경로를 잡으려면 "부피가 몇 % 겹치나"보다 "경계가 최대 몇 mm 틀리나"가 중요합니다. 겹침 지표는 경계에서 멀리 떨어진 작은 오류를 거의 벌하지 않습니다.
- **무엇인가**: 먼저 두 마스크의 **표면(경계) voxel 집합** $S_P, S_G$를 뽑고, 각 점에서 상대 표면까지의 최단거리를 구합니다. **Hausdorff 거리(HD)**는 양방향 최단거리 중 최댓값, **HD95**는 최댓값 대신 95번째 백분위, **ASSD**(평균 대칭 표면 거리)는 양방향 최단거리 전체의 평균입니다. **NSD**(normalized surface Dice, surface Dice)는 허용 오차 $\tau$ 안에 드는 표면점의 비율입니다. DentalSegmentator는 $\tau = 1$ mm NSD를 보고했습니다([리뷰](../2024/2024_Dot_DentalSegmentator.md)).
- **어떻게 하나**: 거리는 voxel 번호 차이에 **voxel 간격 $s_x, s_y, s_z$(mm)를 곱해서** 잽니다([2장](02_MedicalImageData.md)). 간격이 다른 축이 있으면 축마다 다르게 곱해야 하고, 간격을 무시하면 0.3 mm 장비와 0.4 mm 장비의 HD95를 비교할 수 없습니다. HD95는 구현마다 정의가 다르다는 점도 주의합니다. 두 방향의 95번째 백분위를 각각 구해 큰 쪽을 쓰는 방식(이 장의 기본, MONAI와 같은 방식)과, 두 방향 거리를 한데 모아 95번째 백분위를 구하는 방식이 있고, 예제 5-2처럼 결과가 크게 다를 수 있습니다. 예측이 비어 있으면 거리를 정의할 수 없으므로 챌린지마다 규칙을 둡니다. ToothFairy2 챌린지는 출력이 없으면 Dice 0, HD95는 볼륨 대각선 길이로 처리했습니다([리뷰](../2026/2026_Bolelli_ToothFairy2Challenge.md)).

```mermaid
flowchart TD
    A["마스크 P, G"] --> B["표면 voxel 추출<br/>S_P, S_G"]
    B --> C["S_P의 각 점에서 S_G까지 최단거리<br/>d(P to G)"]
    B --> D["S_G의 각 점에서 S_P까지 최단거리<br/>d(G to P)"]
    C --> E["voxel 차이에 간격 s_x, s_y, s_z를 곱해 mm로"]
    D --> E
    E --> F["HD = 양쪽 최댓값"]
    E --> G["HD95 = 방향별 95번째 백분위의 최댓값"]
    E --> H["ASSD = 전체 평균"]
    E --> I["NSD = tau 이내 점의 비율"]
```

### 3.5 왜 Dice와 HD95는 다른 답을 내는가, 그리고 평균 내는 법

- **왜 필요한가**: 논문과 챌린지는 Dice와 HD95를 함께 보고하는데, 두 순위가 다른 경우가 많습니다. ToothFairy 챌린지에서도 방법 간 차이는 Dice보다 HD95에서 훨씬 크게 벌어졌습니다([리뷰](../2024/2024_Bolelli_ToothFairy.md), Fig. 12).
- **무엇인가**: 멀리 떨어진 작은 거짓 양성(FP) 덩어리는 부피가 작아 Dice를 거의 바꾸지 않지만, 그 덩어리의 표면점이 전체 표면점의 5%를 넘으면 HD95를 덩어리까지의 거리로 끌어올립니다. 반대로 경계 전체가 조금씩 어긋나면 HD95는 작은데 Dice는 꽤 떨어질 수 있습니다(가는 IAC가 대표적). FDI 번호를 좌우로 바꿔 붙이면 그 클래스의 HD95가 수십 mm로 튀고, ToothFairy2 챌린지에서 치아 HD95 표준편차가 ±100 mm를 넘은 원인이 이것이었습니다([리뷰](../2026/2026_Bolelli_ToothFairy2Challenge.md)). 그래서 연결 성분 후처리로 작은 FP 조각을 지우면 HD95가 크게 좋아집니다(→ [6장](06_nnUNet.md)).
- **어떻게 하나**: 클래스가 여럿이면 **클래스별** 지표를 먼저 구하고 평균합니다. 이때 평균 방식이 결과를 바꿉니다. ToothFairy2의 42클래스 중 35개가 치아라서, 클래스 평균은 치아 성능이 좌우합니다(연습문제 8-7). 용도에 맞게 구조 그룹(IAC, 치아, 턱뼈)별로 따로 보고, 케이스별 분포(최악 케이스)도 함께 봅니다. 가늘고 긴 관은 Dice가 작은 어긋남에도 크게 떨어지고 끊김은 잘 드러내지 못하므로, 중심선(skeleton) 기반 **clDice**를 함께 씁니다(4.3절, → [9장](09_IACThinStructures.md)). 치아를 하나씩 나누고 번호까지 맞혔는지는 **panoptic quality(PQ)** 계열 지표로 봅니다. 예측 instance와 정답 instance를 짝지은 뒤(PQ는 IoU 0.5 초과, ToothFairy2 챌린지의 Panoptic-DSC는 Dice 0.1 이상일 때 짝), "짝지어진 쌍의 평균 겹침 × 짝짓기 F1"로 계산합니다(→ [8장](08_ToothInstanceFDI.md)).

## 4. 수식

### 4.1 cross-entropy

$$
\mathcal{L}_{CE} = -\frac{1}{N_v} \sum_{i=1}^{N_v} \sum_{c=1}^{C} g_{ic} \log p_{ic}, \qquad p_{ic} = \frac{e^{z_{ic}}}{\sum_{c'} e^{z_{ic'}}}
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `N_v` | 손실을 계산하는 voxel 수 | 개 |
| `C` | 클래스 개수 (배경 포함) | 정수 |
| `z_ic` | voxel i, 클래스 c의 logit (마지막 1x1x1 합성곱 출력) | 실수 |
| `p_ic` | softmax 확률 | 0~1, 클래스 합 1 |
| `g_ic` | 정답 one-hot (정답 클래스면 1, 아니면 0) | 0 또는 1 |

**말로 풀면**: one-hot이므로 voxel마다 정답 클래스 항 하나만 남아 $-\log p_{ic^*}$가 됩니다. 이것을 모든 voxel에 대해 평균합니다.

### 4.2 soft Dice 손실

$$
\mathcal{L}_{Dice} = 1 - \frac{1}{C'} \sum_{c} \frac{2\sum_i p_{ic}\, g_{ic} + \epsilon}{\sum_i p_{ic} + \sum_i g_{ic} + \epsilon}, \qquad
\mathcal{L} = \mathcal{L}_{CE} + \mathcal{L}_{Dice}
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `C'` | Dice를 평균하는 클래스 수 (배경 제외 여부는 구현마다 다름) | 정수 |
| `epsilon` | 0으로 나누기를 막는 작은 수 | 예: 1e-5 |
| `L` | nnU-Net 기본 손실 (CE와 Dice를 1:1로 더함) | 0 이상 |

**말로 풀면**: 확률이 정답 위에 많이 실릴수록 분자가 커지고, 정답이 아닌 곳에 확률을 흘리면 분모만 커집니다. 클래스마다 비율로 계산하므로 작은 클래스도 같은 무게를 받습니다.

### 4.3 평가 지표

$$
\text{Dice} = \frac{2|P \cap G|}{|P| + |G|}, \qquad
\text{IoU} = \frac{|P \cap G|}{|P \cup G|}, \qquad
\text{Dice} = \frac{2\,\text{IoU}}{1 + \text{IoU}}
$$

$$
d(a, B) = \min_{b \in B} \lVert (a - b) \odot s \rVert_2, \qquad
\text{HD} = \max\Big(\max_{a \in S_P} d(a, S_G),\; \max_{b \in S_G} d(b, S_P)\Big)
$$

$$
\text{HD95} = \max\big(\text{P}_{95}\{d(a, S_G)\}_{a \in S_P},\; \text{P}_{95}\{d(b, S_P)\}_{b \in S_G}\big), \qquad
\text{ASSD} = \frac{\sum_{a \in S_P} d(a, S_G) + \sum_{b \in S_G} d(b, S_P)}{|S_P| + |S_G|}
$$

$$
\text{NSD}_\tau = \frac{|\{a \in S_P : d(a, S_G) \le \tau\}| + |\{b \in S_G : d(b, S_P) \le \tau\}|}{|S_P| + |S_G|}, \qquad
\text{clDice} = \frac{2\, T_{prec}\, T_{sens}}{T_{prec} + T_{sens}}
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `P, G` | 예측 마스크, 정답 마스크 (한 클래스) | voxel 집합 |
| `S_P, S_G` | P, G의 표면(경계) voxel 집합 | voxel 집합 |
| `s = (s_x, s_y, s_z)` | voxel 간격, 좌표 차이에 축별로 곱함 | mm |
| `d(a, B)` | 점 a에서 집합 B까지 최단거리 | mm |
| `P_95{...}` | 95번째 백분위 (NumPy 기본은 선형 보간) | mm |
| `tau` | NSD 허용 오차 | mm |
| `T_prec` | 예측 중심선 중 정답 마스크 안에 든 비율 | 0~1 |
| `T_sens` | 정답 중심선 중 예측 마스크 안에 든 비율 | 0~1 |

**말로 풀면**: Dice와 IoU는 부피의 겹침, HD는 가장 나쁜 경계 오차, HD95는 "상위 5% 극단값을 뺀" 나쁜 경계 오차, ASSD는 평균 경계 오차, NSD는 "허용 오차 안에 든 표면의 비율"입니다. clDice는 중심선(skeleton)끼리 비교해 관이 끊기거나 가지가 새는 것을 잡습니다.

## 5. 손으로 풀어 보는 예제

**예제 5-1. 작은 마스크의 Dice와 IoU.** 5×5 slice에서 정답 $G$는 1~3행, 1~3열의 3×3 정사각형(9 voxel)이고, 예측 $P$는 같은 정사각형이 오른쪽으로 1칸 밀린 1~3행, 2~4열(9 voxel)입니다.

```text
G = . . . . .      P = . . . . .      겹침 = . . . . .
    . # # # .          . . # # #             . . # # .
    . # # # .          . . # # #             . . # # .
    . # # # .          . . # # #             . . # # .
    . . . . .          . . . . .             . . . . .
```

- $|P \cap G| = 6$ (2~3열 × 3행), $|P \cup G| = 9 + 9 - 6 = 12$
- Dice $= 2 \times 6 / (9 + 9) = 12/18 = 0.6667$
- IoU $= 6/12 = 0.5$, 검산: $2 \times 0.5 / 1.5 = 0.6667$
- precision $= 6/9 = 0.6667$, recall $= 6/9 = 0.6667$
- 왼쪽 아래 구석(4행 0열)에 FP voxel 하나를 더하면 $|P| = 10$, Dice $= 12/19 = 0.6316$입니다. Dice는 0.035만 떨어집니다.

**예제 5-2. 작은 점 집합의 HD, HD95, ASSD.** 계산을 쉽게 하려고 표면점을 한 줄 위에 펼쳤습니다. 정답 표면 $S_G = \{0, 1, \ldots, 9\}$(10점), 예측 표면 $S_P = \{1, 2, \ldots, 10\} \cup \{30\}$(11점)이고, 30은 멀리 떨어진 FP 조각입니다. 좌표 단위는 voxel입니다.

**1단계: P → G 최단거리.** 1~9는 같은 점이 G에 있으므로 0(9개), 10은 9까지 1, 30은 9까지 21입니다. 정렬하면 `[0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 21]`(11개)입니다.

**2단계: G → P 최단거리.** 0은 1까지 1, 1~9는 0입니다. 정렬하면 `[0, 0, 0, 0, 0, 0, 0, 0, 0, 1]`(10개)입니다.

**3단계: HD.** 양쪽 최댓값 중 큰 값 $\max(21, 1) = 21$ voxel입니다.

**4단계: HD95.** NumPy의 선형 보간 백분위는 정렬된 값에서 위치 $0.95 \times (n - 1)$을 읽습니다.

- P → G: $n = 11$, 위치 $9.5$ → 9번째 값 1과 10번째 값 21의 중간: $1 + 0.5 \times (21 - 1) = 11$
- G → P: $n = 10$, 위치 $8.55$ → 8번째 값 0과 9번째 값 1 사이: $0 + 0.55 \times 1 = 0.55$
- HD95 $= \max(11, 0.55) = 11$ voxel

표면점 11개 중 1개(9%)가 FP라서 5% 백분위로도 걸러지지 않았습니다. 두 방향 21개를 한데 모아 백분위를 구하면 위치 $0.95 \times 20 = 19$의 값인 1이 되어 **HD95(합친 방식) = 1**입니다. 같은 이름의 지표가 구현에 따라 11과 1로 갈립니다.

**5단계: ASSD.** 모든 거리의 합은 $1 + 21 + 1 = 23$, 점 개수는 $11 + 10 = 21$이므로 $23/21 = 1.0952$ voxel입니다.

**6단계: mm로 바꾸기.** voxel 간격이 0.3 mm이면 모든 거리에 0.3을 곱합니다. HD $= 6.3$ mm, HD95 $= 3.3$ mm, 합친 방식 HD95 $= 0.3$ mm, ASSD $= 0.3286$ mm입니다. FP 점 30을 지우면 HD는 1 voxel(0.3 mm), HD95는 0.55 voxel(0.165 mm)로 떨어집니다.

**예제 5-3. voxel 하나의 cross-entropy.** 클래스가 (배경, 치아, IAC) 3개이고 logit이 $z = (2, 1, 0)$입니다.

- $e^2 = 7.3891$, $e^1 = 2.7183$, $e^0 = 1$, 합 $11.1073$
- softmax $p = (0.6652, 0.2447, 0.0900)$
- 정답이 치아이면 CE $= -\ln 0.2447 = 1.4076$
- 정답이 IAC이면 CE $= -\ln 0.0900 = 2.4076$

정답 확률이 낮을수록 벌점이 커집니다. 모든 클래스에 1/3씩 걸면 정답과 상관없이 $-\ln(1/3) = 1.0986$입니다.

## 6. 코드로 확인

```python
import numpy as np

G = np.zeros((5, 5), bool); G[1:4, 1:4] = True          # 정답: 3x3 정사각형
P = np.zeros((5, 5), bool); P[1:4, 2:5] = True          # 예측: 오른쪽으로 1칸 밀림
def dice(P, G): return 2 * (P & G).sum() / (P.sum() + G.sum())
def iou(P, G):  return (P & G).sum() / (P | G).sum()
d, j = dice(P, G), iou(P, G)
print(f"Dice={d:.4f} IoU={j:.4f} 2IoU/(1+IoU)={2*j/(1+j):.4f}")
print(f"precision={(P & G).sum()/P.sum():.4f} recall={(P & G).sum()/G.sum():.4f}")
P2 = P.copy(); P2[4, 0] = True                          # 떨어진 FP voxel 1개 추가
print(f"FP 1개 추가 후 Dice={dice(P2, G):.4f}")

def directed(A, B):                                     # A의 각 점에서 B까지 최단거리
    return np.abs(A[:, None] - B[None, :]).min(axis=1)
def surface_metrics(SP, SG, spacing=1.0):
    dPG, dGP = directed(SP, SG) * spacing, directed(SG, SP) * spacing
    hd = max(dPG.max(), dGP.max())
    hd95 = max(np.percentile(dPG, 95), np.percentile(dGP, 95))   # 방향별 95% 후 max
    hd95_pool = np.percentile(np.concatenate([dPG, dGP]), 95)    # 합쳐서 95%
    assd = (dPG.sum() + dGP.sum()) / (len(dPG) + len(dGP))
    return hd, hd95, hd95_pool, assd

SG = np.arange(0, 10.0)                                 # 정답 경계점 (1D 좌표, voxel)
SP = np.append(np.arange(1, 11.0), 30.0)                # 1칸 밀린 예측 + 멀리 떨어진 FP 1점
for sp in (1.0, 0.3):
    hd, hd95, pool, assd = surface_metrics(SP, SG, sp)
    print(f"spacing {sp}: HD={hd:.3f} HD95={hd95:.3f} HD95(pooled)={pool:.3f} ASSD={assd:.4f}")

z = np.array([2.0, 1.0, 0.0])                           # logit: 배경, 치아, IAC
p = np.exp(z - z.max()); p /= p.sum()
print("softmax =", p.round(4))
print("CE(정답=치아) =", round(-np.log(p[1]), 4), " CE(정답=IAC) =", round(-np.log(p[2]), 4))

# 출력:
# Dice=0.6667 IoU=0.5000 2IoU/(1+IoU)=0.6667
# precision=0.6667 recall=0.6667
# FP 1개 추가 후 Dice=0.6316
# spacing 1.0: HD=21.000 HD95=11.000 HD95(pooled)=1.000 ASSD=1.0952
# spacing 0.3: HD=6.300 HD95=3.300 HD95(pooled)=0.300 ASSD=0.3286
# softmax = [0.6652 0.2447 0.09  ]
# CE(정답=치아) = 1.4076  CE(정답=IAC) = 2.4076
```

5절의 손계산과 같습니다. 실제 3D 마스크에서는 표면 voxel을 뽑고(침식 연산과의 차집합) 거리 변환(distance transform)으로 최단거리를 빠르게 구합니다. MONAI의 `compute_hausdorff_distance(percentile=95)`, `compute_surface_dice` 같은 함수가 있으며, 쓰기 전에 voxel 간격 인자를 넘기는지와 HD95 정의를 꼭 확인합니다.

## 7. 자주 하는 오해

- ❌ **오해**: Dice가 높으면 경계도 정확하다.
  ✅ **실제**: Dice는 부피 비율이라 멀리 떨어진 작은 FP나 좌우가 바뀐 작은 구조를 거의 벌하지 않습니다. 예제 5-1에서 FP 하나로 Dice는 0.035 떨어졌지만, 예제 5-2에서 같은 종류의 오류로 HD는 1에서 21 voxel로 뛰었습니다.
- ❌ **오해**: HD95는 이상치를 항상 걸러 준다.
  ✅ **실제**: HD95는 표면점의 상위 5%만 버립니다. FP 조각의 표면점이 5%를 넘으면 그대로 HD95에 잡힙니다. 반대로 극단 오류가 5% 미만이면 숨겨지므로, 안전 판단에는 HD(최댓값)도 함께 봐야 합니다.
- ❌ **오해**: HD95는 어디서 계산해도 같은 값이다.
  ✅ **실제**: 방향별 백분위의 최댓값인지 두 방향을 합친 백분위인지, 표면을 어떻게 뽑는지, 백분위 보간 방식, voxel 간격을 넣었는지에 따라 값이 다릅니다. 예제 5-2에서 같은 점 집합이 11과 1로 갈렸습니다. 다른 논문 수치와 비교할 때는 평가 코드를 확인합니다.
- ❌ **오해**: voxel 단위 거리도 mm 거리와 순위는 같으니 상관없다.
  ✅ **실제**: 장비마다 voxel 간격이 다르고(ToothFairy 학습 0.3 mm, 테스트 장비 0.4 mm), 한 볼륨 안에서도 축마다 간격이 다를 수 있습니다. voxel 단위로 재면 같은 오차가 장비에 따라 다른 숫자가 됩니다.
- ❌ **오해**: 손실로 Dice를 썼으니 Dice 지표가 자동으로 최대가 된다.
  ✅ **실제**: 손실은 확률로 계산한 soft Dice이고 지표는 argmax 마스크의 Dice입니다. 또 Dice 손실은 HD95나 연결성을 직접 최적화하지 않습니다. 그래서 후처리(→ [6장](06_nnUNet.md))나 clDice 같은 위상 손실(→ [9장](09_IACThinStructures.md))을 덧붙입니다.

## 8. 연습문제

**문제 8-1 (★).** 치아 분할 모델 A는 Dice 0.95, HD95 15 mm이고, 모델 B는 Dice 0.93, HD95 1.2 mm입니다. A에서 일어났을 법한 오류를 하나 드세요.

<details><summary>정답과 풀이</summary>

치아 본체는 잘 맞히면서(Dice 높음), 멀리 떨어진 곳에 작은 FP 조각이 생겼을 가능성이 큽니다. 예: 촬영용 턱받침을 크라운으로 칠한 조각, 반대편 치아에 같은 번호를 칠한 조각(좌우 swap). ToothFairy2 논문에서도 플라스틱 턱받침을 크라운과 인두로 오분할해 HD95가 크게 나빠진 사례가 보고됐습니다([리뷰](../2025/2025_Bolelli_ToothFairy2.md)). 연결 성분 후처리로 작은 조각을 지우면 HD95가 크게 줄어듭니다.

</details>

**문제 8-2 (★).** IAC 분할에서 CE 손실만 쓰면 어떤 문제가 생기고, Dice 손실을 더하면 왜 나아지나요?

<details><summary>정답과 풀이</summary>

CE는 모든 voxel의 평균이라 볼륨의 대부분을 차지하는 배경이 손실을 지배합니다. IAC를 통째로 놓쳐도 평균 CE는 조금만 오르므로, 모델이 IAC를 작게 또는 아예 안 그리는 쪽으로 기울 수 있습니다. Dice 손실은 클래스마다 "정답 중 얼마나 겹쳤나"를 비율로 재므로, IAC를 놓치면 그 클래스 Dice 항이 크게 나빠져 작은 클래스도 큰 기울기를 받습니다.

</details>

**문제 8-3 (★★).** (a) IoU가 0.8이면 Dice는? (b) Dice가 0.9이면 IoU는?

<details><summary>정답과 풀이</summary>

- (a) $2 \times 0.8 / 1.8 = 0.8889$
- (b) 식을 IoU에 대해 풀면 $\text{IoU} = \text{Dice}/(2 - \text{Dice}) = 0.9/1.1 = 0.8182$

</details>

**문제 8-4 (★★).** voxel 4개의 IAC 확률이 $p = (0.9, 0.8, 0.2, 0.1)$이고 정답이 $g = (1, 1, 0, 0)$입니다. 이 클래스의 soft Dice와 soft Dice 손실을 구하세요($\epsilon$은 무시).

<details><summary>정답과 풀이</summary>

- 분자: $2 \times (0.9 \times 1 + 0.8 \times 1 + 0 + 0) = 2 \times 1.7 = 3.4$
- 분모: $\sum p + \sum g = (0.9 + 0.8 + 0.2 + 0.1) + 2 = 2.0 + 2 = 4.0$
- soft Dice $= 3.4/4.0 = 0.85$, 손실 $= 1 - 0.85 = 0.15$

argmax(0.5 기준)로 자르면 예측 마스크가 정답과 같아 Dice 지표는 1이지만, soft Dice는 확신이 덜한 만큼 0.85로 낮습니다.

</details>

**문제 8-5 (★★).** 예제 5-2의 점 집합에서 NSD를 (a) $\tau = 1$ voxel, (b) $\tau = 0.5$ voxel로 구하세요. (c) voxel 간격이 0.3 mm일 때 (a)는 몇 mm 허용 오차에 해당하나요?

<details><summary>정답과 풀이</summary>

- (a) P → G 거리 11개 중 1 이하가 10개(21만 초과), G → P 10개는 모두 1 이하입니다. $(10 + 10)/(11 + 10) = 20/21 = 0.9524$
- (b) 0.5 이하는 P → G 9개, G → P 9개입니다. $18/21 = 0.8571$
- (c) $1 \times 0.3 = 0.3$ mm입니다. 같은 "NSD"라도 허용 오차를 mm로 얼마로 정했는지 함께 적어야 합니다. DentalSegmentator의 1 mm NSD는 0.3 mm 장비에서 약 3.3 voxel까지 허용하는 너그러운 기준입니다.

</details>

**문제 8-6 (★★).** 정답 IAC의 중심선이 10 voxel입니다. 예측은 관 중간이 2 voxel 길이만큼 끊겨, 정답 중심선 중 8 voxel만 예측 마스크 안에 있습니다. 예측의 중심선은 8 voxel이고 모두 정답 마스크 안에 있습니다. clDice를 구하고, 이 경우 부피 Dice가 0.9 이상으로 높게 나올 수 있는 이유를 설명하세요.

<details><summary>정답과 풀이</summary>

$T_{prec} = 8/8 = 1$, $T_{sens} = 8/10 = 0.8$, clDice $= 2 \times 1 \times 0.8 / 1.8 = 0.8889$입니다.

끊긴 구간이 관 전체 부피에서 차지하는 비율이 작으면, 나머지 부분의 겹침이 좋을 때 부피 Dice는 높게 나옵니다. 하지만 로봇 안전에는 "관이 끊겼는가"가 중요하므로, 연결 성분 수나 clDice처럼 연결성을 직접 보는 지표가 필요합니다(→ [9장](09_IACThinStructures.md)).

</details>

**문제 8-7 (★★).** 42클래스 모델의 클래스별 Dice가 다음과 같다고 **가정**합니다: 치아 35클래스는 모두 0.93, 좌우 IAC 2클래스는 0.80, 나머지 5클래스는 0.85. (a) 클래스 평균 Dice와 (b) 세 그룹(치아, IAC, 나머지) 평균의 평균을 구하고, 어느 쪽이 IAC 성능을 더 잘 드러내는지 말하세요.

<details><summary>정답과 풀이</summary>

- (a) $(35 \times 0.93 + 2 \times 0.80 + 5 \times 0.85)/42 = (32.55 + 1.6 + 4.25)/42 = 38.4/42 = 0.9143$
- (b) $(0.93 + 0.80 + 0.85)/3 = 0.86$

클래스 평균은 치아 35개가 지배해서 IAC가 0.80이어도 0.91대가 나옵니다. 그룹 평균이 IAC의 약점을 더 잘 드러냅니다. ToothFairy2 챌린지 논문도 클래스별 순위 평균에서는 치아가 순위를 지배한다는 점을 한계로 들고, 용도에 맞게 그룹별 표를 보라고 권했습니다([리뷰](../2026/2026_Bolelli_ToothFairy2Challenge.md)).

</details>

**문제 8-8 (★★★, 우리 프로젝트).** 로봇 임플란트 경로 계획에 IAC 분할을 쓰려고 합니다. 후보 모델의 테스트 결과는 "IAC Dice 0.89, HD95 1.5 mm"입니다(ToothFairy2 챌린지 상위권 수준). (a) 드릴 끝과 **예측** 관 사이 거리를 1.5 mm 이상만 띄우면 안전하다고 말할 수 없는 이유를 세 가지 드세요. (b) 우리 검증 보고서에 추가해야 할 지표와 보고 방식을 제안하세요.

<details><summary>정답과 풀이</summary>

(a) 예시:
1. HD95는 표면점의 95번째 백분위라서 나머지 5%의 더 큰 오차를 숨깁니다. 최악의 경계 오차(HD)는 더 클 수 있습니다.
2. 1.5 mm는 테스트 케이스 **평균**입니다. 케이스별로 보면 훨씬 나쁜 환자가 있을 수 있고, 로봇은 매 환자에게 안전해야 합니다.
3. 관이 끊기면(챌린지 상위팀 예측에서도 단절·분기 사례가 보고됨) 끊긴 구간에는 예측 관이 없어서 "관과의 거리"가 실제보다 훨씬 크게 계산됩니다. 거리 지표는 끊김을 잘 드러내지 못합니다.
4. 그 밖에 테스트 장비의 voxel 간격과 우리 장비가 다르고, 좌우 IAC가 바뀌면 반대편 관을 기준으로 계산하는 위험도 있습니다.

(b) 예시: 케이스별 HD(최댓값)와 그 분포의 최악값, 좌우 IAC 각각의 HD95·HD, 드릴 계획 위치 근처(관심 구간)에서의 국소 경계 오차, 연결 성분 수와 clDice(끊김 검출), 0.5 mm처럼 더 엄격한 NSD, 모두 mm 단위와 HD95 정의(구현 이름)를 명시합니다. 안전 마진은 이런 최악 오차에 기계적 정합 오차를 더해 정하고, 모델 출력만으로 정하지 않습니다.

</details>

## 9. 정리

- ☐ cross-entropy와 soft Dice 손실을 작은 예제로 계산하고, 둘을 더해 쓰는 이유를 설명할 수 있다
- ☐ Dice, IoU, precision, recall을 계산하고 Dice와 IoU를 서로 바꿀 수 있다
- ☐ HD, HD95, ASSD, NSD를 점 집합으로 계산하고, voxel 간격을 곱해 mm로 바꿀 수 있다
- ☐ 멀리 떨어진 작은 FP가 Dice와 HD95에 주는 영향이 다른 이유를 설명할 수 있다
- ☐ 클래스 평균과 그룹 평균, 위상(clDice)과 instance(PQ) 지표가 각각 무엇을 드러내는지 말할 수 있다

## 10. 더 알아보기

- 논문 리뷰: [DentalSegmentator](../2024/2024_Dot_DentalSegmentator.md) — Dice와 1 mm NSD를 함께 보고하고, 하악관에서 두 지표가 크게 갈리는 사례(Fig. 1)가 있습니다.
- 논문 리뷰: [ToothFairy](../2024/2024_Bolelli_ToothFairy.md) — Dice보다 HD95에서 방법 간 차이가 크게 벌어지고, 빈 예측이 평균 HD95를 무한대로 만든 사례가 있습니다.
- 논문 리뷰: [ToothFairy2 Challenge](../2026/2026_Bolelli_ToothFairy2Challenge.md) — 클래스별 순위 평균, 빈 출력 처리 규칙, Foreground-DSC와 Panoptic-DSC의 차이를 볼 수 있습니다.
- 참고 문헌: [Metrics Reloaded (Maier-Hein 외)](https://arxiv.org/abs/2206.01653) — 의료 영상 지표 선택 가이드, [surface Dice (Nikolov 외)](https://arxiv.org/abs/1809.04430), [clDice (Shit 외, 2021 CVPR)](https://arxiv.org/abs/2003.07311), [Panoptic Segmentation (Kirillov 외, 2019 CVPR)](https://arxiv.org/abs/1801.00868)
- 다음 장: [6장 nnU-Net](06_nnUNet.md) — Dice + CE 손실, 후처리, 앙상블을 데이터에 맞춰 자동으로 정하는 프레임워크입니다.
- 용어 정리: [용어집](Glossary.md)
