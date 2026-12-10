# 0장. IOS 치아 분할 큰 그림

> **이 장의 목표**: 이 장을 다 읽으면 IOS 치아 분할이 무엇을 입력받아 무엇을 내놓는지, 치과 로봇에 왜 필요한지, 2018년부터 2026년까지 방법이 어떻게 바뀌어 왔는지 설명하고, 이 과정의 나머지 장이 어떤 순서로 이어지는지 알 수 있습니다.
>
> **선수 장**: 없음 · **소요 시간**: 약 30분 · **난이도**: ★☆☆

## 0. 먼저 풀어 보기

**문제 0-1.** 치열 3D 모델을 받아서 (a) "여기는 치아, 여기는 잇몸"으로 색을 칠하는 일과 (b) 칠한 치아마다 "환자 왼쪽 아래 첫 번째 큰 어금니"처럼 이름을 붙이는 일 중 어느 쪽이 더 어려울까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

(b) 이름 붙이기가 더 어렵습니다. 이웃한 어금니끼리 모양이 비슷하고, 왼쪽과 오른쪽 치아는 거울에 비친 듯 똑같이 생겼습니다. 치아가 빠져 있으면 순서도 밀립니다. 실제로 3DTeethSeg'22 챌린지에서 치아 영역 분할 점수(TSA)는 최고 0.9859였지만 번호까지 맞히는 점수(TIR)는 최고 0.9289였습니다([챌린지 리뷰](../2023/2023_BenHamadou_3DTeethSeg22.md)).

</details>

**문제 0-2.** 로봇이 "36번 치아"에서 작업해야 합니다. 분할 모델이 치아 영역은 완벽하게 칠했는데 번호만 좌우를 바꿔 붙였다면 무슨 일이 생길까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

로봇이 반대쪽 치아(46번)로 갑니다. 영역 분할이 완벽해도 번호가 틀리면 엉뚱한 치아에서 작업하게 됩니다. 그래서 IOS 치아 분할은 "영역"과 "번호"를 따로 평가하고, 로봇에 쓸 때는 번호를 한 번 더 검사해야 합니다([2장](02_FDINumbering.md)).

</details>

## 1. 한 장으로 보기

```mermaid
flowchart LR
    A["구강 스캐너로 촬영<br/>상악·하악 따로"] --> B["치열 3D mesh<br/>vertex 약 10만 개 안팎"]
    B --> C["치아 분할 모델"]
    C --> D["vertex마다 라벨<br/>0 = 잇몸, 11~48 = FDI 번호"]
    C --> E["vertex마다 instance ID<br/>치아 하나 = ID 하나"]
    D --> F["로봇·치료 계획에 사용"]
    E --> F
    F --> G["치관 경계로 공구 경로"]
    F --> H["CBCT와 정합"]
    F --> I["교정 계획"]
```

IOS 치아 분할은 "치열 표면 mesh"를 받아 "표면의 모든 점이 잇몸인지, 몇 번 치아인지"를 내놓는 문제입니다. 결과는 로봇 경로, CBCT 정합, 교정 계획의 출발점이 됩니다.

## 2. 직관

**비유 1: 숫자 색칠 공부.** 어린이용 색칠 공부에는 칸마다 번호가 적혀 있고, 번호에 맞는 색을 칠합니다. IOS 치아 분할은 번호가 **지워진** 색칠 공부를 받아서, 칸의 경계를 스스로 찾고 칸마다 번호까지 맞혀 적는 일입니다.

- **맞는 부분**: 결과가 "표면을 여러 칸으로 나누고 칸마다 이름표를 붙인 것"이라는 점이 같습니다. 칸의 경계(치아와 잇몸이 만나는 선)가 흐릿하면 칠하기 어렵다는 점도 같습니다.
- **틀리는 부분**: 색칠 공부는 평평한 종이지만 치열은 굽은 3D 표면입니다. 칸(치아)들이 서로 붙어 있고, 칸의 개수도 사람마다 다릅니다(빠진 치아, 사랑니).

**비유 2: 아파트 동 번호 매기기.** 항공 사진에서 아파트 건물을 하나씩 찾는 것은 "instance 분할"이고, 각 건물에 "101동, 102동" 번호를 붙이는 것은 "번호 부여(labeling)"입니다. 동 번호는 단지 입구부터 순서대로 붙으므로, 순서를 알면 번호를 추론할 수 있습니다. 치아도 치열궁(dental arch, 치아가 늘어선 U자 곡선)을 따라 순서가 정해져 있습니다.

- **맞는 부분**: "하나씩 찾기"와 "이름 붙이기"가 다른 문제이고, 순서 규칙이 번호 부여를 돕는다는 점이 같습니다.
- **틀리는 부분**: 아파트 동은 철거되어도 번호가 그대로 비어 있지만, 치아가 빠지면 옆 치아가 조금씩 움직여 빈자리가 좁아집니다. 순서만 보고 번호를 매기면 하나씩 밀릴 수 있습니다.

**정확한 정의로 돌아오면**: IOS 치아 분할(intraoral scan tooth segmentation)은 구강 스캐너로 얻은 치열 표면 mesh의 각 vertex(또는 face)에 "잇몸" 또는 "FDI 치아 번호" 라벨과, 치아마다 다른 instance ID를 붙이는 문제입니다.

## 3. 개념 설명

### 3.1 IOS 스캔과 과제 정의

- **왜 필요한가**: 무엇을 입력받고 무엇을 내놓는지 정확히 알아야 모델, 손실 함수, 평가 지표를 고를 수 있습니다.
- **무엇인가**: 구강 스캐너(IOS, Intraoral Scanner)는 입안을 빠르게 훑으며 수천 장의 짧은 3D 측정을 이어 붙여 치열 표면을 만듭니다(→ [1장](01_IOSData.md)). 결과는 **mesh**입니다. mesh는 꼭짓점(vertex) 좌표 목록 `V`와, 꼭짓점 세 개를 이은 삼각형(face) 목록 `F`로 이루어진 3D 표면입니다. 공개 벤치마크 Teeth3DS는 상악·하악 스캔 1,800건에 vertex마다 라벨을 붙였습니다([Teeth3DS 리뷰](../2022/2022_BenHamadou_Teeth3DS.md)).
- **어떻게 하나**: 과제는 세 층으로 나뉩니다.
  1. **의미 분할(semantic segmentation)**: 점마다 클래스를 붙입니다. 가장 단순한 형태는 "치아 / 잇몸" 2클래스입니다.
  2. **instance 분할(instance segmentation)**: 같은 "치아" 클래스 안에서 치아 하나하나를 따로 나눕니다. 붙어 있는 이웃 치아를 갈라내는 것이 핵심입니다(→ [6장](06_InstanceSegmentation.md)).
  3. **번호 부여(labeling, numbering)**: 치아마다 FDI 번호(11~48)를 붙입니다(→ [2장](02_FDINumbering.md)). Teeth3DS는 라벨 JSON에 `labels`(FDI 번호, 0 = 잇몸)와 `instances`(치아 instance ID) 배열을 따로 두고, 두 배열의 길이는 OBJ 파일의 vertex 수와 같습니다.

일부 논문은 좌우를 구분하지 않는 "치아 종류" 라벨만 예측합니다. 예를 들어 TSGCNet은 좌우 대칭 치아를 같은 클래스로 묶은 8클래스(치아 7종 + 잇몸)를 씁니다([TSGCNet 리뷰](../2021/2021_Zhang_TSGCNet.md)). 이런 출력은 로봇이 "36번"을 지정하는 데 바로 쓸 수 없고, 좌우 분리 후처리가 따로 필요합니다.

### 3.2 치과 로봇에 왜 필요한가

- **왜 필요한가**: 로봇은 "어디를, 얼마나 깊이" 작업할지 mm 단위로 알아야 합니다. 스캔 표면만 있고 "어디까지가 이 치아인지"를 모르면 경로를 짤 수 없습니다.
- **무엇인가**: 우리 프로젝트에서 분할 결과가 쓰이는 곳은 세 군데입니다.
  1. **치관 경계로 공구 경로 만들기**: 치아와 잇몸이 만나는 경계선은 공구가 넘어가면 안 되는 안전 경계입니다. 치관(crown, 잇몸 위로 드러난 치아 부분) 영역이 정확해야 삭제·연마 경로를 그 안에 둘 수 있습니다.
  2. **CBCT와 정합**: IOS는 치관 표면이 정밀하지만 치근과 뼈가 없습니다. CBCT(콘빔 CT)는 치근과 뼈를 보지만 표면이 덜 정밀합니다. 두 데이터를 같은 좌표계로 맞추는 정합(registration)에서 "같은 번호 치아끼리" 대응시키면 초기 정렬이 쉬워집니다([STSR 2025 챌린지 리뷰](../../cbct/2025/2025_STSRChallenge.md), → [12장](12_Downstream.md)).
  3. **교정 계획**: 교정 치료 계획은 치아를 하나씩 움직여 보는 시뮬레이션입니다. 치아마다 분리된 mesh가 있어야 각각 옮기고 돌려 볼 수 있습니다.
- **어떻게 하나**: 세 용도 모두 "번호가 맞는 치아별 영역"이 필요하고, 1번 용도는 특히 **경계의 mm 정확도**가 중요합니다. 그런데 표준 지표인 TSA는 치아별 F1 점수라서 경계가 몇 mm 정확한지는 직접 재지 않습니다([Teeth3DS 리뷰](../2022/2022_BenHamadou_Teeth3DS.md)). 경계 지표는 [7장](07_LossAndMetrics.md)에서 다룹니다.

```mermaid
flowchart TD
    S["분할 결과<br/>FDI 라벨 + instance ID"] --> Q1{"번호가 맞는가?"}
    Q1 -->|"아니오"| X["엉뚱한 치아에서 작업<br/>가장 위험한 실패"]
    Q1 -->|"예"| Q2{"경계가 mm 단위로 정확한가?"}
    Q2 -->|"아니오"| Y["잇몸 침범 위험<br/>안전 여유를 크게 잡아야 함"]
    Q2 -->|"예"| Z["공구 경로·CBCT 정합·교정 계획에 사용"]
```

### 3.3 짧은 역사: 2018년부터 2026년까지

- **왜 필요한가**: 새 논문이 "무엇을 이어받아 무엇을 고쳤는지" 알면 훨씬 빨리 읽힙니다.
- **무엇인가**: 흐름은 다섯 단계로 정리됩니다.
  1. **손으로 설계한 특징(hand-crafted feature)**: 딥러닝 이전에는 곡률과 윤곽선으로 경계를 찾았습니다. 결손치, 붙은 치아, 교정 장치에서 자주 실패했습니다. Xu 등(2018, TVCG)은 손으로 설계한 기하 특징을 2D CNN에 넣고 graph cut으로 다듬어 이 시기를 딥러닝으로 넘겼습니다([Xu 리뷰](../2018/2018_Xu_ToothSegLabeling.md)).
  2. **mesh를 직접 학습**: MeshSegNet(2020, TMI)은 삼각형(cell)마다 좌표와 법선을 넣고 이웃 관계를 graph로 학습했습니다([MeshSegNet 리뷰](../2020/2020_Lian_MeshSegNet.md)). TSGCNet(2021, CVPR)은 좌표와 법선을 두 갈래(2-stream)로 따로 학습했습니다([TSGCNet 리뷰](../2021/2021_Zhang_TSGCNet.md)).
  3. **2단계 instance 방법**: TSegNet(2020 온라인, MedIA)은 먼저 치아 중심을 찾고, 중심 주변을 잘라 치아 하나씩 분할했습니다([TSegNet 리뷰](../2020/2020_Cui_TSegNet.md)). Mask-MCNet(2021, Neurocomputing)은 3D 상자(box)를 먼저 찾았습니다([Mask-MCNet 리뷰](../2021/2021_Zanjani_MaskMCNet.md)).
  4. **공개 벤치마크와 transformer**: Teeth3DS(2022, arXiv)와 MICCAI 2022 챌린지가 공통 비교 기준을 만들었습니다. 챌린지 1위 CGIP는 Point Transformer에 PointGroup식 중심 이동 군집을 썼습니다([챌린지 리뷰](../2023/2023_BenHamadou_3DTeethSeg22.md)). TSegFormer(2023, MICCAI)는 transformer와 곡률 기반 손실을 썼고([TSegFormer 리뷰](../2023/2023_Xiong_TSegFormer.md)), CrossTooth(2025, CVPR)는 경계를 지키는 다운샘플링과 다시점 이미지 특징으로 경계 정확도를 높였습니다([CrossTooth 리뷰](../2025/2025_CrossTooth.md)). BATISNet(2025, 프리프린트)은 learnable query로 치아 instance를 바로 예측합니다([BATISNet 리뷰](../2025/2025_BATISNet.md)).
  5. **foundation model 활용**: 3DTeethSAM(2026, AAAI)은 mesh를 여러 방향에서 2D로 렌더링하고, 큰 데이터로 미리 학습된 2D 분할 모델 SAM2를 얼린 채 작은 adapter만 학습했습니다([3DTeethSAM 리뷰](../2026/2026_Lu_3DTeethSAM.md)). TSegAgent(2026, 프리프린트, 공식 GitHub는 MICCAI 2026 논문이라고 표기, 서지 확인 필요)는 SAM3와 VLM(이미지와 글을 함께 다루는 언어 모델)으로 **학습 없이** 분할과 번호 부여를 했습니다([TSegAgent 리뷰](../2026/2026_TSegAgent.md)).
- **어떻게 하나**: 아래 타임라인은 리뷰 폴더의 연도(정식 게재 연도, 프리프린트는 arXiv v1 연도) 기준입니다.

```mermaid
timeline
    title IOS 치아 분할 연구 흐름
    2018 : Xu 수작업 특징과 2D CNN
    2020 : MeshSegNet mesh graph : TSegNet 중심 검출 후 치아별 분할 : PointGroup 범용 offset 투표
    2021 : TSGCNet 좌표와 법선 2-stream : Mask-MCNet 3D box
    2022 : Teeth3DS 공개 벤치마크 : MICCAI 3DTeethSeg 챌린지 : SoftGroup 범용
    2023 : 챌린지 보고서 : TSegFormer transformer : Mask3D 범용 query
    2024 : OneFormer3D 범용 통합 : Teeth3DS+ 랜드마크 추가
    2025 : CrossTooth 경계 보존 : BATISNet query 기반
    2026 : 3DTeethSAM SAM2 다시점 : TSegAgent 학습 없는 SAM3와 VLM : SegDINO3D 범용
```

수치는 데이터셋이 서로 달라서 직접 비교하면 안 됩니다. 예를 들어 TSegNet의 DSC 98.0%는 비공개 2,000개 모델, TSegFormer의 mIoU 94.34는 비공개 16,000 스캔, 3DTeethSAM의 T-mIoU 91.90%는 Teeth3DS 공식 테스트 600건에서 잰 값입니다. 공정한 비교 방법은 [11장](11_BenchmarksData.md)에서 다룹니다.

### 3.4 범용 3D instance 분할과의 관계

- **왜 필요한가**: IOS 치아 분할의 핵심 아이디어 상당수가 실내 장면(ScanNet 등) 3D instance 분할에서 왔습니다. 범용 흐름을 알면 IOS 논문의 설계 이유가 보입니다.
- **무엇인가**: 범용 흐름은 PointGroup(2020, CVPR: 점마다 물체 중심까지의 offset을 예측해 모으기) → SoftGroup(2022, CVPR: 애매한 점을 여러 후보에 넣기) → Mask3D(2023, ICRA: transformer query가 mask를 바로 예측) → OneFormer3D(2024, CVPR: instance·semantic·panoptic 통합) → SegDINO3D(2026, AAAI: 2D foundation model 특징 활용)입니다([PointGroup](../2020/2020_Jiang_PointGroup.md), [SoftGroup](../2022/2022_Vu_SoftGroup.md), [Mask3D](../2023/2023_Schult_Mask3D.md), [OneFormer3D](../2024/2024_Kolodiazhnyi_OneFormer3D.md), [SegDINO3D](../2026/2026_SegDINO3D.md)).
- **어떻게 하나**: IOS 쪽은 이 흐름을 따라왔습니다. 중심 투표(PointGroup → TSegNet, 챌린지 1위 CGIP), query 기반 mask(Mask3D → BATISNet), 2D foundation model 활용(SegDINO3D, 3DTeethSAM → TSegAgent) 순서입니다. 다만 치아는 일반 물체와 세 가지가 다릅니다. (1) 개수가 최대 32개로 정해져 있고 치열궁을 따라 **순서**가 있습니다. (2) 이웃 치아가 서로 **붙어** 있습니다. (3) 좌우가 거울처럼 **대칭**입니다. 이 차이를 이용한 후처리(예: 챌린지 3위 IGIP의 치열궁 곡선 기반 번호 교정)가 번호 정확도를 크게 올립니다. 범용 모델의 ScanNet 사전학습 가중치는 비상업 약관이라, 구조만 가져오고 IOS 데이터로 다시 학습해야 합니다([ios/README](../README.md)).

### 3.5 이 과정의 구성

- **왜 필요한가**: 어느 장이 무엇을 다루는지 알면 필요한 장부터 골라 읽을 수 있습니다.
- **무엇인가**: 과정은 네 부분과 실습 장으로 되어 있습니다.

| 부 | 장 | 다루는 내용 |
| --- | --- | --- |
| 1부 데이터 | [1장](01_IOSData.md), [2장](02_FDINumbering.md), [3장](03_MeshGeometry.md) | 스캐너와 mesh 파일, FDI 번호, 법선·곡률·이웃 |
| 2부 3D 딥러닝 | [4장](04_PointNet.md), [5장](05_GraphMeshNets.md), [9장](09_TransformersSparseConv.md) | 점 집합 신경망, graph·mesh 신경망, transformer와 sparse conv |
| 3부 instance 분할 | [6장](06_InstanceSegmentation.md), [7장](07_LossAndMetrics.md), [8장](08_ToothSegPipelines.md) | 3D instance 분할, 손실과 지표(TSA·TLA·TIR), 치아 분할 파이프라인 |
| 4부 최신 흐름 | [10장](10_FoundationModels.md), [11장](11_BenchmarksData.md), [12장](12_Downstream.md), [13장](13_Trends2026.md) | foundation model, 벤치마크·라이선스, 후속 활용, 2026 동향 |
| 실습 | [14장](14_HandsOn.md) | 공개 데이터와 코드로 무엇부터 돌려 볼지 |

- **어떻게 하나**: 처음이라면 1부를 순서대로 읽고, 3장 뒤에 2부, 2장과 5장 뒤에 3부로 넘어갑니다. 전체 학습 순서 그림은 [README](README.md)에 있습니다.

## 4. 수식

이 장은 큰 그림이므로 식 두 개만 봅니다.

**식 1. 과제를 함수로 쓰기**

$$
f_\theta(V, F) = \{(y_i, s_i)\}_{i=1}^{N}, \qquad
y_i \in \{0\} \cup \mathcal{T}, \qquad
\mathcal{T} = \{11, \ldots, 18,\ 21, \ldots, 28,\ 31, \ldots, 38,\ 41, \ldots, 48\}
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `V, F` | mesh의 vertex 좌표 집합, face(삼각형) 집합 | `V`는 `N×3` (mm), `F`는 `M×3` 정수 |
| `N` | vertex 개수 | 스캔당 수만~수십만 |
| `f_theta` | 학습 가능한 분할 모델 (파라미터 `theta`) | - |
| `y_i` | i번째 vertex의 라벨: 0 = 잇몸, 나머지 = FDI 번호 | `{0} ∪ T` |
| `s_i` | i번째 vertex의 instance ID: 같은 치아면 같은 값 | 정수 |
| `T` | 영구치 FDI 번호 32개의 집합 | 11~48 |

**말로 풀면**: 모델은 mesh 전체를 보고 vertex마다 "잇몸인가, 몇 번 치아인가"와 "몇 번째 치아 덩어리인가"를 내놓습니다. 라벨 클래스 수는 잇몸 포함 `C = 33`입니다. 영구치만 다루는 경우이고, 유치(51~85)는 [2장](02_FDINumbering.md)에서 봅니다.

**식 2. 3DTeethSeg'22 종합 점수**

$$
\text{Score} = \frac{1}{3}\left(e^{-\text{TLA}} + \text{TSA} + \text{TIR}\right)
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `TLA` | 치아 위치 오차: 정답 중심과 예측 중심 거리를 치아 크기로 나눈 평균 (낮을수록 좋음) | 0 이상 |
| `exp(-TLA)` | TLA를 "높을수록 좋음"으로 바꾼 값 | 0~1 |
| `TSA` | 치아 instance별 F1 점수의 평균 (분할 정확도) | 0~1 |
| `TIR` | 위치와 번호를 모두 맞힌 치아의 비율 (번호 정확도) | 0~1 |

**말로 풀면**: 챌린지는 "어디 있는가(TLA)", "영역을 잘 칠했는가(TSA)", "번호까지 맞혔는가(TIR)"를 따로 재고 평균을 냈습니다. 논문 본문에는 Score의 정의가 빠져 있지만, 6팀 값을 계산해 보면 마지막 자리 반올림 차이(문제 8-5)를 빼고 세 지표의 산술 평균과 맞습니다([챌린지 리뷰](../2023/2023_BenHamadou_3DTeethSeg22.md)). 지표의 자세한 정의는 [7장](07_LossAndMetrics.md)에서 배웁니다.

## 5. 손으로 풀어 보는 예제

**예제 5-1. vertex 라벨 배열에서 치아 수 세기**

아주 작은 "스캔"에 vertex가 20개 있고, Teeth3DS 형식의 라벨이 다음과 같습니다.

`labels = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11, 11, 11, 21, 21, 21, 22, 22, 12, 12]`

1. 0이 아닌 값만 모읍니다: 11, 11, 11, 21, 21, 21, 22, 22, 12, 12
2. 서로 다른 번호: {11, 12, 21, 22} → 치아 **4개**
3. 번호별 vertex 수: 11번 3개, 12번 2개, 21번 3개, 22번 2개
4. 잇몸 비율: 0이 10개 / 전체 20개 = **0.5**

실제 스캔은 vertex가 수만~수십만 개지만 계산 방법은 같습니다.

**예제 5-2. Teeth3DS의 턱당 평균 치아 수**

Teeth3DS는 스캔 1,800건에 치아 23,999개, 학습 1,200건에 16,004개, 테스트 600건에 7,995개입니다([Teeth3DS 리뷰](../2022/2022_BenHamadou_Teeth3DS.md)).

1. 전체: 23,999 / 1,800 = **13.33**개
2. 학습: 16,004 / 1,200 = **13.34**개, 테스트: 7,995 / 600 = **13.32**개 (반올림)
3. 한 턱에 영구치는 최대 16개이므로 13.33 / 16 = **83.3%** 입니다.

사랑니가 없는 턱이 많고(번호당 36~47개뿐), 14개 치아 턱이 가장 흔하기 때문입니다. 모델은 "치아 개수가 정해져 있지 않다"는 것을 처리해야 합니다.

**예제 5-3. 챌린지 종합 점수 검산**

1위 CGIP는 Exp(−TLA) 0.9658, TSA 0.9859, TIR 0.9100입니다.

1. 합: 0.9658 + 0.9859 + 0.9100 = 2.8617
2. 평균: 2.8617 / 3 = **0.9539** (표의 Score와 같음)

2위 FiboSeg는 (0.9924 + 0.9293 + 0.9223) / 3 = 2.8440 / 3 = **0.9480**입니다. FiboSeg는 위치(0.9924)가 1위였지만 영역 분할(0.9293)이 낮아 종합 2위가 됐습니다.

## 6. 코드로 확인

```python
import numpy as np

# 예제 5-1: vertex 라벨 배열에서 치아 수와 잇몸 비율 (0 = 잇몸, 나머지 = FDI)
labels = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                   11, 11, 11, 21, 21, 21, 22, 22, 12, 12])
teeth, counts = np.unique(labels[labels > 0], return_counts=True)
print("치아 번호:", teeth, "치아별 vertex 수:", counts)
print("치아 수:", len(teeth), " 잇몸 비율:", np.mean(labels == 0))

# 예제 5-2: Teeth3DS 규모 (리뷰 Table 1, 2의 값)
scans, teeth_all = 1800, 23999
tr_scans, tr_teeth, te_scans, te_teeth = 1200, 16004, 600, 7995
print("턱당 평균 치아 수:", round(teeth_all / scans, 2),
      "학습:", round(tr_teeth / tr_scans, 2), "테스트:", round(te_teeth / te_scans, 2))
print("최대 16개 대비:", round(teeth_all / scans / 16 * 100, 1), "%")

# 예제 5-3: 3DTeethSeg'22 종합 점수 = 세 지표 평균 (챌린지 리뷰 Table 2)
teams = {"CGIP": (0.9658, 0.9859, 0.9100), "FiboSeg": (0.9924, 0.9293, 0.9223)}
for name, m in teams.items():
    print(name, "Score =", round(float(np.mean(m)), 4))

# 출력:
# 치아 번호: [11 12 21 22] 치아별 vertex 수: [3 2 3 2]
# 치아 수: 4  잇몸 비율: 0.5
# 턱당 평균 치아 수: 13.33 학습: 13.34 테스트: 13.32
# 최대 16개 대비: 83.3 %
# CGIP Score = 0.9539
# FiboSeg Score = 0.948
```

5절 손계산과 같습니다. 실제로는 Teeth3DS의 OBJ와 JSON을 읽어 `labels` 배열을 만들고 같은 코드로 셉니다. PyTorch Geometric에는 `torch_geometric.datasets.Teeth3DS` 로더도 있습니다([Teeth3DS 리뷰](../2022/2022_BenHamadou_Teeth3DS.md), → [14장](14_HandsOn.md)).

## 7. 자주 하는 오해

- ❌ **오해**: 치아 영역만 잘 칠하면(semantic 분할) 로봇에 충분하다.
  ✅ **실제**: 로봇은 "몇 번 치아"인지 알아야 합니다. 치아 영역을 치아 하나씩 나누고(instance) 번호를 붙여야 하며, 번호 오류가 영역 오류보다 더 위험합니다.
- ❌ **오해**: 논문마다 보고한 mIoU나 DSC를 나란히 놓고 비교하면 어느 방법이 좋은지 알 수 있다.
  ✅ **실제**: 데이터셋, 클래스 정의(8클래스, 16클래스, 33클래스), 다운샘플 점 수가 논문마다 다릅니다. TSGCNet은 자체 80개 모델에서 mIoU 88.99였지만, 16,000 스캔에서 다른 그룹이 다시 돌렸을 때는 80.85였습니다([TSGCNet 리뷰](../2021/2021_Zhang_TSGCNet.md)).
- ❌ **오해**: TSA가 0.98이면 치아-잇몸 경계도 거의 정확하다.
  ✅ **실제**: TSA는 치아별 F1의 평균이라 경계선의 mm 오차를 직접 재지 않습니다. 경계 근처 몇 줄의 vertex가 틀려도 치아 전체 F1에는 작게 반영됩니다.
- ❌ **오해**: 공개 데이터(Teeth3DS)로 학습한 모델은 제품에 그대로 넣을 수 있다.
  ✅ **실제**: Teeth3DS는 CC BY-NC-ND 4.0이라 상업 이용에는 별도 계약이 필요하고, 환자의 약 70%가 16세 미만이라 성인 임플란트 환자와 분포가 다릅니다([Teeth3DS 리뷰](../2022/2022_BenHamadou_Teeth3DS.md), → [11장](11_BenchmarksData.md)).

## 8. 연습문제

**문제 8-1 (★).** IOS 치아 분할 결과에서 한 vertex가 가질 수 있는 정보 두 가지를 쓰고, TSGCNet처럼 좌우를 합친 8클래스 출력이 로봇 작업 지시("36번 치아")에 바로 쓰이지 못하는 이유를 설명하세요.

<details><summary>정답과 풀이</summary>

vertex마다 (1) 라벨(0 = 잇몸 또는 FDI 번호)과 (2) instance ID(어느 치아 덩어리인가)를 가집니다. 8클래스 출력은 "첫 번째 큰 어금니" 같은 종류만 알려 주고 왼쪽(36)인지 오른쪽(46)인지, 위(16·26)인지 아래인지를 구분하지 않습니다. 또 같은 종류의 두 치아가 하나의 클래스로 묶여 있어 치아 하나씩 떼어 내려면 좌우 분리 후처리가 필요합니다.

</details>

**문제 8-2 (★).** 다음 방법들을 (가) mesh graph 학습, (나) 중심 검출 후 치아별 분할, (다) query 기반 mask, (라) 2D foundation model 활용 중 하나로 분류하세요: MeshSegNet, TSegNet, BATISNet, 3DTeethSAM.

<details><summary>정답과 풀이</summary>

MeshSegNet → (가), TSegNet → (나), BATISNet → (다), 3DTeethSAM → (라). MeshSegNet은 삼각형마다 이웃 graph를 학습하고, TSegNet은 치아 중심을 먼저 찾은 뒤 주변을 잘라 분할합니다. BATISNet은 Mask3D처럼 learnable query가 치아 mask를 바로 내고, 3DTeethSAM은 mesh를 2D로 렌더링해 SAM2로 분할한 뒤 3D로 되돌립니다.

</details>

**문제 8-3 (★★).** Teeth3DS 학습셋은 1,200 스캔에 치아 16,004개입니다. 모든 턱에 영구치 16개가 다 있다면 치아는 몇 개였을까요? 실제로 채워진 비율과 비어 있는 비율을 구하세요.

<details><summary>정답과 풀이</summary>

1,200 × 16 = **19,200**개입니다. 채워진 비율은 16,004 / 19,200 = **0.8335**(83.4%), 비어 있는 비율은 1 − 0.8335 = **0.1665**(16.6%)입니다. 빈자리의 상당 부분은 사랑니입니다. 모델은 "번호 슬롯 32개를 항상 채우는" 방식이 아니라 "있는 치아만 찾는" 방식이어야 합니다.

</details>

**문제 8-4 (★★).** 챌린지 표의 Exp(−TLA) 값으로 원래 TLA(정규화 거리)를 구하세요. (a) CGIP 0.9658, (b) 6위 팀 0.6242. TLA 0.47은 어떤 뜻일까요?

<details><summary>정답과 풀이</summary>

TLA = −ln(Exp(−TLA))입니다. (a) −ln 0.9658 = **0.0348**, (b) −ln 0.6242 = **0.4713**. TLA는 중심 거리를 치아 크기로 나눈 평균이므로 (a)는 평균적으로 치아 크기의 약 3.5%만큼 벗어났다는 뜻입니다. (b)의 0.47은 치아 크기의 절반 가까이 벗어났다는 뜻인데, TLA는 치아를 놓치면 치아당 5를 더하므로 일부 치아 누락만으로도 이렇게 커질 수 있습니다(원인은 원문 미확인).

</details>

**문제 8-5 (★★).** 3위 IGIP의 지표는 Exp(−TLA) 0.9244, TSA 0.9750, TIR 0.9289이고 표의 Score는 0.9427입니다. 세 값의 평균을 소수점 넷째 자리까지 계산해 표와 비교하고, 차이가 난다면 이유를 추측하세요.

<details><summary>정답과 풀이</summary>

(0.9244 + 0.9750 + 0.9289) / 3 = 2.8283 / 3 = 0.942767 → 반올림하면 **0.9428**로, 표의 0.9427과 마지막 자리가 1 다릅니다. 표의 세 지표가 이미 반올림된 값이라, 반올림 전 값으로 평균을 낸 뒤 반올림(또는 버림)하면 마지막 자리가 달라질 수 있습니다. 순위 해석에는 영향이 없지만, 논문 수치를 재현할 때 마지막 자리 차이는 이런 이유로 생길 수 있습니다.

</details>

**문제 8-6 (★★★).** 실내 장면 3D instance 분할(ScanNet의 의자, 책상)과 비교해 IOS 치아 분할만의 특징 세 가지를 들고, 각 특징을 방법 설계에 어떻게 이용할 수 있는지 쓰세요.

<details><summary>정답과 풀이</summary>

1. **개수 상한과 순서**: 치아는 턱당 최대 16개이고 치열궁을 따라 정해진 순서가 있습니다. → 번호 후처리에서 "번호가 치열궁 순서대로 증가하는가"를 검사하고 고칩니다(IGIP의 치열궁 곡선 후처리, [2장](02_FDINumbering.md)).
2. **이웃 치아가 붙어 있음**: 의자들은 보통 떨어져 있지만 치아는 접촉점에서 붙어 있습니다. → 중심 투표(점을 치아 중심 쪽으로 옮긴 뒤 군집)나 치아별 crop으로 붙은 치아를 가릅니다([6장](06_InstanceSegmentation.md)).
3. **좌우 대칭**: 11번과 21번은 거울상입니다. → 좌우 반전 증강을 할 때 라벨도 함께 바꾸고, 좌우 판단은 모양이 아닌 위치(정중선 기준)로 합니다.

그 밖에 "경계가 얇고 곡률이 큼"을 들어 곡률 가중 샘플링(CrossTooth)이나 곡률 기반 손실(TSegFormer)을 답해도 맞습니다.

</details>

**문제 8-7 (★★★, 우리 프로젝트).** 우리 로봇이 성인 환자의 하악 왼쪽 첫 번째 큰 어금니(36번) 주변에서 작업합니다. (a) 분할 결과 중 무엇이 필요한지 두 가지, (b) 가장 위험한 실패 두 가지, (c) 실패를 막기 위한 검사 두 가지를 쓰세요.

<details><summary>정답과 풀이</summary>

- (a) ① 36번 라벨이 붙은 vertex 집합(치관 영역)과 그 둘레의 치아-잇몸 경계선, ② 이웃 치아(35, 37)와의 경계. CBCT와 정합할 때는 다른 치아의 번호와 영역도 필요합니다.
- (b) ① **좌우·상하 번호 오류**: 36을 46이나 26으로 붙이면 다른 치아로 갑니다. ② **경계 오류**: 잇몸 쪽으로 영역이 번지면 공구 경로가 잇몸을 침범합니다. 그 밖에 결손치 때문에 번호가 하나씩 밀리는 오류도 위험합니다.
- (c) ① 번호 검사: 검출된 치아 수, 번호가 치열궁 순서대로 이어지는지, 좌우 위치가 정중선 기준과 맞는지 확인합니다([2장](02_FDINumbering.md)). ② 경계 검사: 경계 vertex의 곡률(오목한 곳인지, [3장](03_MeshGeometry.md))과 CBCT 치아 분할 결과를 겹쳐 mm 오차를 확인합니다. 둘 중 하나라도 통과하지 못하면 의사가 확인한 뒤에만 작업합니다. Teeth3DS는 환자 약 70%가 16세 미만이라 성인 데이터로 따로 검증해야 한다는 점도 덧붙이면 좋습니다.

</details>

## 9. 정리

- ☐ IOS 치아 분할의 입력(mesh `V, F`)과 출력(vertex별 FDI 라벨 + instance ID)을 설명할 수 있다
- ☐ 의미 분할, instance 분할, 번호 부여의 차이와 로봇에 셋 다 필요한 이유를 설명할 수 있다
- ☐ 분할 결과가 공구 경로, CBCT 정합, 교정 계획에 각각 어떻게 쓰이는지 말할 수 있다
- ☐ 수작업 특징 → mesh 학습 → 2단계 instance → transformer → foundation model로 이어지는 흐름을 말할 수 있다
- ☐ 범용 3D instance 분할과 IOS 치아 분할의 공통점과 차이(순서, 접촉, 대칭)를 설명할 수 있다

## 10. 더 알아보기

- 논문 리뷰 목록: [ios/README.md](../README.md)
- 벤치마크: [Teeth3DS](../2022/2022_BenHamadou_Teeth3DS.md) · [3DTeethSeg'22 챌린지](../2023/2023_BenHamadou_3DTeethSeg22.md)
- IOS 대표 방법: [Xu](../2018/2018_Xu_ToothSegLabeling.md) · [MeshSegNet](../2020/2020_Lian_MeshSegNet.md) · [TSegNet](../2020/2020_Cui_TSegNet.md) · [Mask-MCNet](../2021/2021_Zanjani_MaskMCNet.md) · [TSGCNet](../2021/2021_Zhang_TSGCNet.md) · [TSegFormer](../2023/2023_Xiong_TSegFormer.md)
- 2025년 이후 리뷰: [CrossTooth](../2025/2025_CrossTooth.md) (2025, CVPR) · [BATISNet](../2025/2025_BATISNet.md) (2025, 프리프린트) · [3DTeethSAM](../2026/2026_Lu_3DTeethSAM.md) (2026, AAAI) · [TSegAgent](../2026/2026_TSegAgent.md) (2026, 프리프린트) · [SegDINO3D](../2026/2026_SegDINO3D.md) (2026, AAAI)
- 범용 3D instance 분할: [PointGroup](../2020/2020_Jiang_PointGroup.md) · [SoftGroup](../2022/2022_Vu_SoftGroup.md) · [Mask3D](../2023/2023_Schult_Mask3D.md) · [OneFormer3D](../2024/2024_Kolodiazhnyi_OneFormer3D.md)
- 함께 볼 CBCT 자료: [STSR 2025 챌린지](../../cbct/2025/2025_STSRChallenge.md) · [CBCT 학습 자료](../../cbct/study/README.md)
- 다음 장: [1장 구강 스캔 데이터](01_IOSData.md)
- 용어 정리: [용어집](Glossary.md)
