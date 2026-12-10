# 10장. foundation model 활용

> **이 장의 목표**: 이 장을 다 읽으면 2D foundation model(SAM 계열, DINO 계열)과 VLM을 3D 치아 분할에 쓰는 세 가지 방법(다시점 렌더링 후 역투영 투표, 2D 특징을 3D 네트워크에 융합, VLM agent로 번호 부여)을 설명하고, vertex를 렌더링 화면에 투영해 가시성을 확인하고 여러 시점의 라벨 투표로 최종 라벨을 직접 정할 수 있습니다. zero-shot과 fine-tune의 장단점, 라이선스와 외부 API 의존성도 판단할 수 있습니다.
>
> **선수 장**: [8장 치아 분할 파이프라인](08_ToothSegPipelines.md), [9장 Transformer와 sparse conv](09_TransformersSparseConv.md), [NVS 1장 카메라 모델](../../nvs/study/01_Camera.md) · **소요 시간**: 약 50분 · **난이도**: ★★★

## 0. 먼저 풀어 보기

**문제 0-1.** 처음 보는 기계 부품 사진을 받았습니다. 부품 이름은 모르지만 "부품 하나하나의 윤곽"은 딸 수 있을까요? 이름을 붙이는 일과 윤곽을 따는 일 중 어느 쪽이 더 어려울까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

윤곽은 딸 수 있고, 이름을 붙이는 쪽이 더 어렵습니다. SAM 같은 2D foundation model도 같습니다. 물체 경계는 잘 찾지만 그것이 "몇 번 치아"인지는 모릅니다(class-agnostic). 그래서 3DTeethSAM은 번호 분류기를 따로 학습하고, TSegAgent는 번호 부여를 VLM에 맡깁니다. 실제로 TSegAgent에서 SAM3만으로는 치아/비치아 F1(TSA)이 96.45%였지만 instance와 위치 지표(TLA)는 75.21%에 그쳤습니다.

</details>

**문제 0-2.** 조각상을 세 방향에서 찍고 사진마다 "코"를 칠했습니다. 그런데 두 장에서는 코가 손에 가려져, 그 자리에 손을 칠했습니다. 조각상 표면의 그 점이 코인지 손인지 다수결로 정하면 어떻게 될까요?

<details><summary>정답</summary>

가려진 두 장이 "손"에 투표하므로 다수결은 "손"이 됩니다. 틀린 답입니다. 그 점이 그 사진에서 **실제로 보였는지**(가시성)를 먼저 확인하고, 보인 사진의 표만 세야 합니다. 예제 5-2가 바로 이 상황을 치아로 계산합니다.

</details>

## 1. 한 장으로 보기

```mermaid
flowchart LR
    A["IOS mesh<br/>정렬 완료"] --> R["다시점 렌더링<br/>카메라 K, R, t 지정<br/>RGB + z-buffer 깊이"]
    R --> F1["SAM2 + adapter<br/>(3DTeethSAM, 지도학습)"]
    R --> F2["SAM3 + text 'tooth'<br/>(TSegAgent, zero-shot)"]
    R --> F3["DINO 계열 특징<br/>(SegDINO3D식 융합)"]
    F1 --> B["역투영<br/>vertex → 픽셀, 가시성 검사"]
    F2 --> B
    F3 --> N["3D 네트워크 입력 특징으로 붙이기"]
    B --> V["시점 간 투표 / mask 병합"]
    V --> G["graph cut으로 빈 곳 메우기"]
    G --> L["번호 부여<br/>분류기 또는 VLM agent"]
    N --> L
    L --> O["vertex마다 FDI 번호"]
```

핵심은 **3D 문제를 2D 문제로 바꿔 대규모 2D 사전학습을 빌려 쓰는 것**입니다. 렌더링은 카메라 파라미터와 깊이를 정확히 알기 때문에, 2D 결과를 3D로 되돌리는 계산이 실제 사진보다 오히려 깔끔합니다.

## 2. 직관

**비유: 외국어에 능숙한 통역사에게 치과 일을 맡기기.** 수십억 개 문장으로 언어를 익힌 통역사(foundation model)가 있습니다. (1) 치과 용어집 몇 쪽만 따로 가르치면(adapter 학습) 금방 쓸 만해집니다. (2) 아무것도 가르치지 않고 "치아를 찾아 주세요"라고만 말해도 꽤 해냅니다(zero-shot). (3) 통역사가 정리한 메모(특징)를 받아 우리 직원이 최종 판단을 내릴 수도 있습니다(특징 융합).

- **맞는 부분**: 일반 능력이 이미 커서 우리 쪽 라벨이 적어도 출발할 수 있고, 드문 상황(사랑니 같은 희귀 클래스)에서 특히 도움이 된다는 점이 맞습니다. 3DTeethSAM은 사랑니 IoU 83.29%로 차순위 ToothGroupNet 68.2%보다 15점 이상 높았습니다.
- **틀리는 부분**: 통역사는 IOS 렌더링 이미지나 FDI 번호 체계를 배운 적이 없습니다. 또 통역사를 외부에서 불러야 한다면(API) 환자 데이터가 밖으로 나가고, 고용 계약(라이선스)도 따져야 합니다.

**정확한 정의로 돌아오면**: foundation model은 대규모 데이터로 사전학습되어 여러 하위 작업에 재사용되는 모델입니다. IOS에서는 mesh를 여러 시점의 2D 이미지로 렌더링해 이 모델에 넣고, 그 출력(mask, 특징, 텍스트 판단)을 카메라 기하로 3D vertex에 되돌려 씁니다.

## 3. 개념 설명

### 3.1 foundation model이란 무엇이고 왜 IOS에 필요한가

- **왜 필요한가**: 가장 큰 공개 IOS 데이터인 Teeth3DS가 1,800 스캔입니다([11장](11_BenchmarksData.md)). 반면 SAM은 이미지 1,100만 장과 mask 11억 개(SA-1B)로 학습했습니다([SAM 논문](https://arxiv.org/abs/2304.02643)). 3D 라벨만으로는 드문 형태(사랑니, 보철, 결손)를 충분히 배우기 어렵습니다.
- **무엇인가**: 사전학습 모델을 쓰는 방식은 세 단계로 나뉩니다. **zero-shot**은 가중치를 하나도 바꾸지 않고 prompt만 줍니다. **adapter(또는 parameter-efficient) 학습**은 원래 가중치를 얼리고 작은 모듈만 학습합니다. **fine-tune**은 원래 가중치까지 고칩니다.
- **어떻게 하나**: IOS는 2D 모델 입력이 아니므로 다리가 필요합니다. 가장 흔한 다리는 **다시점 렌더링**입니다(3.2절). 렌더링 이미지는 색 대신 음영, 법선, 곡률 heatmap을 입히기도 합니다(TSegAgent는 곡률 heatmap, 3DTeethSeg'22의 FiboSeg는 법선 RGB + depth).

### 3.2 2D→3D lifting: 렌더링, 투영, 가시성, 투표

- **왜 필요한가**: 2D 모델은 픽셀에 답을 줍니다. 우리는 vertex에 답이 필요합니다.
- **무엇인가**: vertex X를 카메라 c로 투영해 픽셀 (u, v)를 얻고, 그 픽셀의 2D 라벨을 vertex의 "한 표"로 씁니다. 투영은 [NVS 1장](../../nvs/study/01_Camera.md)의 핀홀 모델 `x_c = R X + t`, `u = f_x x_c / z_c + c_x`, `v = f_y y_c / z_c + c_y`입니다(OpenCV 관례). 단, 그 픽셀에 실제로 보이는 것이 이 vertex인지 확인해야 합니다. 렌더러가 픽셀마다 가장 가까운 표면 깊이를 기록한 **z-buffer**와 vertex 깊이 `z_c`를 비교해 같으면 보이는 것, 더 멀면 가려진 것입니다.
- **어떻게 하나 (3DTeethSAM)**: 정규화한 mesh를 고정 시점들에서 512×512로 렌더링하고(공개 코드 기본 7 views), 시점별 2D mask를 vertex에 되돌려 **최빈값 투표**를 한 뒤 graph cut으로 구멍을 메우고 경계를 보정합니다. 어느 시점에서도 보이지 않는 vertex(깊은 치간부, 언더컷)는 표를 받지 못해 graph cut에 의존합니다([3DTeethSAM 리뷰](../2026/2026_Lu_3DTeethSAM.md), 2026 AAAI).
- **한계**: 2D에서 3D로 되돌릴 때 경계 정밀도를 잃기 쉽습니다. 3DTeethSeg'22에서 2D 다시점 방식의 FiboSeg는 위치 지표(Exp(−TLA)) 1위였지만 분할 지표 TSA는 0.9293으로 낮았습니다([3DTeethSeg'22 리뷰](../2023/2023_BenHamadou_3DTeethSeg22.md)). 3DTeethSAM도 B-IoU가 70.05%입니다.

### 3.3 SAM, SAM2, SAM3: 무엇으로 prompt하는가

- **왜 필요한가**: SAM 계열은 "무엇을 분할할지"를 prompt로 받습니다. prompt 종류가 자동화 가능성을 정합니다.
- **무엇인가**:
  - **SAM**(Kirillov et al., ICCV 2023): 점(positive/negative), 박스, mask로 prompt합니다. 출력에 클래스가 없습니다.
  - **SAM2**(Ravi et al., 2024, ICLR 2025): 이미지와 동영상으로 확장하고 memory로 프레임 사이 객체를 추적합니다. prompt 종류는 점, 박스, mask입니다. 코드와 가중치가 **Apache-2.0**입니다.
  - **SAM3**(2025 arXiv, ICLR 2026): **promptable concept segmentation**을 합니다. "red apple" 같은 **짧은 명사구 text**나 **이미지 예시(positive/negative exemplar)**, 또는 둘을 함께 주면 그 개념에 해당하는 **모든 instance**를 찾아 mask와 ID를 돌려줍니다. 점·박스·mask 같은 시각 prompt도 받습니다. 라이선스는 Meta의 **SAM License**이고 가중치는 접근 승인이 필요합니다([SAM3 저장소](https://github.com/facebookresearch/sam3), [arXiv 2511.16719](https://arxiv.org/abs/2511.16719)).
- **어떻게 하나 (IOS 사례)**: 3DTeethSAM은 SAM2를 얼리고, 사람 대신 prompt embedding을 만드는 모듈(PEG, learnable query 16개), mask 정제기, 번호 분류기를 학습했습니다. 이 모듈 대신 **정답 mask 중심점을 점 prompt로 넣으면 T-mIoU가 91.90 → 52.46으로 무너졌습니다**. 점 하나로는 "치아 전체인지, 교두 하나인지, 치열 전체인지"가 모호하고 번호 정보도 없기 때문으로 해석됩니다. TSegAgent는 SAM3에 text "tooth"를 주는 것만으로 학습 없이 치아 후보를 얻었습니다([TSegAgent 리뷰](../2026/2026_TSegAgent.md), 2026 프리프린트).

### 3.4 DINO 특징 융합과 VLM agent

- **왜 필요한가**: mask만 되돌리면 2D 모델이 가진 풍부한 중간 정보를 버리게 됩니다. 또 번호 부여는 "왼쪽 위 두 번째"처럼 순서와 대칭을 따지는 추론이라 분할 모델이 약한 부분입니다.
- **무엇인가 (DINO)**: 이름이 비슷한 두 계열을 구분해야 합니다. **DINOv2**(2023, Apache-2.0, patch 14)와 **DINOv3**(2025, arXiv 프리프린트, 학회 게재 여부 확인 필요, DINOv3 License, patch 16)는 라벨 없이 학습한 범용 ViT 특징 추출기입니다. 반면 SegDINO3D가 쓰는 **DINO-X, Grounding DINO**는 DETR 계열 **물체 검출기**입니다. SegDINO3D(2026 AAAI)는 점마다 가장 가까운 가시 시점 3개에서 2D 특징을 뽑아 평균해 3D sparse conv encoder에 넣고, 2D 검출기의 object query(최대 2,048개)를 decoder 메모리로 써서 ScanNet200 val mAP를 30.2 → 40.2로 올렸습니다([SegDINO3D 리뷰](../2026/2026_SegDINO3D.md)). 실내 장면용 방법이고 IOS 실험은 없습니다. IOS에 쓰려면 렌더링으로 posed RGB-D를 만들어야 합니다.
- **무엇인가 (VLM agent)**: TSegAgent는 SAM3가 찾은 치아 instance에 임시 ID를 찍은 렌더링 이미지와 치아별 OBB(방향 있는 박스) 크기 텍스트를 VLM(논문은 ChatGPT 5.2)에 주고, 4라운드 대화로 비치아 제거 → 중절치 식별 → 전체 번호 → 대칭·순서·부피 검사와 수정을 시킵니다. 치열궁 2차 곡선으로 ID를 미리 정렬해 두는 것도 핵심입니다.
- **어떻게 하나 (결과 읽기)**: Teeth3DS에서 학습 없이 mIoU 93.37%였고, 석고 모델 위주 자체 데이터 340건에서 TLA 96.68%로 가장 견고했습니다. 하지만 **모든 치아 번호가 맞은 스캔 비율(TIR₌₁)은 자체 데이터에서 51.96%** 로, 스캔 절반 정도는 어딘가 번호가 틀립니다. 대화를 라운드로 나누지 않고 한 번에 물으면 mIoU가 10.23 떨어졌습니다.

```mermaid
sequenceDiagram
    participant S as SAM3 + 다시점 병합
    participant A as 치열궁 정렬 + OBB 크기
    participant L as VLM
    S->>A: 치아 후보 instance (임시 ID)
    A->>L: ID 찍은 렌더링 + 크기 텍스트
    L->>A: 1라운드: 잇몸·치간 유두 등 비치아 제거
    L->>A: 2라운드: 중절치 식별
    L->>A: 3라운드: 전체 FDI 번호
    A->>L: 대칭·순서·부피 위반 알림
    L->>A: 4라운드: 오류 수정
```

### 3.5 zero-shot과 fine-tune, 그리고 라이선스와 외부 의존

- **왜 필요한가**: 연구 점수만 보면 고르기 쉽지만, 제품에는 라벨 비용, 도메인 이동, 데이터 반출, 라이선스가 함께 걸립니다.
- **무엇인가**: 아래 표는 이 장의 방법을 정리한 것입니다.

| 방법 | 치과 라벨 학습 | 주요 의존성과 라이선스 | 강점 | 약점 |
| --- | --- | --- | --- | --- |
| 3DTeethSAM | adapter 지도학습 (Teeth3DS 1,200건) | SAM2 Apache-2.0, 3DTeethSAM 코드는 LICENSE 없음, 데이터 CC BY-NC-ND | Teeth3DS T-mIoU 91.90, 사랑니 강함 | 자체 데이터 재평가 TLA 70.98, 경계 B-IoU 70.05 |
| TSegAgent | 없음 (zero-shot) | 코드 Apache-2.0, SAM3는 SAM License, VLM은 상용 API | 도메인 이동에 견고, 라벨 0건 | TIR₌₁ 51.96%, 환자 데이터 외부 전송, 비용·시간 미보고 |
| SegDINO3D식 융합 | 3D 네트워크 지도학습 | 코드 Apache-2.0, 최고 성능판은 DINO-X API | 롱테일 클래스 개선(실내 장면) | IOS 실험 없음, 렌더링 파이프라인 필요 |

- **어떻게 하나**: 자체 데이터에서 지도학습 방법들은 크게 무너졌습니다(아래 그림). 반대로 SAM 기반 두 방법은 80%대를 지켰습니다. 그래서 현실적인 출발점은 (1) zero-shot으로 **사전 라벨**을 만들고 사람이 고치거나, (2) Apache 계열(SAM2) 위에 우리 데이터로 adapter를 학습하는 것입니다. 어느 쪽이든 **평가용 라벨은 우리 데이터로 반드시 만들어야** 합니다.

```mermaid
xychart-beta
    title "TSegAgent Table 1: 자체 데이터 340건 mIoU (%)"
    x-axis ["TSGCNet", "CrossTooth", "PTv3", "MeshSegNet", "DBGANet", "3DTeethSAM", "TSegAgent"]
    y-axis "mIoU (%)" 0 --> 100
    bar [28.75, 35.17, 36.42, 38.69, 41.59, 81.42, 82.10]
```

이 비교값은 TSegAgent 저자가 다시 학습한 결과입니다. CrossTooth는 Teeth3DS에서도 47.51로 원 논문(95.86, 다른 split)과 크게 달라 재학습 과정의 문제 가능성이 있습니다.

## 4. 수식

**식 1. vertex를 시점 v의 픽셀로 투영 (핀홀, OpenCV 관례)**

$$
\mathbf{x}_c = R_v \mathbf{X} + \mathbf{t}_v, \qquad
\begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \frac{1}{z_c} K \mathbf{x}_c
$$

**식 2. z-buffer 가시성 검사**

$$
\mathrm{vis}_v(\mathbf{X}) = \mathbb{1}\big[\, |z_c - Z_v(u, v)| < \epsilon \,\big]
$$

**식 3. 시점 간 가중 투표**

$$
\hat{y}(\mathbf{X}) = \arg\max_{c} \sum_{v=1}^{N_v} w_v \, \mathrm{vis}_v(\mathbf{X}) \, \mathbb{1}\big[M_v(u, v) = c\big]
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `X` | 투영할 vertex의 world 좌표 | mm |
| `R_v, t_v` | 시점 v 카메라의 외부 파라미터 (world → camera) | 회전 행렬, mm |
| `x_c = (x_c, y_c, z_c)` | 카메라 좌표 | mm |
| `K` | 카메라 내부 행렬 (`f_x, f_y, c_x, c_y`) | 픽셀 |
| `(u, v)` | 픽셀 좌표 (u는 오른쪽, v는 아래). 시점 번호 v와 구분 | 픽셀 |
| `W, H` | 렌더링 이미지 너비·높이 (3DTeethSAM은 512) | 픽셀 |
| `Z_v(u, v)` | 시점 v의 z-buffer 깊이 (그 픽셀에서 가장 가까운 표면) | mm |
| `epsilon` | 깊이 비교 허용 오차 | mm |
| `M_v(u, v)` | 시점 v의 2D 모델이 그 픽셀에 준 라벨 | 정수 (0 = 잇몸) |
| `w_v` | 시점 가중치 (예: 1, 또는 법선과 시선의 코사인) | 0 이상 |
| `N_v` | 렌더링 시점 수 | 정수 |
| `C` | 클래스 개수 (잇몸 포함 여부를 밝힐 것) | 정수 |

**말로 풀면**:

- 식 1: vertex를 카메라 좌표로 옮긴 뒤 깊이 `z_c`로 나눠 화면에 찍습니다. [NVS 1장](../../nvs/study/01_Camera.md)의 투영과 같은 식입니다.
- 식 2: 그 픽셀에 렌더러가 기록한 "가장 가까운 표면 깊이"가 vertex 깊이와 같으면 vertex가 보이는 것이고, 더 가까우면 다른 표면(이웃 치아, 잇몸)이 앞을 가린 것입니다.
- 식 3: 보이는 시점의 표만, 필요하면 가중치를 곱해 셉니다. 어느 시점에서도 보이지 않으면 표가 0이므로 graph cut이나 이웃 보간으로 채웁니다.

## 5. 손으로 풀어 보는 예제

공통 설정: 512×512 렌더링, `f_x = f_y = 500`, `c_x = c_y = 256`, vertex `X = (2, −1, 0)` mm, 모든 카메라의 `t = (0, 0, 50)` mm, 깊이 허용 오차 `epsilon = 0.5 mm`.

**예제 5-1. 세 시점으로 vertex 투영하기**

| 시점 | `R_v` | 설명 |
| --- | --- | --- |
| A | 단위 행렬 | 교합면 위에서 내려다봄 |
| B | [[0, 0, −1], [0, 1, 0], [1, 0, 0]] | 한쪽 옆에서 봄 |
| C | [[0, 0, 1], [0, 1, 0], [−1, 0, 0]] | 반대쪽 옆에서 봄 |

1. A: `x_c = (2, −1, 0) + (0, 0, 50) = (2, −1, 50)`. u = 500 × 2/50 + 256 = **276**, v = 500 × (−1)/50 + 256 = **246**.
2. B: `R_B X = (0·2 + 0·(−1) + (−1)·0, −1, 1·2 + 0) = (0, −1, 2)`. `x_c = (0, −1, 52)`. u = **256**, v = −500/52 + 256 = **246.38**.
3. C: `R_C X = (0, −1, −2)`. `x_c = (0, −1, 48)`. u = **256**, v = −500/48 + 256 = **245.58**.

**예제 5-2. 가시성을 확인하고 투표하기**

각 시점에서 투영된 픽셀의 z-buffer 값과 2D 라벨이 다음과 같습니다.

| 시점 | vertex 깊이 `z_c` | z-buffer `Z_v` | 보이는가 | 2D 라벨 |
| --- | --- | --- | --- | --- |
| A | 50 | 50.0 | 예 (차이 0) | 11 |
| B | 52 | 47.0 | 아니오 (5 mm 앞에 다른 표면) | 12 |
| C | 48 | 44.5 | 아니오 (3.5 mm 앞에 다른 표면) | 12 |

1. 가시성 무시: 11이 1표, 12가 2표 → **12**. B와 C에서는 이웃 치아 12가 이 vertex를 가려 그 픽셀에 12의 라벨이 찍혔습니다.
2. 가시성 반영: A만 유효 → 11이 1표 → **11**.
3. 해석: 치간부 vertex는 옆 시점에서 이웃 치아에 가려지기 쉽습니다. 가시성 검사를 빼면 라벨이 이웃 치아로 "번져" 접촉면 경계가 밀립니다.

## 6. 코드로 확인

```python
import numpy as np

K = np.array([[500, 0, 256], [0, 500, 256], [0, 0, 1]], float)  # 512x512 렌더링
X = np.array([2.0, -1.0, 0.0])                                    # vertex (mm, world)
t = np.array([0, 0, 50.0])
R = {"A": np.eye(3),                                              # 교합면 위에서
     "B": np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], float),    # 한쪽 옆에서
     "C": np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)}    # 반대쪽 옆에서
zbuf = {"A": 50.0, "B": 47.0, "C": 44.5}   # 렌더러가 그 픽셀에 기록한 가장 가까운 깊이
mask = {"A": 11, "B": 12, "C": 12}          # 2D 모델이 그 픽셀에 준 라벨
tol = 0.5                                   # 깊이 비교 허용 오차 (mm)

votes_all, votes_vis = {}, {}
for v in "ABC":
    Xc = R[v] @ X + t                       # world -> camera
    u, vv, _ = K @ Xc / Xc[2]               # 핀홀 투영
    visible = abs(Xc[2] - zbuf[v]) < tol    # z-buffer와 같으면 보이는 점
    print(v, np.round(Xc, 2), round(u, 2), round(vv, 2), visible, mask[v])
    votes_all[mask[v]] = votes_all.get(mask[v], 0) + 1
    if visible:
        votes_vis[mask[v]] = votes_vis.get(mask[v], 0) + 1
# A [ 2. -1. 50.] 276.0 246.0 True 11
# B [ 0. -1. 52.] 256.0 246.38 False 12
# C [ 0. -1. 48.] 256.0 245.58 False 12
print(votes_all, max(votes_all, key=votes_all.get))   # {11: 1, 12: 2} 12  (틀림)
print(votes_vis, max(votes_vis, key=votes_vis.get))   # {11: 1} 11  (맞음)
```

**실제로는 이렇게**: 렌더링과 z-buffer는 PyTorch3D(3DTeethSeg'22의 FiboSeg가 사용)나 Pyrender(CrossTooth가 사용)로 만들고, 렌더러가 픽셀마다 "어느 face가 보였는가"(face index buffer)를 함께 주므로 깊이 비교 대신 그 버퍼로 가시성을 판정하는 경우가 많습니다. SAM2는 Meta의 sam2 저장소, SAM3는 접근 승인 뒤 sam3 저장소의 추론 코드로 시점별 mask를 얻습니다.

## 7. 자주 하는 오해

- ❌ **오해**: SAM에 치아마다 점 하나만 찍어 주면 3D 치아 분할이 zero-shot으로 된다.
  ✅ **실제**: 3DTeethSAM 실험에서 정답 mask의 중심점을 prompt로 줘도 T-mIoU가 52.46%였습니다. 점 prompt는 모호하고 번호 정보가 없습니다. 학습한 prompt 생성기(91.90%)나 SAM3의 text prompt가 필요합니다.
- ❌ **오해**: SegDINO3D의 "DINO"는 DINOv2 특징을 말한다.
  ✅ **실제**: SegDINO3D는 DINO-X 또는 Grounding DINO라는 **DETR 계열 검출기**의 특징과 object query를 씁니다. DINOv2·DINOv3는 이름만 비슷한 별개의 자기지도 특징 추출기이고 라이선스도 다릅니다.
- ❌ **오해**: zero-shot 방법이면 치과 라벨 데이터가 전혀 필요 없다.
  ✅ **실제**: 학습용 라벨은 필요 없지만, 우리 스캐너·환자군에서 얼마나 틀리는지 재려면 평가용 라벨이 필요합니다. TSegAgent도 자체 데이터에서 스캔 절반가량이 어딘가 번호가 틀렸습니다(TIR₌₁ 51.96%).
- ❌ **오해**: 공개된 foundation model은 모두 상업적으로 자유롭게 쓸 수 있다.
  ✅ **실제**: SAM2와 DINOv2는 Apache-2.0이지만, SAM3는 SAM License(접근 승인, 군사·ITAR 용도 금지 등), DINOv3는 DINOv3 License(재배포 시 약관 동봉, 군사 용도 금지 등)입니다. DINO-X나 상용 VLM은 API 약관을 따르고 환자 데이터가 외부로 나갑니다. 제품에는 법무 검토가 필요합니다.
- ❌ **오해**: 시점을 많이 렌더링하면 모든 vertex가 보인다.
  ✅ **실제**: 치간부 깊은 곳과 언더컷은 바깥 어느 시점에서도 가려질 수 있습니다. 이런 vertex는 표를 받지 못해 graph cut 보간에 의존하고, 로봇이 쓰는 접촉면 경계가 바로 이 영역입니다.

## 8. 연습문제

**문제 8-1 (★).** SAM 계열 모델이 "치아 윤곽"은 잘 따도 "FDI 번호"를 직접 내지 못하는 이유를 한두 문장으로 쓰고, 3DTeethSAM과 TSegAgent가 각각 번호를 어떻게 붙이는지 쓰세요.

<details><summary>정답과 풀이</summary>

SAM 계열은 클래스 없는(class-agnostic) 분할 모델이라 "어떤 물체인가"를 출력하지 않고, SAM3의 text 개념도 "tooth" 수준이지 FDI 번호 같은 세부 체계를 모릅니다. 3DTeethSAM은 query마다 17-class(치아 16 + 배경)를 예측하는 Mask Classifier를 지도학습하고, TSegAgent는 치열궁 순서·OBB 크기를 VLM에 주고 단계별 대화로 번호를 정합니다.

</details>

**문제 8-2 (★).** 동료가 "SegDINO3D처럼 DINOv2 특징을 IOS에 붙이자"고 제안했습니다. 이 문장에서 사실과 다른 점과, 그래도 아이디어로 살릴 수 있는 부분을 쓰세요.

<details><summary>정답과 풀이</summary>

SegDINO3D는 DINOv2가 아니라 DINO-X / Grounding DINO 검출기의 특징과 object query를 씁니다. 다만 "렌더링 시점에서 2D 특징을 뽑아 vertex에 붙이고 3D 네트워크로 문맥을 합친다"는 구조(Nearest View Sampling)는 어떤 2D 특징 추출기에도 적용할 수 있으므로, DINOv2(Apache-2.0)로 바꿔 실험하는 것은 타당한 가설입니다. 효과는 IOS에서 검증된 적이 없으므로 직접 재야 합니다.

</details>

**문제 8-3 (★★).** 5절 시점 A(`R = I`, `t = (0, 0, 50)`)에서 vertex `(−3, 2, 1)` mm는 어느 픽셀에 찍히나요? 소수 둘째 자리까지 구하세요.

<details><summary>정답과 풀이</summary>

`x_c = (−3, 2, 51)`. u = 500 × (−3)/51 + 256 = −29.41 + 256 = **226.59**, v = 500 × 2/51 + 256 = 19.61 + 256 = **275.61**. 검산: `print(500*-3/51+256, 500*2/51+256)` → `226.588... 275.607...`

</details>

**문제 8-4 (★★).** 어떤 vertex가 세 시점에서 모두 보이고, 시점 가중치를 "vertex 법선과 시선 방향의 코사인"으로 줍니다. 시점 A는 가중치 0.9로 라벨 11, 시점 D는 0.4로 12, 시점 E는 0.6으로 12입니다. (가) 가중 투표 결과는? (나) "가중치 0.5 미만 시점은 버린다"는 규칙을 더하면?

<details><summary>정답과 풀이</summary>

- (가) 11 → 0.9, 12 → 0.4 + 0.6 = 1.0. **12**입니다.
- (나) D가 빠지면 11 → 0.9, 12 → 0.6. **11**입니다.
- 비스듬히 본 시점(코사인이 작음)은 경계가 화면에서 압축돼 라벨이 번지기 쉬우므로 가중치를 낮추거나 버리는 규칙이 결과를 바꿉니다. 어떤 규칙이 맞는지는 우리 데이터의 정답과 비교해 정해야 합니다.

</details>

**문제 8-5 (★★).** TSegAgent의 자체 데이터 340건에서 TIR₌₁은 51.96%입니다. (가) 모든 번호가 맞은 스캔은 약 몇 건이고, 사람이 고쳐야 하는 스캔은 몇 건인가요? (나) 고칠 스캔 하나에 평균 3분이 든다고 가정하면 총 검수 시간은 몇 시간인가요?

<details><summary>정답과 풀이</summary>

- (가) 340 × 0.5196 = 176.66 → 약 **177건**이 완전 정답, **163건**은 적어도 한 치아를 고쳐야 합니다.
- (나) 163 × 3분 = 489분 = **8.15시간**. 3분은 가정이며 실제 시간은 도구와 오류 유형에 따라 달라집니다. 완전 수작업 라벨링보다 얼마나 줄어드는지는 우리 데이터에서 시간을 재 봐야 합니다.

</details>

**문제 8-6 (★★).** 2D 모델 추론 횟수를 비교합니다. (가) 3DTeethSAM 공개 코드 기본값(7 views)으로 Teeth3DS 테스트 600건을 처리하면 렌더링과 2D 추론은 몇 번인가요? (나) CrossTooth처럼 스캔당 96장을 1,800건 전체에 만들면 몇 장인가요?

<details><summary>정답과 풀이</summary>

- (가) 7 × 600 = **4,200번**
- (나) 96 × 1,800 = **172,800장**
- 시점 수는 렌더링·추론 시간에 그대로 곱해집니다. 두 논문 모두 추론 시간을 보고하지 않았으므로, 수술 중 실시간 용도라면 시점 수를 줄였을 때의 정확도 변화를 우리가 측정해야 합니다.

</details>

**문제 8-7 (★★★, 우리 프로젝트).** 우리 팀은 라벨된 자체 IOS가 30건뿐이고, 병원 규정상 환자 데이터를 외부 API로 보낼 수 없습니다. 제품에 들어갈 IOS 치아 분할을 foundation model로 시작하려 합니다. (가) 3DTeethSAM 방식과 TSegAgent 방식 중 어느 구성요소를 그대로 쓸 수 있고 어느 것을 바꿔야 하는지, (나) 라이선스 측면에서 확인할 항목 세 가지, (다) 첫 실험 설계를 쓰세요.

<details><summary>정답과 풀이</summary>

- (가) TSegAgent의 VLM 단계는 상용 API(ChatGPT 5.2)를 부르므로 그대로 쓸 수 없고, 로컬 오픈 VLM으로 바꾸거나 치열궁 곡선 + 규칙 기반 번호 부여로 대체해야 합니다(로컬 VLM 성능은 논문에 없음). SAM3 + 다시점 병합 단계는 로컬에서 돌릴 수 있고, VLM 없이도 TSA 96.45%였으므로 치아-잇몸 이진 분할에는 바로 쓸 만합니다. 3DTeethSAM 구조는 SAM2(Apache-2.0) 위에 adapter를 학습하는 것이라 로컬에서 가능하지만, 공개 코드에 LICENSE가 없어 논문을 보고 다시 구현해야 하고 공개 체크포인트는 Teeth3DS(CC BY-NC-ND)로 학습돼 제품에 쓸 수 없습니다.
- (나) ① SAM3의 SAM License 조건(접근 승인, 금지 용도, 약관 변경 가능성)과 의료기기 제품 탑재 가능 여부, ② 학습에 쓰는 데이터 라이선스(Teeth3DS는 상업 이용 시 Udini와 별도 계약), ③ 코드 저장소 LICENSE 유무(3DTeethSAM, ToothGroupNetwork는 없음).
- (다) 자체 30건을 평가 전용으로 고정하고, (1) SAM3 zero-shot + 다시점 병합 + 치열궁 규칙 번호, (2) SAM2 + adapter를 Teeth3DS 상업 라이선스 확보 전까지는 내부 연구로만 학습한 모델 두 가지를 같은 지표(TSA, TIR, 치은연 경계 거리 mm)로 비교합니다. 가시성 검사 유무와 시점 수(예: 7, 14)도 함께 바꿔 봅니다. 이 설계는 논문에 없는 우리 쪽 제안입니다.

</details>

## 9. 정리

- ☐ foundation model, zero-shot, adapter 학습, fine-tune의 차이와 IOS에서 2D 사전학습이 필요한 이유를 설명할 수 있다
- ☐ vertex를 렌더링 시점에 핀홀로 투영하고 z-buffer로 가시성을 판정한 뒤 시점 간 투표로 라벨을 정할 수 있다
- ☐ SAM(점·박스·mask), SAM2(동영상, Apache-2.0), SAM3(명사구 text와 이미지 예시, SAM License)의 prompt 차이와 3DTeethSAM의 "점 prompt 52%" 결과를 설명할 수 있다
- ☐ DINOv2·DINOv3와 DINO-X·Grounding DINO를 구분하고, SegDINO3D식 2D 특징 융합과 TSegAgent식 VLM 번호 부여를 설명할 수 있다
- ☐ zero-shot과 지도학습 방법의 도메인 이동 결과, TIR₌₁ 51.96%의 의미, 라이선스와 외부 API 의존의 위험을 근거로 방법을 고를 수 있다

## 10. 더 알아보기

- 논문 리뷰: [3DTeethSAM](../2026/2026_Lu_3DTeethSAM.md) (SAM2 + adapter, 다시점 투표) · [TSegAgent](../2026/2026_TSegAgent.md) (SAM3 zero-shot + VLM) · [SegDINO3D](../2026/2026_SegDINO3D.md) (2D 검출 특징 융합) · [CrossTooth](../2025/2025_CrossTooth.md) (96장 렌더링 특징 late fusion)
- CBCT 쪽 SAM 적용: [3D-U-SAM](../../cbct/2023/2023_Zhang_3D-U-SAM.md)
- 원 논문과 코드: [SAM (ICCV 2023)](https://arxiv.org/abs/2304.02643) · [SAM 2](https://arxiv.org/abs/2408.00714) · [SAM 3 (arXiv 2511.16719, ICLR 2026)](https://arxiv.org/abs/2511.16719), [코드](https://github.com/facebookresearch/sam3) · [DINOv2 (Apache-2.0)](https://github.com/facebookresearch/dinov2) · [DINOv3 (DINOv3 License)](https://github.com/facebookresearch/dinov3)
- 카메라 투영 복습: [NVS 1장 카메라 모델](../../nvs/study/01_Camera.md)
- 이전 장: [9장 Transformer와 sparse conv](09_TransformersSparseConv.md) · 다음 장: [11장 벤치마크와 데이터](11_BenchmarksData.md) · 최신 흐름: [13장 2026 최신 동향](13_Trends2026.md)
