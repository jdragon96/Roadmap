# 10장. Transformer와 foundation model

> **이 장의 목표**: 이 장을 다 읽으면 attention 식 `softmax(QK^T/√d)V`를 토큰 세 개로 손계산하고, 3D 볼륨을 patch 토큰으로 바꿀 때 토큰 수와 메모리가 어떻게 커지는지 계산하며, UNETR·Swin UNETR·SAM 계열·CT foundation model이 CBCT 치과 분할에서 어디에 쓸모 있고 어디서 nnU-Net에 지는지 설명할 수 있습니다.
>
> **선수 장**: [4장 CNN과 U-Net](04_CNN_UNet.md), [6장 nnU-Net](06_nnUNet.md), [7장 패치 학습과 추론](07_PatchInference.md) · **소요 시간**: 약 50분 · **난이도**: ★★★

## 0. 먼저 풀어 보기

**문제 0-1.** "왼쪽 아래 첫 번째 큰어금니"가 몇 번 치아인지 판단하려면, 그 치아 하나만 확대해서 보는 것과 치열 전체를 보는 것 중 어느 쪽이 쉬울까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

치열 전체를 보는 쪽입니다. 큰어금니 모양은 좌우가 거의 같아서, "정중선의 어느 쪽인가", "앞에 치아가 몇 개 있는가" 같은 멀리 떨어진 정보가 필요합니다. 멀리 있는 위치끼리 직접 정보를 주고받게 하는 장치가 attention입니다([8장](08_ToothInstanceFDI.md)의 번호 문제와 같은 이야기).

</details>

**문제 0-2.** 한 변 400 voxel인 정육면체 볼륨을 한 변 16 voxel 작은 정육면체로 자르면 몇 조각이 나올까요? 조각끼리 모든 짝을 비교하면 짝은 대략 몇 개일까요?

<details><summary>정답</summary>

400 / 16 = 25이므로 25³ = **15,625조각**입니다. 모든 짝(자기 자신 포함)은 15,625² ≈ **2.4억 개**입니다. 조각 수가 늘면 비교 수는 제곱으로 늘어나, 3D에서 attention이 비싼 이유가 됩니다(예제 5-2).

</details>

## 1. 한 장으로 보기

```mermaid
flowchart LR
    V["CBCT 볼륨"] --> P["3D patch로 자르기<br/>토큰 N개"]
    P --> A["self-attention<br/>softmax of QK^T over sqrt d, times V"]
    A --> U1["UNETR<br/>ViT encoder + CNN decoder"]
    A --> U2["Swin UNETR<br/>창 안에서만 attention"]
    U1 --> S["분할 마스크"]
    U2 --> S
    V --> F["foundation model"]
    F --> F1["SAM 계열<br/>점, 박스 prompt로 분할"]
    F --> F2["CT 범용 모델<br/>TotalSegmentator, VISTA3D"]
    F --> F3["3D 상호작용<br/>nnInteractive"]
    F1 --> H["라벨러가 고치는<br/>human-in-the-loop"]
    F3 --> H
    H --> S
    N["nnU-Net CNN<br/>여전히 강한 기준선"] --> S
```

Transformer는 **멀리 떨어진 위치를 한 번에 연결**하는 도구이고, foundation model은 **많은 데이터로 미리 학습해 새 문제에 빨리 적응**하는 도구입니다. 치과 CBCT에서는 둘 다 "nnU-Net보다 나은가"를 같은 데이터로 확인한 뒤에 씁니다.

## 2. 직관

**비유: 회의에서 누구 말을 들을지 정하기.** 회의 참석자(토큰)마다 "내가 궁금한 것"(query), "내가 답할 수 있는 주제"(key), "실제로 해 줄 말"(value)이 있다고 해 봅시다. 내 궁금증과 주제가 잘 맞는 사람의 말에 귀를 더 기울이고(가중치), 모두의 말을 그 비율로 섞어 내 생각을 고칩니다. 참석자가 많을수록 "누가 누구 말을 들을지" 짝이 제곱으로 늘어납니다.

- **맞는 부분**: 가중치가 질문과 주제의 일치도(내적)로 정해지고, 가중치 합이 1이며(softmax), 결과가 말들의 가중 평균이라는 점이 정확합니다. 참석자 수의 제곱으로 비용이 커지는 것도 같습니다.
- **틀리는 부분**: 회의에서는 한 번에 한 사람 말만 듣지만, attention은 모든 사람 말을 동시에 섞습니다. 또 query, key, value는 사람이 정하는 것이 아니라 같은 토큰에 서로 다른 학습 행렬을 곱해 만든 벡터입니다. 여러 "회의"를 병렬로 여는 multi-head도 비유에 없습니다.

**정확한 정의로 돌아오면**: self-attention은 토큰마다 query·key·value 벡터를 만들고, query와 모든 key의 내적을 `√d`로 나눠 softmax한 가중치로 value를 평균해 새 토큰 벡터를 만드는 연산입니다([Vaswani et al., 2017](https://arxiv.org/abs/1706.03762)).

## 3. 개념 설명

### 3.1 attention: query, key, value

- **왜 필요한가**: 3×3×3 합성곱은 이웃 voxel만 봅니다. 층을 쌓아야 멀리 있는 정보가 섞이고([4장](04_CNN_UNet.md)), 그래도 반대편 치열까지 닿기 어렵습니다. 좌우 구분이나 치아 순서처럼 **멀리 떨어진 관계**가 중요한 문제에는 한 층에서 모든 위치를 연결하는 장치가 유용합니다.
- **무엇인가**: 토큰 N개를 행으로 쌓은 행렬 `X`(N × D)에 학습 행렬을 곱해 `Q = X W_Q`, `K = X W_K`, `V = X W_V`를 만듭니다. 점수 `Q K^T`의 i행 j열은 "토큰 i가 토큰 j에 얼마나 관심 있는가"이고, 이를 `√d`로 나눈 뒤 행마다 softmax하면 합이 1인 가중치 행렬 `A`(N × N)가 됩니다. 출력은 `A V`입니다.
- **어떻게 하나**: `√d`로 나누는 이유는 차원 d가 크면 내적 값이 커져 softmax가 한 토큰에 거의 1을 몰아 주고 gradient가 사라지기 때문입니다(연습문제 8-4). 실제로는 이런 연산을 여러 개(multi-head) 병렬로 하고, 결과를 이어 붙인 뒤 MLP를 통과시키는 블록을 여러 층 쌓습니다.

### 3.2 3D patch 토큰과 제곱 비용

- **왜 필요한가**: voxel 하나하나를 토큰으로 쓰면 400³ = 6,400만 토큰이라 attention 행렬을 만들 수 없습니다. 볼륨을 작은 정육면체(patch)로 묶어 토큰 수를 줄입니다.
- **무엇인가**: 한 변 p인 patch 하나의 voxel `p³`개를 한 줄로 펴서 선형 변환으로 `d_model`차원 벡터(토큰)로 만듭니다(patch embedding). 각 토큰에 위치 정보(position embedding)를 더해 "어디서 온 조각인지"를 알려 줍니다. 토큰 수는 `N = (D/p)(H/p)(W/p)`이고, 여기서 `D, H, W`는 볼륨 크기(slice 수, 높이, 너비)입니다.
- **어떻게 하나**: attention 행렬은 `N × N`이므로 메모리와 계산이 **N의 제곱**으로 늘어납니다. patch를 크게 하면 N은 줄지만 한 토큰이 담는 영역이 커져 가는 구조(하치조관, 치근단)가 뭉개집니다. 이 trade-off가 3D Transformer 설계의 핵심입니다.

### 3.3 UNETR와 Swin UNETR

- **왜 필요한가**: Transformer만으로는 voxel 단위 마스크를 만들기 어렵습니다. U-Net의 decoder와 skip 연결을 빌려 옵니다.
- **무엇인가**:

| 모델 | encoder | 토큰 만들기 | attention 범위 | decoder |
| --- | --- | --- | --- | --- |
| UNETR (WACV 2022) | ViT-B16: 12층, 토큰 차원 768 | patch 16×16×16, 입력 96³ → 216 토큰 | 모든 토큰 쌍 (전역) | 여러 층의 토큰을 3D로 되돌려 CNN decoder에 skip |
| Swin UNETR (2022, BrainLes) | Swin Transformer, 4단계 해상도 | patch 2×2×2, 입력 128³ → 64³ 토큰, 임베딩 48 | 7×7×7 창 안에서만, 다음 층은 창을 반 칸 밀어(shifted window) 창끼리 정보 교환 | CNN decoder에 단계별 skip |

- **어떻게 하나**: UNETR는 patch를 크게(16) 잡아 토큰을 216개로 줄였고, Swin UNETR는 patch를 작게(2) 잡는 대신 창 안에서만 attention해 비용을 "토큰 수 × 창 크기"로 낮췄습니다(예제 5-2). 출처: [UNETR](https://arxiv.org/abs/2103.10504), [Swin UNETR](https://arxiv.org/abs/2201.01266). 두 모델 모두 [MONAI](https://monai.io/)에 구현이 있습니다.

### 3.4 그런데 왜 nnU-Net(CNN)이 여전히 많이 이기나

- **왜 필요한가**: "최신 구조 = 더 좋은 결과"라고 기대하기 쉽습니다. CBCT 치과 벤치마크의 결과는 그렇지 않습니다.
- **무엇인가 (증거)**:
  - ToothFairy2 Challenge 상위 3팀은 모두 nnU-Net 계열이었고, 하위권에 RGB 비디오 foundation model과 언어 결합 Transformer 시도가 있었습니다([ToothFairy2 Challenge 리뷰](../2026/2026_Bolelli_ToothFairy2Challenge.md), (2026, MedIA)).
  - ToothFairy2 벤치마크의 기본 설정에서는 3D Mamba(UMamba)가 평균 DSC 85.05%로 가장 높았고, Transformer 계열(nnFormer 76.79, UNETR++ 71.43, TransU-Net 70.32)은 nnU-Net ResEnc(74.16)와 비슷하거나 낮았습니다. 그림에서 Transformer 계열은 노이즈가 많았습니다([ToothFairy2 리뷰](../2025/2025_Bolelli_ToothFairy2.md), (2025, CVPR)).
  - AACNet의 비교(내부 25 스캔)에서 UNETR 85.55%, Swin UNETR 87.76%, nnU-Net 88.44%였고, 외부 데이터 HD95는 Swin UNETR 45.91 mm, nnU-Net 3.22 mm로 차이가 컸습니다(아래 그래프, [AACNet 리뷰](../2026/2026_AACN_ToothSeg.md), (2026, 프리프린트)).
  - 의료 3D 분할 전반에서도 "제대로 튜닝한 CNN U-Net(nnU-Net ResEnc)이 새 구조보다 낫다"는 재검증 결과가 있습니다([nnU-Net Revisited, MICCAI 2024](https://arxiv.org/abs/2404.09556)).
- **어떻게 하나 (이유 해석)**: (1) 치과 CBCT 데이터는 수백 스캔 규모라, 지역성(locality) 가정이 내장된 합성곱이 적은 데이터에서 유리합니다. (2) 성능 차이의 상당 부분이 구조가 아니라 **설정**(patch 크기, mirroring, 후처리)에서 나옵니다([6장](06_nnUNet.md)). (3) 큰 patch의 CNN도 이미 넓은 문맥을 봅니다. ToothFairy2 Challenge 1위는 160×320×320 patch로 거의 전체 볼륨을 한 번에 봤습니다. 그래서 새 구조를 시험할 때는 **같은 데이터, 같은 전처리, 튜닝한 nnU-Net**을 반드시 기준선으로 둡니다.

```mermaid
xychart-beta
    title "AACNet 비교: 외부 20 케이스 HD95 (mm, 낮을수록 좋음)"
    x-axis ["UNETR", "SwinUNETR", "nnU-Net", "AACNet"]
    y-axis "HD95 (mm)" 0 --> 130
    bar [122.89, 45.91, 3.22, 2.19]
```

### 3.5 SAM과 promptable 분할, 의료용 변형

- **왜 필요한가**: 새 구조물(예: 이공, 상악동 막)마다 라벨을 수백 개 만들기 어렵습니다. "여기를 분할해 줘"라고 점이나 박스로 알려 주면 바로 마스크를 주는 모델이 있으면 라벨 비용이 줄어듭니다.
- **무엇인가**: **SAM(Segment Anything Model)** 은 ViT image encoder, 점·박스·마스크를 받는 prompt encoder, 가벼운 mask decoder로 이루어진 **promptable** 분할 모델입니다. 자연 영상 약 1,100만 장과 마스크 11억 개(SA-1B)로 학습했습니다([Kirillov et al., ICCV 2023](https://arxiv.org/abs/2304.02643)). 이미지를 한 번 인코딩해 두면 prompt가 바뀔 때마다 decoder만 다시 돌려 빠르게 응답합니다. 의료용 변형은 다음과 같습니다.

| 모델 | 차원 | 학습 데이터 | 상태 |
| --- | --- | --- | --- |
| MedSAM | 2D, 박스 prompt | 의료 영상-마스크 1,570,263쌍, 10개 modality | (2024, Nature Communications) |
| SAM-Med3D | 3D, 점 prompt | v3 기준 약 2.2만 볼륨, 마스크 약 14.3만, 245 범주 | (2023, 프리프린트, 개정판 v3. 저널 게재 여부 확인 필요) |
| 3D-U-SAM | SAM 2D 가중치를 3D conv로 근사 | CBCT 치아 binary, 라벨 10개 | (2023, 프리프린트, v2·v3 철회) |

- **어떻게 하나 (CBCT에서의 주의)**: SAM 원본은 2D 자연 영상용이라 CBCT를 slice마다 처리하면 slice 사이 일관성이 깨지고, 낮은 대비와 금속 아티팩트에 약합니다. 3D-U-SAM은 라벨 10개로 치아 Dice 91.04%를 보고했지만 5개로 줄이자 79.99%로 급락했고, nnU-Net 기준선 비교가 없으며 v2·v3가 철회되어 근거로 쓰기 어렵습니다([3D-U-SAM 리뷰](../2023/2023_Zhang_3D-U-SAM.md)). 정리하면, SAM 계열은 **완성된 자동 분할기**보다 **라벨러를 돕는 도구**로 먼저 검토합니다.

### 3.6 CT foundation model과 상호작용 수정 워크플로

- **왜 필요한가**: 라벨러가 CBCT 한 건을 처음부터 그리면 수 시간이 걸립니다(Cui 2022: 전문가 147~160분). 미리 학습된 모델이 초안을 주고 사람은 고치기만 하면 시간이 크게 줍니다.
- **무엇인가**:
  - **TotalSegmentator**: nnU-Net으로 CT의 104개 구조를 분할하는 공개 모델입니다([Radiology: AI 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10546353/)). v2는 117개 클래스로 늘었습니다([GitHub](https://github.com/wasserth/TotalSegmentator)). 전신 CT용이라 치아·하치조관 같은 치과 세부 구조의 정밀도는 우리 데이터로 확인해야 합니다(확인 필요).
  - **VISTA3D**: 127개 클래스 자동 분할 branch와 처음 보는 구조를 클릭으로 분할하는 interactive branch를 함께 가진 3D 모델입니다. 11,454개 볼륨으로 학습했습니다([He et al., (2025, CVPR)](https://arxiv.org/abs/2406.05285), [코드](https://github.com/Project-MONAI/VISTA)).
  - **nnInteractive**: 120개 이상의 3D 데이터셋(CT, MRI, PET 등)으로 학습한 3D promptable 모델로, 점·scribble·박스·lasso를 받습니다. Napari, MITK에 통합되어 있고 3D Slicer 확장도 있습니다([Isensee et al., (2025, 프리프린트)](https://arxiv.org/abs/2503.08373), [코드](https://github.com/MIC-DKFZ/nnInteractive)). PyPI 설명에 따르면 CVPR 2025 Interactive 3D Segmentation 챌린지 1위입니다.
  - **치과 전용**: [DentalSegmentator](../2024/2024_Dot_DentalSegmentator.md)(nnU-Net, 상·하악, 상·하 치아, 하악관 5구조, 가중치 CC BY 4.0, 3D Slicer 확장)가 사실상 치과 CBCT의 "작은 foundation model" 역할을 합니다.
- **어떻게 하나 (라벨러 워크플로)**: 아래 순서처럼 자동 초안 → 상호작용 수정 → 검수 → 재학습을 반복합니다. ToothFairy2 데이터도 nnU-Net 초안을 전문의가 고치고, 볼륨이 20개 늘 때마다 모델을 다시 학습하는 방식으로 만들었습니다. 이 루프를 라벨 효율 관점에서 [11장](11_LabelEfficient.md)에서 더 다룹니다.

```mermaid
sequenceDiagram
    participant R as 라벨러
    participant S as 3D Slicer
    participant M as 자동 모델 (DentalSegmentator)
    participant I as 상호작용 모델 (nnInteractive)
    participant T as 학습 서버
    R->>S: CBCT 열기
    S->>M: 자동 분할 요청
    M-->>S: 초안 마스크 (치아, 악골, 하악관)
    R->>I: 틀린 곳에 점, scribble 추가
    I-->>S: 수정된 3D 마스크
    R->>S: 검수 후 저장
    S->>T: 수정 라벨 누적
    T-->>M: N건마다 재학습한 모델 배포
```

## 4. 수식

**식 1. scaled dot-product attention**

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) V
$$

**식 2. 3D 토큰 수와 attention 행렬 메모리**

$$
N = \frac{D}{p}\cdot\frac{H}{p}\cdot\frac{W}{p}, \qquad \text{memory} \approx N^2 \times 4\ \text{bytes (float32, head 1개, 층 1개)}
$$

**식 3. 창(window) attention 비용**

$$
\text{cost}_{global} \propto N^2, \qquad \text{cost}_{window} \propto N \cdot M^3, \qquad \frac{\text{cost}_{global}}{\text{cost}_{window}} = \frac{N}{M^3}
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `X` | 입력 토큰 행렬 (N × d_model) | 실수 |
| `Q, K, V` | query, key, value 행렬 (N × d). `X`에 학습 행렬 `W_Q, W_K, W_V`를 곱해 만듦 | 실수 |
| `d` | query·key 벡터 차원 | 정수 |
| `d_model` | 토큰 벡터 차원 (UNETR 768, Swin UNETR 48) | 정수 |
| `A` | attention 가중치 행렬 (N × N), 행 합 1 | 0~1 |
| `N` | 토큰 수 | 개수 |
| `D, H, W` | 볼륨 크기 (slice 수, 높이, 너비). 토큰 차원과 다름 | voxel |
| `p` | patch 한 변 길이 | voxel |
| `M` | Swin 창 한 변 길이 (토큰 단위, Swin UNETR는 7) | 토큰 |
| `C` | 분할 클래스 수 (배경 포함 여부를 밝힐 것) | 개수 |

**말로 풀면**:

- 식 1: query와 key가 비슷할수록(내적이 클수록) 그 토큰의 value를 많이 가져옵니다. softmax 때문에 가중치는 0~1이고 합이 1이라, 출력은 value들의 가중 평균입니다.
- 식 2: patch 한 변을 절반으로 줄이면 토큰은 8배, attention 메모리는 64배가 됩니다.
- 식 3: 창 안에서만 비교하면 각 토큰이 `M³`개하고만 비교하므로 비용이 N에 비례합니다. 대신 멀리 있는 토큰과는 여러 층을 거쳐(창을 밀어 가며) 간접적으로 연결됩니다.

## 5. 손으로 풀어 보는 예제

**예제 5-1. 토큰 세 개의 attention (d = 2)**

```text
Q = K = [[1, 0],      V = [[1, 0],
         [0, 1],           [0, 2],
         [1, 1]]           [1, 1]]
```

1. 점수 `Q K^T`: 1행 = [1·1+0·0, 1·0+0·1, 1·1+0·1] = [1, 0, 1]. 같은 방법으로 2행 [0, 1, 1], 3행 [1, 1, 2]
2. `√2 = 1.4142`로 나누기: 1행 [0.7071, 0, 0.7071], 2행 [0, 0.7071, 0.7071], 3행 [0.7071, 0.7071, 1.4142]
3. 1행 softmax: `e^0.7071 = 2.0281`, `e^0 = 1`. 합 = 2.0281 + 1 + 2.0281 = 5.0562 → 가중치 **[0.4011, 0.1978, 0.4011]**
4. 1행 출력 = 0.4011 × [1, 0] + 0.1978 × [0, 2] + 0.4011 × [1, 1] = [0.8022, 0.3956 + 0.4011] = **[0.8022, 0.7967]**
5. 3행 softmax: `e^1.4142 = 4.1133`. 합 = 2.0281 + 2.0281 + 4.1133 = 8.1695 → 가중치 **[0.2483, 0.2483, 0.5035]**
6. 3행 출력 = [0.2483 + 0.5035, 2 × 0.2483 + 0.5035] = **[0.7517, 1.0000]** (반올림 차이로 손계산은 0.7518이 나올 수 있음)

토큰 1은 자기와 방향이 같은 토큰 1, 3에 주로 귀를 기울이고, 토큰 3은 자기 자신에게 가장 큰 가중치(0.5035)를 줍니다.

**예제 5-2. 3D 볼륨의 토큰 수와 제곱 비용**

| 경우 | 볼륨 | patch | 토큰 수 N | attention 행렬 칸 수 | float32 1개 (MB) |
| --- | --- | --- | --- | --- | --- |
| UNETR 학습 crop | 96³ | 16 | 6³ = **216** | 46,656 | 0.2 |
| CBCT 전체 (0.3 mm로 120 mm) | 400³ | 16 | 25³ = **15,625** | 244,140,625 | 931.3 |
| Swin UNETR crop | 128³ | 2 | 64³ = **262,144** | 68,719,476,736 | 262,144 (= 256 GB) |

1. 400³ 볼륨, patch 16: 400/16 = 25 → N = 15,625 → N² ≈ 2.44억 칸 → × 4 B ≈ 931 MB. head 하나, 층 하나 기준이라 12 head × 12층이면 감당하기 어렵습니다.
2. Swin UNETR처럼 patch 2로 128³을 자르면 N = 262,144. 전역 attention이면 행렬 하나가 256 GB라 불가능합니다.
3. 창 7³ = 343 토큰 안에서만 비교하면 칸 수 = 262,144 × 343 = 89,915,392 → 전역 대비 **약 764배** 적습니다. (64는 7로 나눠떨어지지 않아 실제로는 padding이 들어가므로 근사값입니다.)

## 6. 코드로 확인

```python
import numpy as np

# (1) 토큰 3개, 차원 d = 2인 self-attention
Q = np.array([[1, 0], [0, 1], [1, 1]], float)
K = np.array([[1, 0], [0, 1], [1, 1]], float)
V = np.array([[1, 0], [0, 2], [1, 1]], float)
d = Q.shape[1]
S = Q @ K.T / np.sqrt(d)                       # 점수: 얼마나 비슷한가
A = np.exp(S) / np.exp(S).sum(axis=1, keepdims=True)   # 행마다 softmax
print(np.round(S, 4))      # [[0.7071 0.     0.7071]
                           #  [0.     0.7071 0.7071]
                           #  [0.7071 0.7071 1.4142]]
print(np.round(A, 4))      # [[0.4011 0.1978 0.4011]
                           #  [0.1978 0.4011 0.4011]
                           #  [0.2483 0.2483 0.5035]]
print(np.round(A @ V, 4))  # [[0.8022 0.7967]
                           #  [0.5989 1.2033]
                           #  [0.7517 1.    ]]

# (2) 3D 볼륨의 토큰 수와 attention 행렬 크기
def tokens(shape, p):
    return int(np.prod([s // p for s in shape]))
for shape, p in [((96, 96, 96), 16), ((400, 400, 400), 16), ((128, 128, 128), 2)]:
    n = tokens(shape, p)
    mb = n * n * 4 / 2**20                     # float32 attention 행렬 하나 (MB)
    print(shape, p, n, f"{n*n:,}", round(mb, 1))
# (96, 96, 96) 16 216 46,656 0.2
# (400, 400, 400) 16 15625 244,140,625 931.3
# (128, 128, 128) 2 262144 68,719,476,736 262144.0

# (3) Swin 방식: 7x7x7 창 안에서만 attention
n = tokens((128, 128, 128), 2)
win = 7 ** 3
print(n, win, f"{n*n:,}", f"{n*win:,}", round(n * n / (n * win), 1))
# 262144 343 68,719,476,736 89,915,392 764.3
```

5절의 가중치, 출력, 토큰 수, 764배 차이가 그대로 나옵니다.

**실제로는 이렇게**: PyTorch에서는 `torch.nn.functional.scaled_dot_product_attention`이 식 1을 메모리 효율적으로 계산합니다. UNETR와 Swin UNETR는 MONAI의 `monai.networks.nets.UNETR`, `SwinUNETR`로 바로 만들 수 있습니다. 다만 성능 비교는 꼭 nnU-Net 기준선과 같은 데이터 분할로 합니다.

## 7. 자주 하는 오해

- ❌ **오해**: Transformer가 CNN보다 새롭고 크니 CBCT 분할도 더 잘한다.
  ✅ **실제**: ToothFairy2 Challenge 상위 3팀과 ToothFairy 상위 4팀 중 3팀이 nnU-Net 계열이었습니다. AACNet 비교에서도 nnU-Net이 UNETR·Swin UNETR보다 Dice와 HD95가 모두 좋았습니다. 데이터가 수백 스캔이면 CNN이 유리한 경우가 많습니다.
- ❌ **오해**: Swin UNETR는 볼륨 전체를 한 번에 attention한다.
  ✅ **실제**: 7×7×7 창 안에서만 attention하고, 다음 층에서 창을 밀어 이웃 창과 정보를 섞습니다. 전역 attention은 토큰이 26만 개일 때 행렬 하나가 256 GB라 불가능합니다.
- ❌ **오해**: SAM에 CBCT slice를 넣으면 치아와 하치조관이 바로 나온다.
  ✅ **실제**: SAM은 자연 영상으로 학습했고 2D입니다. 낮은 대비, 금속 아티팩트, slice 간 일관성 문제로 그대로 쓰기 어렵습니다. 의료용으로 다시 학습한 MedSAM, SAM-Med3D, nnInteractive도 "점·박스를 주는 사람"이 있는 상호작용 도구로 먼저 씁니다.
- ❌ **오해**: foundation model이면 우리 데이터 검증 없이 써도 된다.
  ✅ **실제**: TotalSegmentator, VISTA3D는 주로 의료 CT로 학습했습니다. 치과 CBCT의 장비, FOV, 금속 아티팩트, 치아 번호는 우리 데이터로 따로 검증해야 합니다. 라이선스도 모델마다 다릅니다.
- ❌ **오해**: patch를 작게 할수록 항상 좋다.
  ✅ **실제**: 가는 구조는 작은 patch가 유리하지만 patch 한 변을 절반으로 줄이면 토큰은 2³ = 8배, 전역 attention 비용은 8² = 64배로 늘어납니다.

## 8. 연습문제

**문제 8-1 (★).** attention 점수를 `√d`로 나누지 않으면 d가 클 때 어떤 문제가 생기나요?

<details><summary>정답과 풀이</summary>

d차원 벡터의 내적은 성분 d개의 합이라 d가 클수록 값의 크기(분산)가 커집니다. 큰 값이 softmax에 들어가면 가장 큰 칸이 거의 1, 나머지가 거의 0이 되어 한 토큰만 보게 되고, softmax의 기울기가 거의 0이 되어 학습이 느려집니다. `√d`로 나누면 내적의 분산이 d와 무관하게 유지됩니다.

</details>

**문제 8-2 (★).** 치과 CBCT 분할 벤치마크에서 nnU-Net 계열 CNN이 Transformer 계열보다 자주 이기는 이유를 세 가지 쓰세요.

<details><summary>정답과 풀이</summary>

(1) 데이터가 수백 스캔 규모라, 지역성과 평행이동 등변성을 구조에 내장한 합성곱이 적은 데이터에서 더 잘 일반화합니다. (2) nnU-Net은 patch 크기, 정규화, augmentation, 후처리를 데이터에 맞춰 자동 설정하고, 성능 차이의 상당 부분이 이런 설정에서 나옵니다(ToothFairy2: mirroring 제거로 +6.63%p). (3) 큰 patch(예: 160×320×320)를 쓰는 CNN도 넓은 문맥을 이미 보므로, attention의 장점인 전역 문맥이 덜 부각됩니다. 덧붙여 새 구조 논문은 약한 기준선과 비교하는 경우가 많다는 지적이 있습니다(nnU-Net Revisited).

</details>

**문제 8-3 (★★).** ToothFairy2 Challenge 1위가 쓴 patch 크기 160×320×320을 ViT처럼 16³ patch로 나눠 토큰으로 만든다고 합시다. (가) 토큰 수, (나) float32 attention 행렬 하나의 크기(MB, 1 MB = 2^20 B), (다) 12 head × 12층이면 attention 행렬만 몇 GB인가요?

<details><summary>정답과 풀이</summary>

- (가) 160/16 × 320/16 × 320/16 = 10 × 20 × 20 = **4,000 토큰**
- (나) 4,000² = 16,000,000칸 × 4 B = 64,000,000 B ≈ **61.0 MB**
- (다) 61.0 MB × 144 ≈ 8,789 MB ≈ **8.58 GB** (학습 때는 역전파용 저장까지 더해집니다)
- 검산: `n=10*20*20; b=n*n*4; print(b/2**20, b*144/2**30)` → `61.035 8.583`

</details>

**문제 8-4 (★★).** 예제 5-1에서 토큰 1의 query만 10배([10, 0])로 키우면 토큰 1의 가중치와 출력은 어떻게 바뀌나요?

<details><summary>정답과 풀이</summary>

- 점수 1행 = [10, 0, 10] / √2 = [7.0711, 0, 7.0711]
- softmax: `e^-7.0711 ≈ 0.00085`이므로 가중치 ≈ **[0.4998, 0.0004, 0.4998]**
- 출력 = 0.4998 × [1, 0] + 0.0004 × [0, 2] + 0.4998 × [1, 1] ≈ **[0.9996, 0.5006]**
- 점수가 커지면 softmax가 날카로워져 토큰 2를 거의 무시합니다. 내적 크기가 커지는 효과를 `√d`로 눌러 주는 이유와 같습니다.
- 검산: `S=np.array([1,0,1])*10/np.sqrt(2); A=np.exp(S)/np.exp(S).sum()` → `[0.49979 0.00042 0.49979]`, `A@V` → `[0.9996 0.5006]`

</details>

**문제 8-5 (★★).** 토큰 격자가 32³일 때 전역 attention과 7³ 창 attention의 비교 칸 수를 각각 구하고, 몇 배 차이인지 구하세요.

<details><summary>정답과 풀이</summary>

- N = 32³ = 32,768
- 전역: N² = **1,073,741,824**
- 창: N × 343 = **11,239,424**
- 비율 = N / 343 = **약 95.5배**
- 토큰 격자가 64³일 때(764배)보다 차이가 작습니다. N이 클수록 창 방식의 이득이 커집니다.
- 검산: `n=32**3; print(n*n, n*343, n/343)` → `1073741824 11239424 95.53`

</details>

**문제 8-6 (★★★, 우리 프로젝트).** 우리 로봇의 수술 계획에 지금까지 라벨이 없던 구조인 **이공(mental foramen) 위치**와 **상악동 바닥**을 새로 넣어야 합니다. 라벨은 0개이고, 라벨러 1명이 2주를 쓸 수 있습니다. 선택지는 (A) SAM-Med3D로 zero-shot, (B) nnInteractive로 라벨을 빠르게 만든 뒤 nnU-Net 학습, (C) DentalSegmentator를 fine-tune, (D) Swin UNETR를 처음부터 학습입니다. 각 선택지의 장단점과 추천 순서를 쓰세요.

<details><summary>정답과 풀이</summary>

- (A) 학습 없이 바로 시험할 수 있지만, 이공처럼 작고 대비가 낮은 구멍이나 얇은 상악동 바닥에서 정확도가 검증되지 않았습니다. 매번 사람이 prompt를 줘야 해서 로봇 자동 계획에는 바로 못 씁니다. 빠른 탐색용입니다.
- (B) 3D 상호작용 모델로 라벨을 빠르게 만들고(점·scribble로 수정), 모은 라벨로 nnU-Net을 학습하면 자동 모델과 라벨 데이터가 모두 남습니다. 라벨러 시간을 가장 효율적으로 씁니다. 다만 nnInteractive 학습 데이터에 치과 CBCT가 얼마나 있는지와 라이선스를 확인해야 합니다.
- (C) DentalSegmentator는 하악·상악 마스크를 이미 주므로, 이공(하악 바깥면의 구멍)과 상악동 바닥(상악 위쪽 경계)을 찾을 탐색 범위를 줄여 줍니다. 새 클래스를 추가해 fine-tune하려면 결국 (B)의 라벨이 필요합니다. 가중치가 CC BY 4.0이라 출발점으로 좋습니다.
- (D) 라벨이 적은 상황에서 Transformer를 처음부터 학습하는 것은 이 장의 근거(nnU-Net이 더 강함)와 맞지 않아 우선순위가 가장 낮습니다.
- **추천**: (A)로 하루 정도 가능성 확인 → (B)로 라벨 생성(DentalSegmentator 마스크로 ROI 제한) → (C) 방식으로 nnU-Net 학습 → 같은 분할에서 필요하면 Swin UNETR 등을 비교합니다. 이공은 9장의 하치조관 끝점과 이어지므로, 관 중심선 끝점과 이공 위치의 거리도 함께 검증합니다.

</details>

## 9. 정리

- ☐ `softmax(QK^T/√d)V`를 토큰 세 개로 손계산하고, `√d`로 나누는 이유를 설명할 수 있다
- ☐ 3D 볼륨의 토큰 수 `N = (D/p)(H/p)(W/p)`와 attention 비용이 N²으로 늘어나는 것을 계산할 수 있다
- ☐ UNETR(patch 16, 전역 attention)와 Swin UNETR(patch 2, 7³ 창)의 설계 차이를 설명할 수 있다
- ☐ 치과 CBCT 벤치마크에서 nnU-Net 계열이 자주 이기는 근거와 이유를 말할 수 있다
- ☐ SAM, MedSAM, SAM-Med3D, TotalSegmentator, VISTA3D, nnInteractive의 역할과 한계를 구분하고, 라벨러 상호작용 워크플로를 그릴 수 있다

## 10. 더 알아보기

- 논문 리뷰: [3D-U-SAM (2023, 철회된 프리프린트)](../2023/2023_Zhang_3D-U-SAM.md) · [ToothFairy2 (2025, CVPR)](../2025/2025_Bolelli_ToothFairy2.md) · [ToothFairy2 Challenge (2026, MedIA)](../2026/2026_Bolelli_ToothFairy2Challenge.md) · [AACNet (2026, 프리프린트)](../2026/2026_AACN_ToothSeg.md) · [DentalSegmentator (2024)](../2024/2024_Dot_DentalSegmentator.md)
- Transformer: [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [UNETR (WACV 2022)](https://arxiv.org/abs/2103.10504) · [Swin UNETR](https://arxiv.org/abs/2201.01266) · [nnU-Net Revisited (MICCAI 2024)](https://arxiv.org/abs/2404.09556)
- Foundation model: [SAM (ICCV 2023)](https://arxiv.org/abs/2304.02643) · [MedSAM (Nat Commun 2024)](https://doi.org/10.1038/s41467-024-44824-z) · [SAM-Med3D](https://arxiv.org/abs/2310.15161) · [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) · [VISTA3D (2025, CVPR)](https://arxiv.org/abs/2406.05285) · [nnInteractive (2025, 프리프린트)](https://arxiv.org/abs/2503.08373)
- 이전 장: [9장 하치조관과 가는 구조](09_IACThinStructures.md) · 다음 장: [11장 라벨이 적을 때](11_LabelEfficient.md) · 최신 흐름: [13장 2026 최신 동향](13_Trends2026.md)
