# 9장. Transformer와 sparse conv

> **이 장의 목표**: 이 장을 다 읽으면 attention이 Q, K, V로 가중 평균을 만드는 과정을 손으로 계산하고, 10만 점에 전역 attention을 쓰면 메모리가 왜 터지는지 계산하고, 이를 피하는 두 길인 지역·직렬화 attention(Point Transformer, PTv3)과 voxel 해시 기반 sparse convolution을 설명할 수 있습니다.
>
> **선수 장**: [4장 PointNet 계열](04_PointNet.md), [5장 graph와 mesh 신경망](05_GraphMeshNets.md) · **소요 시간**: 약 50분 · **난이도**: ★★☆

## 0. 먼저 풀어 보기

**문제 0-1.** 30명이 있는 방에서 모든 사람이 서로 한 번씩 악수하면 악수는 몇 번일까요? 각자 가장 가까운 4명과만 악수하면 대략 몇 번일까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

모두와 악수하면 30 × 29 / 2 = 435번, 가까운 4명과만 하면 최대 30 × 4 / 2 = 60번입니다. 사람 수 N이 커지면 앞은 N²에 비례해, 뒤는 N에 비례해 늘어납니다. 전역 attention과 지역 attention의 비용 차이가 바로 이것입니다(예제 5-2).

</details>

**문제 0-2.** 가로·세로·높이 각 1,000칸인 3D 바둑판에 돌이 10만 개 놓여 있습니다. 칸마다 "돌 있음/없음"을 다 저장하는 것과 돌이 있는 칸의 좌표만 저장하는 것 중 어느 쪽이 작을까요?

<details><summary>정답</summary>

칸은 10억 개인데 돌은 10만 개뿐이라, 돌이 있는 칸만 저장하는 쪽이 약 1만 배 작습니다. IOS 같은 표면 데이터는 3D 공간의 아주 얇은 껍질만 차지하므로, sparse convolution은 **점이 들어 있는 voxel만** 해시 테이블에 저장하고 계산합니다(3.5절).

</details>

## 1. 한 장으로 보기

```mermaid
flowchart TD
    A["IOS point cloud<br/>1만~10만 점 이상"] --> B{"이웃을 어떻게 정할까"}
    B -->|"모든 점"| G["전역 attention<br/>N x N 행렬, 메모리 N제곱"]
    B -->|"kNN 이웃"| L["Point Transformer<br/>vector attention + 상대 위치"]
    B -->|"직렬화 후 patch"| S["PTv3<br/>공간 채움 곡선으로 정렬<br/>patch 1024개 안에서 attention"]
    B -->|"voxel 격자"| V["voxelization<br/>점유 voxel만 해시에 저장"]
    V --> SC["sparse conv<br/>MinkowskiEngine, spconv"]
    G --> O["점마다 특징"]
    L --> O
    S --> O
    SC --> O
    O --> H["분할 head<br/>semantic, offset, query"]
```

큰 point cloud를 다루는 방법은 결국 "누구를 이웃으로 볼 것인가"의 선택입니다. 전역 attention은 모두를 보지만 비싸고, 나머지 세 방법은 이웃을 줄여 선형에 가까운 비용으로 만듭니다.

## 2. 직관

**비유 1: 회의에서 누구 말을 얼마나 들을지 정하기.** 회의에서 각자 "내가 궁금한 것"(query)을 들고, 다른 사람들은 "내가 아는 분야"(key)와 "내가 할 말"(value)을 가지고 있습니다. 궁금한 것과 분야가 잘 맞는 사람의 말을 더 크게 듣고, 모두의 말을 그 비율로 섞어 정리합니다. 이것이 attention입니다.

- **맞는 부분**: 들을 비율이 고정이 아니라 내용(query와 key의 유사도)에 따라 매번 달라지고, 비율의 합이 1이라는 점이 정확합니다.
- **틀리는 부분**: 회의에서는 사람 수가 적지만, 점 10만 개가 모두와 대화하면 100억 쌍이 됩니다. 그래서 실제로는 "같은 테이블 사람"(지역 이웃)하고만 대화하게 만듭니다.

**비유 2: 넓은 주차장에서 차 있는 칸만 순찰하기.** 1,000칸 주차장에 차가 30대뿐이라면, 모든 칸을 돌지 않고 "차 있는 칸 목록"만 들고 다니며 그 칸과 바로 옆 칸만 확인합니다. sparse convolution이 이렇게 동작합니다.

- **맞는 부분**: 빈 칸은 저장도 계산도 하지 않습니다. 칸 번호로 목록을 바로 찾는 것이 해시 테이블입니다.
- **틀리는 부분**: 주차 칸은 크기가 정해져 있지만 voxel 크기는 우리가 고릅니다. 너무 크면 이웃한 두 치아가 한 칸에 들어가 구분이 사라집니다.

**정확한 정의로 돌아오면**: attention은 query와 key의 유사도를 softmax로 정규화한 가중치로 value를 평균하는 연산이고, sparse convolution은 점유된 voxel의 좌표를 해시 테이블에 저장해 두고 점유된 이웃 voxel끼리만 합성곱 가중치를 곱해 더하는 연산입니다.

## 3. 개념 설명

### 3.1 attention 기초: Q, K, V

- **왜 필요한가**: [5장](05_GraphMeshNets.md)의 EdgeConv는 이웃 특징을 max로 모읍니다. 이웃마다 얼마나 중요한지를 **입력에 따라** 다르게 주고 싶을 때 attention을 씁니다. 예를 들어 경계 근처 점은 같은 치아 쪽 이웃을 더 믿어야 합니다.
- **무엇인가**: 토큰(점) 특징 X에 학습 행렬 세 개를 곱해 Q(query), K(key), V(value)를 만듭니다. 토큰 i의 출력은 "i의 query와 j의 key의 내적"을 softmax한 가중치로 모든 j의 value를 평균한 것입니다. 이 장의 K, V는 attention의 key, value이고, 카메라 내부 행렬 `K`나 mesh vertex 집합 `V`와는 다른 것입니다.
- **어떻게 하나**: 점수 행렬 `S = QK^T / sqrt(d)`를 만들고(d는 특징 차원), 행마다 softmax를 취한 뒤 V를 곱합니다. sqrt(d)로 나누는 이유는 차원이 커질수록 내적 값이 커져 softmax가 한 칸에 쏠리는 것을 막기 위해서입니다. 실제로는 이것을 head 여러 개로 나눠 동시에 하는 multi-head attention을 씁니다.

### 3.2 전역 attention은 왜 10만 점에서 안 되는가

- **왜 필요한가**: 원본 IOS는 vertex가 수만~수십만 개입니다. 다운샘플 없이 처리하면 경계를 잃지 않습니다([8장](08_ToothSegPipelines.md)).
- **무엇인가**: 점수 행렬 S는 N × N입니다. fp32(4바이트)로 저장하면 head 하나, 층 하나에 `4N²` 바이트가 필요합니다. N = 10,000이면 0.4 GB, 16,000이면 1.024 GB, 100,000이면 **40 GB**입니다.
- **어떻게 하나**: TSegFormer는 10,000점에 self-attention 4층을 쓰고, 추론 때 전체 점을 10,000점 묶음으로 나눠 여러 번 돌립니다([TSegFormer 리뷰](../2023/2023_Xiong_TSegFormer.md)). 묶음 크기를 키우지 못하는 이유가 이 N² 비용입니다. 다른 해법은 이웃을 줄이는 것입니다(3.3~3.5절).

```mermaid
xychart-beta
    title "전역 attention 행렬 메모리, fp32, head 1개 층 1개 (GB)"
    x-axis ["1만 점", "1.6만 점", "5만 점", "10만 점"]
    y-axis "GB" 0 --> 45
    bar [0.4, 1.024, 10, 40]
```

### 3.3 지역 attention과 Point Transformer

- **왜 필요한가**: 점의 분할 라벨은 주로 가까운 이웃의 기하로 정해집니다. 멀리 있는 점과의 관계는 층을 쌓고 다운샘플하면서 간접적으로 얻으면 됩니다.
- **무엇인가**: **Point Transformer**(Zhao et al., ICCV 2021)는 점마다 kNN 이웃(예: 16개) 안에서만 attention을 합니다. 두 가지가 보통 attention과 다릅니다. (1) **vector attention**: 내적 하나(스칼라)가 아니라 "query 특징 − key 특징"을 MLP에 넣어 **채널마다 다른 가중치**를 만듭니다. (2) **상대 위치 인코딩**: 좌표 차이 `p_i - p_j`를 MLP θ에 넣은 δ를 가중치와 value 양쪽에 더합니다. 그래서 회전·이동에 덜 민감한 "모양" 정보가 attention에 직접 들어갑니다(4절 식 2).
- **어떻게 하나 (IOS 사례)**: CrossTooth의 점 네트워크는 Point Transformer 5단계(kNN 8/16/16/16/16)이고, 3DTeethSeg'22 1위 CGIP도 Point Transformer로 semantic과 중심 오프셋을 예측했습니다([CrossTooth 리뷰](../2025/2025_CrossTooth.md), [3DTeethSeg'22 리뷰](../2023/2023_BenHamadou_3DTeethSeg22.md)). 비용은 `N × k`에 비례합니다. 다만 kNN 탐색 자체가 느리고 메모리 접근이 불규칙하다는 문제가 남습니다.

### 3.4 Point Transformer V3: 직렬화(serialization)

- **왜 필요한가**: kNN을 매 층 찾는 것이 Point Transformer의 병목이었습니다. PTv3(Wu et al., CVPR 2024)는 "정확한 이웃"을 포기하고 "대충 가까운 점들의 묶음"을 아주 싸게 만드는 쪽을 택했습니다([arXiv 2312.10035](https://arxiv.org/abs/2312.10035)).
- **무엇인가**: 점을 격자 크기 g로 양자화한 정수 좌표 `floor(p / g)`를 **공간 채움 곡선(space-filling curve)** 위의 순번으로 바꿉니다. 공간 채움 곡선은 3D 격자 칸을 한 줄로 꿰는 곡선이라, 순번이 가까우면 대체로 공간에서도 가깝습니다. PTv3는 **Z-order(Morton)** 와 **Hilbert** 곡선, 그리고 축 순서를 바꾼 "Trans" 변형까지 네 가지(Z, TZ, H, TH)를 씁니다. 점마다 64비트 정수 코드 `(batch 번호 << k) | 곡선 순번`을 만들고 이 코드로 정렬합니다.
- **어떻게 하나**: 정렬된 순서에서 **1,024개씩 patch**로 잘라 patch 안에서만 attention을 합니다. 이웃 수가 Point Transformer의 16개에서 1,024개로 늘어나고(논문 표현으로 receptive field 16 → 1024), 층마다 곡선 종류를 바꿔(shuffle order) patch 경계에서 끊기는 이웃 관계를 다른 층이 메웁니다. 논문은 PTv2보다 처리 속도 3배, 메모리 효율 10배를 주장합니다.
- **IOS에서의 주의**: TSegAgent의 비교에서 PTv3는 Teeth3DS mIoU 83.61이었지만, 석고 모델 위주 자체 데이터에서는 36.42로 떨어졌습니다([TSegAgent 리뷰](../2026/2026_TSegAgent.md), 2026 프리프린트). 백본이 강해도 도메인 이동에는 약할 수 있습니다. 이 수치는 TSegAgent 저자가 다시 학습한 결과라는 점도 감안해야 합니다.

### 3.5 voxelization과 sparse convolution

- **왜 필요한가**: 2D 이미지처럼 규칙적인 격자에서는 합성곱이 가장 빠르고 검증된 연산입니다. 하지만 3D를 dense 격자로 만들면 거의 모든 칸이 비어 메모리를 낭비합니다(문제 0-2).
- **무엇인가**: **voxelization**은 점 좌표를 voxel 크기 s로 나눠 내림한 정수 좌표 `floor(x / s)`로 바꾸는 것입니다. 같은 voxel에 든 점들은 특징을 평균해 하나로 합칩니다. **sparse convolution**은 점유된 voxel만 저장하고, 합성곱 커널(예: 3×3×3)이 닿는 이웃 중 점유된 것끼리만 계산합니다. 특히 **submanifold sparse convolution**은 출력도 입력과 같은 점유 voxel에서만 만들어, 층을 쌓아도 표면 껍질이 두꺼워지지 않습니다. 일반 sparse convolution은 이웃 칸까지 출력을 만들어 점유 집합이 부풀어 오릅니다.
- **어떻게 하나 (해시)**: 점유 voxel의 정수 좌표를 키로, 특징 행 번호를 값으로 하는 **해시 테이블**을 만듭니다. 커널 오프셋마다 "좌표 + 오프셋"이 테이블에 있는지 찾아 (입력 행, 출력 행) 쌍 목록(kernel map)을 만들고, 오프셋별로 행렬 곱을 모아서 합니다. 대표 라이브러리는 [MinkowskiEngine](https://github.com/NVIDIA/MinkowskiEngine)(Choy et al., CVPR 2019, MIT 라이선스)과 [spconv](https://github.com/traveller59/spconv)(Apache-2.0)입니다. PointGroup, SoftGroup, Mask3D, OneFormer3D, SegDINO3D가 이 계열 U-Net을 백본으로 씁니다([6장](06_InstanceSegmentation.md)).

```mermaid
flowchart LR
    P["점 좌표 (mm)"] --> Q["양자화<br/>floor(x / s)"]
    Q --> H["해시 테이블<br/>voxel 좌표 → 행 번호"]
    H --> M["kernel map<br/>오프셋마다 점유 이웃 찾기"]
    M --> C["오프셋별 행렬 곱 후 합"]
    C --> F["voxel 특징"]
    F --> D["점으로 되돌리기<br/>점이 속한 voxel 특징 복사"]
```

**voxel 크기는 IOS 스케일로 다시 정해야 합니다.** ScanNet용 공개 설정은 2 cm voxel인데, 치아 하나의 폭이 1 cm 안팎이므로 그대로 쓰면 치아 하나가 voxel 몇 개에 뭉개집니다([PointGroup 리뷰](../2020/2020_Jiang_PointGroup.md)). 3DTeethSeg'22에서 voxel 3D U-Net을 쓴 TeethSeg 팀은 경계 오류가 남았고 번호 식별(TIR)이 6팀 중 가장 낮았습니다(0.8538). voxel을 작게 하면 경계는 살지만 점유 voxel 수와 해시 탐색 비용이 늘어납니다.

## 4. 수식

**식 1. scaled dot-product attention**

$$
\mathrm{Attn}(Q, K, V) = \mathrm{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right) V
$$

**식 2. Point Transformer의 vector attention**

$$
\mathbf{y}_i = \sum_{j \in \mathcal{N}_k(i)} \rho\big(\gamma(\varphi(\mathbf{f}_i) - \psi(\mathbf{f}_j) + \boldsymbol{\delta}_{ij})\big) \odot \big(\alpha(\mathbf{f}_j) + \boldsymbol{\delta}_{ij}\big), \qquad \boldsymbol{\delta}_{ij} = \theta(\mathbf{x}_i - \mathbf{x}_j)
$$

**식 3. voxel 좌표와 해시 키**

$$
\mathbf{g}_i = \left\lfloor \frac{\mathbf{x}_i}{s} \right\rfloor, \qquad \mathrm{key}(\mathbf{g}) = g_x + M g_y + M^2 g_z
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `Q, K, V` | attention의 query, key, value 행렬 (N × d). 카메라 행렬 `K`, vertex 집합 `V`와 다름 | - |
| `d` | query·key 특징 차원 | 정수 |
| `N` | 점(토큰) 개수 | 정수 |
| `k` | 이웃 점 개수 (kNN) | 정수 |
| `N_k(i)` | 점 i의 kNN 이웃 집합 | - |
| `f_i` | i번째 점의 특징 벡터 | - |
| `x_i` | i번째 점의 좌표 | mm |
| `phi, psi, alpha` | query, key, value를 만드는 선형층 | - |
| `gamma, theta` | 가중치 MLP, 위치 인코딩 MLP | - |
| `rho` | 이웃에 대한 softmax (채널별) | 0~1 |
| `delta_ij` | 상대 위치 인코딩 | - |
| `s` | voxel 크기 | mm |
| `g_i` | i번째 점의 정수 voxel 좌표 | 정수 3개 |
| `M` | 축당 voxel 좌표 최대 범위 (키 충돌을 막는 값) | 정수 |

**말로 풀면**:

- 식 1: 토큰 i의 출력은 모든 토큰 value의 가중 평균이고, 가중치는 "i가 찾는 것(query)과 j가 가진 것(key)이 얼마나 맞는가"를 softmax한 값입니다. 행렬 `QK^T`가 N × N이라 비용이 N²입니다.
- 식 2: 이웃 k개로만 합을 제한해 비용을 N·k로 줄입니다. 가중치가 스칼라가 아니라 벡터라서 채널마다 다르게 섞을 수 있고(⊙는 성분별 곱), 상대 위치 δ가 가중치와 value에 모두 들어갑니다.
- 식 3: 좌표를 voxel 크기로 나눠 내림하면 같은 칸의 점은 같은 정수 좌표가 됩니다. 정수 좌표 세 개를 정수 하나로 묶은 키로 해시 테이블을 찾습니다. 실제 라이브러리는 음수 좌표와 충돌을 다루는 더 정교한 해시를 씁니다.

## 5. 손으로 풀어 보는 예제

**예제 5-1. 토큰 3개의 attention**

d = 2이고, 계산을 쉽게 하려고 Q와 K를 같게 둡니다.

```text
Q = K = [[1, 0],      V = [[1, 0],
         [0, 1],           [0, 2],
         [1, 1]]           [1, 1]]
```

1. `QK^T` = [[1, 0, 1], [0, 1, 1], [1, 1, 2]]
2. sqrt(2) = 1.4142로 나누기: [[0.7071, 0, 0.7071], [0, 0.7071, 0.7071], [0.7071, 0.7071, 1.4142]]
3. 1행 softmax: e^0.7071 = 2.0281, e^0 = 1. 합 = 2.0281 + 1 + 2.0281 = 5.0562 → **[0.4011, 0.1978, 0.4011]**
4. 3행 softmax: e^1.4142 = 4.1133. 합 = 2.0281 × 2 + 4.1133 = 8.1695 → **[0.2483, 0.2483, 0.5035]**
5. 1행 출력 = 0.4011 × (1, 0) + 0.1978 × (0, 2) + 0.4011 × (1, 1) = (0.8022, 0.3956 + 0.4011) = **(0.8022, 0.7967)**
6. 3행 출력 = 0.2483 × (1, 0) + 0.2483 × (0, 2) + 0.5035 × (1, 1) = **(0.7517, 1.0)**. 둘째 성분이 정확히 1이 되는 이유는 `2a + b`가 가중치 합 1과 같기 때문입니다.

토큰 3은 자기 자신과 가장 닮아(점수 1.4142) 자기 value에 가장 큰 가중치 0.5035를 줍니다.

**예제 5-2. N² 메모리 계산**

1. N = 100,000, fp32 4바이트: 100,000² × 4 = 4 × 10^10 바이트 = **40 GB** (head 1개, 층 1개)
2. 같은 N에서 patch 1,024개 단위 attention(PTv3식): 대략 N × 1,024 × 4 = **409.6 MB**
3. kNN 16개 이웃 attention(Point Transformer식): N × 16 × 4 = **6.4 MB**
4. 결론: 전역 attention은 head 8개, 층 여러 개를 곱하면 어떤 GPU에도 들어가지 않습니다. 실제 구현(FlashAttention 등)은 행렬을 다 저장하지 않고 조각내 계산해 메모리를 줄이지만, 계산량 N²은 그대로입니다.

**예제 5-3. 점 7개를 voxel 0.5 mm로 양자화하기**

| 점 | 좌표 (mm) | `floor(x / 0.5)` | 키 `g_x + 1000 g_y + 10^6 g_z` |
| --- | --- | --- | --- |
| 1 | (0.1, 0.2, 0.0) | (0, 0, 0) | 0 |
| 2 | (0.4, 0.1, 0.3) | (0, 0, 0) | 0 |
| 3 | (0.6, 0.2, 0.1) | (1, 0, 0) | 1 |
| 4 | (0.9, 0.4, 0.2) | (1, 0, 0) | 1 |
| 5 | (1.2, 1.3, 0.0) | (2, 2, 0) | 2002 |
| 6 | (0.2, 0.45, 0.49) | (0, 0, 0) | 0 |
| 7 | (1.4, 1.1, 0.4) | (2, 2, 0) | 2002 |

1. 점유 voxel은 **3개**: (0, 0, 0)에 점 3개, (1, 0, 0)에 2개, (2, 2, 0)에 2개.
2. 해시 테이블: {0 → 0번 행, 1 → 1번 행, 2002 → 2번 행}.
3. 이 점들을 감싸는 dense 격자는 3 × 3 × 1 = 9칸이므로 점유율은 3/9입니다. 실제 IOS에서는 표면만 차 있어 점유율이 훨씬 낮습니다.
4. voxel (1, 0, 0)의 3×3×3 이웃 27칸 중 테이블에 있는 것: (0, 0, 0)과 자기 자신 (1, 0, 0). (2, 2, 0)은 y 차이가 2라 커널 밖입니다. submanifold conv는 이 두 칸의 특징만 가중합합니다.

## 6. 코드로 확인

```python
import numpy as np

# (1) 토큰 3개, d = 2의 scaled dot-product attention
Q = np.array([[1, 0], [0, 1], [1, 1]], float)
K = Q.copy()
V = np.array([[1, 0], [0, 2], [1, 1]], float)
S = Q @ K.T / np.sqrt(Q.shape[1])                 # 점수 (3, 3)
A = np.exp(S) / np.exp(S).sum(axis=1, keepdims=True)  # 행마다 softmax
print(np.round(S, 4))     # [[0.7071 0. 0.7071] [0. 0.7071 0.7071] [0.7071 0.7071 1.4142]]
print(np.round(A, 4))     # [[0.4011 0.1978 0.4011] [0.1978 0.4011 0.4011] [0.2483 0.2483 0.5035]]
print(np.round(A @ V, 4)) # [[0.8022 0.7967] [0.5989 1.2033] [0.7517 1.    ]]

# (2) attention 행렬 메모리 (fp32 4바이트, head 1개, 층 1개)
for N in [10_000, 16_000, 100_000]:
    print(N, N * N * 4 / 1e9, "GB")   # 0.4 / 1.024 / 40.0 GB
print(100_000 * 1024 * 4 / 1e6, "MB (patch 1024)", 100_000 * 16 * 4 / 1e6, "MB (kNN 16)")
# 409.6 MB (patch 1024) 6.4 MB (kNN 16)

# (3) voxel 0.5 mm로 점 7개 양자화 -> 해시(dict)로 점유 voxel 찾기
P = np.array([[0.1, 0.2, 0.0], [0.4, 0.1, 0.3], [0.6, 0.2, 0.1], [0.9, 0.4, 0.2],
              [1.2, 1.3, 0.0], [0.2, 0.45, 0.49], [1.4, 1.1, 0.4]])
g = np.floor(P / 0.5).astype(int)
key = g[:, 0] + 1000 * g[:, 1] + 1000_000 * g[:, 2]   # 정수 키 (각 축 < 1000 가정)
table = {}
for kk in key:
    table.setdefault(int(kk), len(table))          # 키 -> voxel 번호
print(g.tolist())   # [[0,0,0],[0,0,0],[1,0,0],[1,0,0],[2,2,0],[0,0,0],[2,2,0]]
print(table, np.bincount([table[int(kk)] for kk in key]))  # {0: 0, 1: 1, 2002: 2} [3 2 2]
# voxel (1,0,0)의 3x3x3 이웃 중 점유된 것 (submanifold conv가 보는 이웃)
nb = [(1+a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
print([n for n in nb if n[0] + 1000*n[1] + 1000_000*n[2] in table and min(n) >= 0])
# [(0, 0, 0), (1, 0, 0)]

# (4) 2D Morton(Z-order) 코드: x 비트는 짝수 자리, y 비트는 홀수 자리
morton = lambda x, y: sum(((x >> b) & 1) << (2*b) | ((y >> b) & 1) << (2*b+1) for b in range(8))
print([morton(x, y) for x, y in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 3)]])  # [0, 1, 2, 3, 14]
```

출력은 5절 손계산과 같습니다. (4)의 Morton 코드는 PTv3가 쓰는 Z-order 곡선의 2D 판입니다. (0,0), (1,0), (0,1), (1,1)이 0~3번으로 "Z" 모양을 그리며 이어지는 것을 확인할 수 있습니다. 키 계산의 `min(n) >= 0` 조건은 예제용 단순 키가 음수 좌표를 다루지 못하기 때문에 넣었습니다.

**실제로는 이렇게**: PyTorch의 `torch.nn.functional.scaled_dot_product_attention`이 (1)을 메모리 효율적으로 계산합니다. PTv3와 Point Transformer 계열은 [Pointcept](https://github.com/Pointcept/Pointcept) 코드베이스에 모여 있고, sparse conv는 spconv의 `SubMConv3d`, `SparseConv3d`나 MinkowskiEngine의 `MinkowskiConvolution`으로 씁니다. 사용 전에 각 저장소의 라이선스를 확인합니다.

## 7. 자주 하는 오해

- ❌ **오해**: Transformer 백본을 쓰면 IOS 분할이 항상 더 좋아진다.
  ✅ **실제**: TSegFormer 표에서 Point Transformer(93.3)와 DGCNN(93.15)의 mIoU 차이는 0.15였고, 외부 200건 임상 실패율은 Point Transformer가 51.5%로 TSegFormer(24.0%)의 두 배였습니다. 성능은 백본보다 손실 설계, 데이터 양, 도메인에 더 크게 좌우될 수 있습니다.
- ❌ **오해**: sparse conv는 빈 칸을 0으로 채운 dense conv를 빠르게 계산한 것일 뿐이다.
  ✅ **실제**: 일반 sparse conv는 dense conv와 같은 값을 점유 칸 근처에서만 계산하지만, **submanifold** sparse conv는 출력 위치를 입력 점유 칸으로 제한하므로 dense conv와 결과가 다릅니다. 그 덕분에 층을 쌓아도 표면이 두꺼워지지 않습니다.
- ❌ **오해**: voxel을 작게 할수록 무조건 정확하다.
  ✅ **실제**: voxel이 작으면 경계는 살지만 점유 voxel 수가 늘고, 같은 커널 크기의 receptive field가 mm 단위로 좁아져 치아 전체 모양을 보기 어려워집니다. 층 수나 다운샘플 단계를 함께 조정해야 합니다.
- ❌ **오해**: PTv3의 직렬화는 이웃을 정확히 찾지 못하니 품질을 희생한 근사다.
  ✅ **실제**: 한 patch 안의 이웃 관계는 근사지만, patch 크기가 1,024로 커서 receptive field가 넓어지고, 층마다 곡선을 바꿔 끊긴 관계를 보완합니다. PTv3 논문은 이 교환으로 속도와 메모리를 크게 줄이면서 정확도도 유지·향상했다고 보고합니다.

## 8. 연습문제

**문제 8-1 (★).** 식 1에서 `QK^T`를 sqrt(d)로 나누지 않으면 d가 클 때 어떤 문제가 생기나요?

<details><summary>정답과 풀이</summary>

성분이 평균 0, 분산 1인 벡터 두 개의 내적은 분산이 d라서, d가 크면 점수 값이 커집니다. 큰 값에 softmax를 취하면 거의 한 토큰에 가중치 1이 몰리고(one-hot에 가까워짐) 나머지 gradient가 0에 가까워져 학습이 어려워집니다. sqrt(d)로 나누면 점수의 분산이 1 근처로 유지됩니다.

</details>

**문제 8-2 (★).** 일반 sparse convolution(3×3×3)을 표면 점유 voxel에 여러 번 적용하면 점유 집합은 어떻게 변하나요? submanifold sparse convolution과 비교하세요.

<details><summary>정답과 풀이</summary>

일반 sparse conv는 점유 voxel의 이웃 칸에도 출력을 만들므로 한 번 적용할 때마다 점유 집합이 한 칸씩 부풀어, 얇은 표면이 두꺼운 판처럼 변합니다. 메모리가 늘고 "표면"이라는 구조가 흐려집니다. submanifold conv는 출력 위치를 입력 점유 칸으로 고정해 점유 집합이 그대로입니다. 그래서 U-Net의 대부분 층은 submanifold로 쌓고, 해상도를 바꾸는 층에서만 stride가 있는 일반 sparse conv를 씁니다.

</details>

**문제 8-3 (★★).** N = 16,000점에 head 8개 전역 attention을 fp16(2바이트)으로 쓰면 attention 행렬 메모리는 층 하나에 몇 GB인가요?

<details><summary>정답과 풀이</summary>

16,000² × 2 × 8 = 4.096 × 10^9 바이트 = **4.096 GB**. 층 4개면 학습 시 역전파용으로 저장해야 해서 16 GB를 넘습니다. 검산: `print(16000**2*2*8/1e9)` → `4.096`

</details>

**문제 8-4 (★★).** 6절 (4)의 규칙(x 비트는 짝수 자리, y 비트는 홀수 자리)으로 (3, 1), (2, 2), (1, 2), (2, 1)의 Morton 코드를 구하세요. (1, 1)과 (2, 1)은 공간에서 붙어 있는데 코드 차이는 얼마인가요?

<details><summary>정답과 풀이</summary>

- (3, 1): x = 11₂ → 2^0 + 2^2 = 5, y = 01₂ → 2^1 = 2 → **7**
- (2, 2): x = 10₂ → 2^2 = 4, y = 10₂ → 2^3 = 8 → **12**
- (1, 2): x → 1, y → 8 → **9**
- (2, 1): x → 4, y → 2 → **6**
- (1, 1)은 3, (2, 1)은 6이라 차이가 3입니다. 붙어 있어도 Z 모양이 꺾이는 자리에서는 순번이 떨어집니다. 그래서 PTv3는 곡선을 여러 개(Z, TZ, H, TH) 번갈아 씁니다.
- 검산: `[morton(*p) for p in [(3,1),(2,2),(1,2),(2,1)]]` → `[7, 12, 9, 6]`

</details>

**문제 8-5 (★★).** 예제 5-3의 점 7개를 voxel 크기 1.0 mm와 0.25 mm로 양자화하면 점유 voxel은 각각 몇 개인가요? 이 결과가 voxel 크기 선택에 대해 말해 주는 것은 무엇인가요?

<details><summary>정답과 풀이</summary>

- 1.0 mm: (0,0,0)에 점 5개, (1,1,0)에 2개 → **2개**
- 0.25 mm: (0,0,0), (1,0,1), (2,0,0), (3,1,0), (4,5,0), (0,1,1), (5,4,1)로 모두 다름 → **7개**
- voxel이 크면 서로 다른 점(예: 경계 양쪽의 치아와 잇몸)이 한 칸에 합쳐져 라벨이 섞이고, 작으면 점마다 칸이 생겨 sparse의 이점(합치기)이 사라집니다. IOS에서는 경계 홈의 폭과 메모리를 함께 보고 정합니다.
- 검산: `len({tuple(r) for r in np.floor(P/s).astype(int)})` → s = 1.0에서 2, 0.25에서 7

</details>

**문제 8-6 (★★★, 우리 프로젝트).** 우리 IOS 원본은 약 15만 vertex이고, 로봇 계획에는 치은연 경계가 원본 해상도에서 정확해야 합니다. GPU는 24 GB 한 장입니다. (가) 전역 attention 백본을 원본에 바로 쓸 수 없는 이유를 수치로, (나) PTv3식 직렬화 attention과 sparse conv U-Net 중 하나를 골라 설정(voxel 또는 격자 크기)을 정할 때 고려할 점 두 가지를, (다) 백본을 바꾸기 전에 먼저 확인해야 할 위험 하나를 쓰세요.

<details><summary>정답과 풀이</summary>

- (가) 150,000² × 4바이트 = 9 × 10^10 바이트 = **90 GB**로, head 1개 층 1개만으로도 24 GB를 넘습니다.
- (나) ① 격자(voxel) 크기는 원본 vertex 간격과 치아-잇몸 경계 홈의 폭보다 작아야 경계 양쪽이 한 칸에 섞이지 않습니다. 공개 설정(ScanNet 2 cm)을 그대로 쓰면 안 되고, mm 이하 단위로 다시 정해 sweep해야 합니다. ② 작은 격자로 생기는 좁은 receptive field를 다운샘플 단계 수나 patch 크기(PTv3는 1,024)로 보완해, 치아 하나(약 1 cm) 이상을 한 번에 볼 수 있게 합니다. 어느 쪽이든 원본 vertex로 특징을 되돌리는 단계(voxel → 점)에서 경계가 뭉개지지 않는지 원본 해상도 경계 지표로 확인합니다.
- (다) 도메인 이동입니다. TSegAgent의 재평가에서 PTv3는 Teeth3DS mIoU 83.61에서 석고 모델 위주 자체 데이터 36.42로 떨어졌습니다. 우리 스캐너·환자군 소량으로 먼저 평가해, 백본보다 데이터·증강·정규화가 문제인지부터 가려야 합니다. 라이선스(코드, 사전학습 가중치)도 함께 확인합니다.

</details>

## 9. 정리

- ☐ Q, K, V로 attention 가중치와 출력을 손으로 계산하고, sqrt(d)로 나누는 이유를 설명할 수 있다
- ☐ 전역 attention의 메모리가 N²에 비례함을 계산으로 보이고, 10만 점에서 왜 불가능한지 말할 수 있다
- ☐ Point Transformer의 vector attention과 상대 위치 인코딩, PTv3의 공간 채움 곡선 직렬화와 patch attention을 설명할 수 있다
- ☐ voxelization, 해시 테이블, submanifold sparse conv가 표면 데이터를 효율적으로 처리하는 방법을 설명할 수 있다
- ☐ IOS에서 voxel 크기와 백본을 고를 때 경계 정확도, 메모리, 도메인 이동을 함께 고려할 수 있다

## 10. 더 알아보기

- 논문 리뷰: [TSegFormer](../2023/2023_Xiong_TSegFormer.md) (EdgeConv + self-attention, 곡률 기반 손실) · [CrossTooth](../2025/2025_CrossTooth.md) (Point Transformer 백본) · [3DTeethSeg'22](../2023/2023_BenHamadou_3DTeethSeg22.md) (Point Transformer 1위, voxel U-Net 4위)
- sparse conv 백본을 쓰는 instance 분할: [PointGroup](../2020/2020_Jiang_PointGroup.md) · [SoftGroup](../2022/2022_Vu_SoftGroup.md) · [Mask3D](../2023/2023_Schult_Mask3D.md) · [OneFormer3D](../2024/2024_Kolodiazhnyi_OneFormer3D.md)
- 원 논문: [Point Transformer (Zhao et al., ICCV 2021)](https://arxiv.org/abs/2012.09164) · [Point Transformer V3 (Wu et al., CVPR 2024)](https://arxiv.org/abs/2312.10035) · [Minkowski CNN (Choy et al., CVPR 2019)](https://arxiv.org/abs/1904.08755) · [Attention Is All You Need (Vaswani et al., NeurIPS 2017)](https://arxiv.org/abs/1706.03762)
- 구현: [MinkowskiEngine (MIT)](https://github.com/NVIDIA/MinkowskiEngine) · [spconv (Apache-2.0)](https://github.com/traveller59/spconv) · [Pointcept](https://github.com/Pointcept/Pointcept)
- 이전 장: [8장 치아 분할 파이프라인](08_ToothSegPipelines.md) · 다음 장: [10장 foundation model 활용](10_FoundationModels.md)
