# [TSGCNet] TSGCNet: Discriminative Geometric Feature Learning with Two-Stream Graph Convolutional Network for 3D Dental Model Segmentation

> **한 줄 요약**: mesh cell의 좌표와 normal 벡터를 한 벡터로 이어 붙이지 않고, 좌표는 graph attention stream(C-stream), normal은 graph max-pooling stream(N-stream)으로 따로 학습한 뒤 고수준에서 합쳐서, 80개 IOS 치아 모델(테스트 16개)의 8-class 분할에서 MeshSegNet보다 OA +2.14%p, mIoU +4.52%p(95.25 / 88.99)를 보고했다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Lingming Zhang, Yue Zhao (공동 1저자) 외 6명 (Deyu Meng, Zhiming Cui, Chenqiang Gao, Xinbo Gao, Chunfeng Lian, Dinggang Shen) · Chongqing University of Posts and Telecommunications, Xi'an Jiaotong University, Macau University of Science and Technology, The University of Hong Kong, ShanghaiTech University, Shanghai United Imaging Intelligence, Korea University |
| 학회/저널 · 연도 | CVPR 2021, pp. 6699–6708. 저널 확장판: Y. Zhao et al., "Two-Stream Graph Convolutional Network for Intra-Oral Scanner Image Segmentation", IEEE TMI vol. 41, no. 4, pp. 826–835, 2022 (GitHub README 기준, 본문 **원문 미확인**) |
| 링크 | [Paper (CVF Open Access)](https://openaccess.thecvf.com/content/CVPR2021/html/Zhang_TSGCNet_Discriminative_Geometric_Feature_Learning_With_Two-Stream_Graph_Convolutional_Network_CVPR_2021_paper.html) · [PDF](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_TSGCNet_Discriminative_Geometric_Feature_Learning_With_Two-Stream_Graph_Convolutional_Network_CVPR_2021_paper.pdf) · arXiv: 없음(찾지 못함) · supplementary: CVF 페이지에 없음 · [Code](https://github.com/ZhangLingMing1/TSGCNet) (PyTorch, **LICENSE 파일 없음**) · Data: 없음(비공개) |
| 태스크 | IOS 치아 mesh의 cell 단위 semantic segmentation (8 class) |
| 대상 구조 | 치아 7종(중절치 T1, 측절치 T2, 견치 T3, 제1·2소구치 T4·T5, 제1·2대구치 T6·T7) + 치은/배경. **좌우 대칭 치아를 같은 class로 묶음**(Fig. 3). 상·하악 구분, 사랑니 class 없음 |
| 데이터 | 교정 환자 IOS 치아 모델 80개(Chongqing Medical University 구강병원 제공), 원본 약 100,000 cell 이상 → 16,000 cell로 decimation(위상 유지). 학습 64 / 테스트 16 무작위 분할. 상·하악 비율, 스캐너 기종은 **원문 미확인**. 비공개 |
| 핵심 지표 | OA 95.25% · mIoU 88.99% (Table 1, 테스트 16개) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#IOS` `#mesh-segmentation` `#tooth-segmentation` `#graph-convolution` `#two-stream` `#graph-attention` `#normal-vector` `#CVPR2021`

---

## 1. 3줄 요약

1. **문제** — MeshSegNet 같은 기존 방법은 cell의 좌표(위치)와 normal(형태)을 하나의 입력 벡터로 이어 붙여 single-stream 네트워크에 넣는다. 두 속성은 기하학적 의미가 완전히 달라(Fig. 1: 가까워도 normal이 다른 cell, 멀어도 normal이 비슷한 cell) 섞으면 판별력이 떨어지고 치은 위 고립된 오분류가 생긴다.
2. **방법** — 같은 KNN graph를 공유하는 두 stream을 둔다. C-stream은 좌표로 graph attention을 써서 치아의 대략적 구조를, N-stream은 normal로 graph max-pooling을 써서 경계의 뚜렷한 형태 변화를 잡고, 다중 스케일 feature를 각 stream에서 모은 뒤 마지막에 합쳐 cell별 class를 예측한다.
3. **결과** — 테스트 16개에서 OA 95.25%, mIoU 88.99%로 PointNet·PointNet++·PointCNN·DGCNN·MeshSegNet보다 높고, 모든 치아 class IoU에서 최고다(Table 1).

## 2. 그림으로 보는 논문

> CVF PDF의 페이지(`#page=N`)로 링크했다. PDF 1쪽 = 논문 6699쪽.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: IOS 치아 mesh<br/>16,000 cell로 decimation"] --> X["cell마다 24-d<br/>꼭짓점 3개 + 중심점의<br/>좌표 12-d, normal 12-d"]
    X --> C0["좌표 M×12"]
    X --> N0["normal M×12"]
    C0 --> C1["C-stream layer 1-3<br/>KNN graph 구성 (K=32)<br/>graph attention 집계<br/>64 → 128 → 256 채널"]
    N0 --> N1["N-stream layer 1-3<br/>C-stream과 같은 KNN graph 공유<br/>graph max-pooling 집계<br/>64 → 128 → 256 채널"]
    C1 -->|"층마다 KNN graph 전달"| N1
    C1 --> CF["C 다중 스케일 concat<br/>M×448 → MLPc 512"]
    N1 --> NF["N 다중 스케일 concat<br/>M×448 → MLPn 512"]
    CF --> FU["고수준 fusion<br/>concat M×1024"]
    NF --> FU
    FU --> P["MLPpred<br/>512 → 256 → 128 → C"]
    P --> O["출력: cell별 8-class 확률<br/>T1–T7 + 치은"]
```

KNN graph는 각 층의 입력 feature 공간에서 C-stream이 만들고, N-stream은 같은 graph를 그대로 쓴다. 그래서 N-stream의 max-pooling은 공간적으로 가까운 이웃 안에서만 일어나고, normal만 비슷한 먼 cell(다른 class)이 섞이지 않는다.

### 2.2 핵심 Figure 해설

#### Fig. 1 — 왜 좌표와 normal을 따로 봐야 하는가 ([원문 보기, PDF p.1](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_TSGCNet_Discriminative_Geometric_Feature_Learning_With_Two-Stream_Graph_Convolutional_Network_CVPR_2021_paper.pdf#page=1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 치아 모델 위의 cell A, B, C와 single-stream / two-stream 결과 비교 | 파란 상자 확대: A와 B는 공간적으로 가깝지만 normal이 크게 다르고, A와 C는 normal이 비슷하지만 멀리 떨어져 있다. 빨간 점선 원은 single-stream의 고립된 오분류 | 좌표와 normal은 서로 다른 정보를 담으므로 단순 concat은 오히려 혼란을 준다는 논문의 동기 그림 |

#### Fig. 2 — TSGCNet 구조 ([원문 보기, PDF p.3](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_TSGCNet_Discriminative_Geometric_Feature_Learning_With_Two-Stream_Graph_Convolutional_Network_CVPR_2021_paper.pdf#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 위 파란 띠 = C-stream(Attention-based layer 1–3), 아래 초록 띠 = N-stream(MaxPooling-based layer 1–3), 아래쪽 = feature fusion과 출력 | 빨간 화살표 = graph 구성(C-stream에서만), 초록 화살표 = 공유 graph(C → N), 파란 화살표 = skip connection. 각 stream의 F¹, F², F³(64, 128, 256)를 이어 M×448로 만들고 MLP로 512, 두 stream을 이어 1024, 마지막 MLPpred로 M×C | 집계 연산을 입력 성질에 맞춰 고른 것이 핵심("input-aware"). 위치 정보는 이웃별 가중 평균(attention)이, 형태 정보는 이웃 중 가장 두드러진 값(max)이 맞다는 주장 |

#### Fig. 3 — 라벨 정의 ([원문 보기, PDF p.5](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_TSGCNet_Discriminative_Geometric_Feature_Learning_With_Two-Stream_Graph_Convolutional_Network_CVPR_2021_paper.pdf#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 수작업 라벨 예시. 좌우 대칭 위치의 치아가 같은 라벨(T1–T7) | 중앙에서 바깥쪽으로 T1(중절치) … T7(제2대구치), BG = 치은 | **좌우를 구분하지 않는 8-class**다. FDI 번호(예: 11 vs 21)를 주지 않으므로 개별 치아 instance를 얻으려면 좌우 분리 후처리가 따로 필요하다 |

#### Fig. 4 — 정성 비교 ([원문 보기, PDF p.7](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_TSGCNet_Discriminative_Geometric_Feature_Learning_With_Two-Stream_Graph_Convolutional_Network_CVPR_2021_paper.pdf#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 대표 치아 모델 4개에 대한 PointNet, PointNet++, PointCNN, DGCNN, MeshSegNet, TSGCNet 결과와 GT | 1–2행 파란 화살표 = 치열 부정(misalignment) 부위, 3–4행 초록 점선 원 = 인접 앞니 경계 | PointNet 계열은 과소·과대 분할, DGCNN·MeshSegNet은 치아 전체 구조를 놓친다. 4행에서 MeshSegNet은 치아에서 먼 치은에도 고립 오분류를 만든다(본문 4.3). TSGCNet은 앞니 경계를 더 잘 가른다 |

#### Fig. 5 — 집계 방식별 결과 ([원문 보기, PDF p.8](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_TSGCNet_Discriminative_Geometric_Feature_Learning_With_Two-Stream_Graph_Convolutional_Network_CVPR_2021_paper.pdf#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 한 치아 모델에 대한 M+A, M+M, A+A, A+M(최종) 결과 | 첫 글자 = C-stream 집계, 둘째 = N-stream 집계(A = attention, M = max-pooling) | C-stream에 max-pooling을 쓰면(M+A, M+M) outlier가 많아지고, N-stream에 max-pooling을 쓴 A+M이 A+A보다 경계가 정확하다 |

#### Fig. 6 — 한계: 치아 12개 모델 ([원문 보기, PDF p.8](https://openaccess.thecvf.com/content/CVPR2021/papers/Zhang_TSGCNet_Discriminative_Geometric_Feature_Learning_With_Two-Stream_Graph_Convolutional_Network_CVPR_2021_paper.pdf#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 치아가 12개뿐인 모델의 원본, GT, TSGCNet 결과 | 파란 점선 원 = T6 오분류 | 12개 치아 모델에서는 가장 바깥 치아가 T6으로 라벨되는데(보통은 T7), 모델이 위치 관습을 학습해 T6을 많이 틀린다 |

**실패 사례**: 저자가 명시한 한계는 치아 12개 모델(Fig. 6)이다. 맨 끝 치아의 라벨이 일반 모델(T7)과 달라(T6) 오분류가 많고, 원인은 그런 학습 사례가 적어서라고 본다. 결손치·사랑니·보철·브래킷 같은 경우의 정량 분석은 없다. 테스트가 16개뿐이라 실패 유형 통계도 없다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

테스트 16개, mIoU (Table 1):

```mermaid
xychart-beta
    title "Table 1 mIoU (%), 테스트 16개"
    x-axis ["PointNet", "PointCNN", "PointNet++", "DGCNN", "MeshSegNet", "TSGCNet"]
    y-axis "mIoU (%)" 60 --> 95
    bar [66.86, 72.86, 78.14, 84.30, 84.47, 88.99]
```

Ablation, stream 구조별 mIoU (Table 2). 한 stream만 쓰면 크게 무너진다:

```mermaid
xychart-beta
    title "Table 2 stream 구조별 mIoU (%)"
    x-axis ["N-stream만", "C-stream만", "single-stream concat", "TSGCNet"]
    y-axis "mIoU (%)" 0 --> 100
    bar [20.77, 63.79, 73.44, 88.99]
```

### 3.2 핵심 수치 표

지표: OA = 정답 cell 수 / 전체 cell 수, mIoU = 8 class IoU 평균. 거리 지표(mm)는 없다.

Table 1 — 테스트 16개, class별 IoU (%):

| 방법 | OA ↑ | mIoU ↑ | T1 | T2 | T3 | T4 | T5 | T6 | T7 | BG |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PointNet | 84.95 | 66.86 | 55.31 | 65.31 | 69.35 | 75.47 | 72.21 | 66.18 | 74.71 | 84.86 |
| PointCNN | 88.61 | 72.86 | 61.72 | 66.45 | 68.10 | 78.98 | 78.57 | 70.51 | 72.15 | 86.39 |
| PointNet++ | 90.25 | 78.14 | 67.82 | 74.61 | 78.10 | 82.73 | 80.70 | 74.67 | 78.94 | 87.52 |
| DGCNN | 91.93 | 84.30 | 82.18 | 79.95 | 82.09 | 87.88 | 86.24 | 80.14 | 84.26 | 91.65 |
| MeshSegNet | 93.11 | 84.47 | 81.31 | 83.65 | 82.15 | 82.87 | 84.81 | 81.93 | 87.10 | 91.94 |
| **TSGCNet** | **95.25** | **88.99** | **86.01** | **87.48** | **89.38** | **90.44** | **89.54** | **85.99** | **89.32** | **93.76** |

**표 내부 불일치 메모**: 나머지 5개 행은 class IoU 8개의 평균이 mIoU와 맞는다(예: TSGCNet 711.92 / 8 = 88.99). 그런데 **PointNet 행은 class 평균이 70.43인데 mIoU가 66.86**으로 적혀 있다. 본문 4.3절은 MeshSegNet을 [27]로 인용했는데 [27]은 graph attention convolution 논문이고 MeshSegNet은 [14]다(인용 번호 오류).

### 3.3 Ablation — 무엇이 효과가 있었나

| 제거·변경한 구성요소 | 성능 변화 (OA / mIoU) | 해석 |
| --- | --- | --- |
| N-stream 제거, C-stream만 (TSGCNet-C, Table 2) | 95.25 / 88.99 → 83.23 / 63.79 | 좌표만으로는 경계 구분이 안 된다 |
| C-stream 제거, N-stream만 (TSGCNet-N) | → 55.42 / 20.77 | normal만으로는 위치(어느 치아인지)를 알 수 없다. 사실상 실패 |
| 좌표·normal concat single-stream (TSGCNet-S) | → 87.25 / 73.44 | 두 정보를 섞으면 각각 쓰는 것보다는 낫지만 two-stream보다 15.55%p 낮다 |
| 집계 M+M (둘 다 max-pooling, Table 3) | → 94.56 / 86.24 | C-stream에는 attention이 낫다 |
| 집계 A+A (둘 다 attention) | → 95.01 / 87.35 | N-stream에는 max-pooling이 낫다(경계 정밀) |
| 집계 M+A (반대로 배치) | → 93.93 / 85.67 | 최악. 집계 방식의 배치가 중요 |
| 저수준 fusion: 층마다 두 stream feature를 이어 다음 층 입력으로 (L-fusion, Table 4) | → 93.28 / 85.49 | 이른 fusion은 다시 혼란을 주고, 섞인 feature로 만든 KNN graph의 이웃이 실제 공간과 어긋난다 |

TSGCNet-S가 Table 1의 MeshSegNet(84.47)보다도 낮다는 점(73.44)은 눈여겨볼 만하다. 즉 TSGCNet 백본을 single-stream으로 쓰면 MeshSegNet보다 못하고, 성능 이득은 대부분 two-stream 분리에서 나온다.

## 4. 방법 핵심

- **입력/출력**: 16,000 cell로 줄인 치아 mesh. cell마다 꼭짓점 3개와 중심점의 좌표(12-d)와 normal(12-d), 합 24-d. 출력은 cell별 C=8 class 확률.
- **백본**: 자체 설계 graph CNN(DGCNN류 동적 KNN graph 기반). 각 stream 3층, 층마다 1D Conv 64 / 128 / 256 채널, K=32.
- **핵심 아이디어**:
  1. **입력 분리**: 좌표와 normal을 별도 stream으로 처리.
  2. **input-aware 집계**: C-stream은 이웃 feature 차이와 이웃 feature로 MLP 가중치를 학습하는 graph attention(식 2–3), N-stream은 channel-wise max-pooling(식 4).
  3. **graph 공유 + 고수준 fusion**: N-stream은 C-stream이 만든 KNN graph를 쓰고, 두 stream은 마지막에만 합친다.
- **손실 함수**: cross-entropy 하나(식 8). 경계 손실·후처리(graph-cut 등) 없음.
- **학습 설정**: NVIDIA GTX 1080 2장, 200 epoch, Adam, batch 4, 초기 lr 1e-3, 20 epoch마다 0.5배. augmentation: [−10, 10] 무작위 평행이동 + y축 기준 [−π/6, π/6] 무작위 회전으로 64개 새 샘플 생성. 추론 시간은 이 논문에 **원문 미확인**(보고 없음). 참고로 TSegFormer 논문(Table 5)은 TSGCNet의 파라미터 수 4.13M, 200건 추론 31.40 s로 측정했다.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| "좌표와 normal을 다르게 다뤄라"라는 단순하고 일반화 가능한 설계 원칙을 ablation으로 깔끔하게 입증(Table 2–4) | **데이터가 매우 작다**: 80개, 테스트 16개. 교차검증·외부 검증 없음 |
| 후처리 없이 end-to-end cell 분류 | **좌우를 구분하지 않는 8-class**. FDI 번호도 개별 instance도 직접 나오지 않음 |
| 코드 공개(PyTorch), 이후 IOS 분할 논문들의 표준 비교 대상이 됨 | 16,000 cell decimation이 필요. 원 해상도 경계 복원 방법 서술 없음 |
| CVPR에 실린 IOS 분할 연구로, 일반 3D shape 분할 모델(PointNet++, DGCNN)과 체계적으로 비교 | 대규모 데이터에서 약함: TSegFormer 논문(16,000 스캔, 다른 그룹의 재현 실험)에서는 TSGCNet이 mIoU 80.85로 비교 7종 중 최하, 외부 200건 임상 기준 실패율 92.5% |
| | 코드에 LICENSE 파일이 없어 법적으로는 재사용 권한이 불명확. 학습 가중치·데이터 없음. 표 내부 수치 불일치(PointNet 행) |

**재현성**: 코드 ☑ (GitHub, LICENSE 없음 → 기본 저작권 적용, 사내 제품 코드에 넣으려면 저자 허락 필요) · 가중치 ☐ · 데이터 ☐ (비공개, Chongqing Medical University 구강병원 제공).

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **설계 원칙**: 좌표(어디에 있나)와 normal(표면이 어떻게 꺾이나)을 분리해 처리하라는 원칙은, 우리가 IOS 치은 경계·치아 경계를 찾는 모델을 만들 때 입력 설계에 바로 반영할 수 있다. 경계(치은 마진, 인접면)는 normal 변화가 결정적이다.
  - 3DTeethSeg'22 / Teeth3DS 계열 비교에서 자주 쓰이는 baseline이라, 우리가 공개 데이터로 벤치마크를 돌릴 때 재현 대상 baseline으로 쓸 수 있다(코드 라이선스 문제로 내부 실험용으로만).
- **주의할 점**:
  - 출력이 좌우를 구분하지 않는 치아 종류 라벨이라 **로봇이 특정 치아(예: 36번)를 지정하는 용도로는 바로 못 쓴다**. 좌우 분리와 번호 부여 후처리가 추가로 필요하다.
  - 80개 데이터로 얻은 수치(mIoU 88.99)는 다른 그룹의 대규모 재현(TSegFormer Table 1: 80.85)과 차이가 크다. 작은 데이터에서의 결과를 우리 데이터 성능의 기대치로 삼으면 안 된다.
  - CBCT–IOS 정합에 쓰려면 치아 instance와 번호가 필요하다. TSGCNet 자체로는 부족하고, 번호를 내는 모델(TSegFormer, 3DTeethSeg'22 상위권 등)이 더 적합하다.
  - 코드에 라이선스가 없다. 상용 로봇 소프트웨어에 포함하려면 저자 허락을 받거나 아이디어만 재구현해야 한다.
- **다음 액션**:
  - [ ] Teeth3DS 공개 데이터로 TSGCNet을 내부 baseline으로 재현해(비배포), 우리 모델 후보와 같은 분할에서 비교 — 담당자 미정 — 기한 미정
  - [ ] 우리 경계 검출 모델 설계 시 "좌표 stream / normal·곡률 stream 분리" 입력 구조를 ablation 후보로 포함 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Lian et al. 2020 — MeshSegNet](../2020/2020_Lian_MeshSegNet.md) | 직접 비교 대상이자 극복 대상: 좌표·normal을 concat한 single-stream mesh 분할. 공동저자(Chunfeng Lian, Dinggang Shen)가 겹친다 |
| [Xu et al. 2019 — 3D Tooth Segmentation and Labeling](../2018/2018_Xu_ToothSegLabeling.md) | 선행 연구로 인용: 수작업 기하 feature를 2D 이미지 patch로 바꿔 CNN 분류 |
| [Zanjani et al. 2021 — Mask-MCNet](2021_Zanjani_MaskMCNet.md) | 동시대 연구: 같은 그룹의 MIDL 2019 semantic 분할을 선행 연구로 인용. Mask-MCNet은 instance 정식화로 다른 길을 감 |
| [Cui et al. 2021 — TSegNet](../2020/2020_Cui_TSegNet.md) | 동시대 연구: 치아 중심 검출 후 치아별 분할(공동저자 Zhiming Cui가 겹친다) |
| [Xiong et al. 2023 — TSegFormer](../2023/2023_Xiong_TSegFormer.md) | 후속 비교: 16,000 스캔에서 TSGCNet을 재현해 mIoU 80.85, 임상 실패율 92.5%로 보고. 작은 데이터 결과의 일반화 한계를 보여줌 |
| [Ben-Hamadou et al. 2022 — Teeth3DS](../2022/2022_BenHamadou_Teeth3DS.md) | 공개 데이터셋: TSGCNet류 모델을 공정하게 비교할 기반 |
| [3DTeethSeg'22 Challenge (2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 공개 벤치마크: 번호 부여 + instance 분할까지 평가 |
| [CrossTooth (2025)](../2025/2025_CrossTooth.md) | 후속: 경계 정밀도를 높이는 최신 IOS 치아 분할 |
| [Jiang et al. 2020 — PointGroup](../2020/2020_Jiang_PointGroup.md) | 일반 3D instance 분할: TSGCNet 출력(종류 라벨)을 instance로 바꾸는 군집화 아이디어 참고 |
| [ToothSeg (CBCT, 2025)](../../cbct/2025/2025_ToothSeg.md) | CBCT 치아 instance + FDI 번호. IOS 쪽도 번호까지 있어야 치아 단위 정합이 가능하다는 대조 |
