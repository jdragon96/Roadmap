# [Mask-MCNet] Mask-MCNet: Tooth instance segmentation in 3D point clouds of intra-oral scans

> **한 줄 요약**: Mask R-CNN 구조를 3D point cloud로 옮기되, 표면에만 있는 점 feature를 Monte Carlo ConvNet(MCCNet)으로 3D grid 전체(치아 속 빈 공간 포함)에 퍼뜨려 치아별 3D bounding box를 찾고 box 안의 점을 마스크로 분할한다. IOS를 다운샘플링 없이 patch 단위로 원 해상도 그대로 처리해 Dataset I(60명, 120 스캔) 5-fold CV에서 mIoU 0.98을 보고했다(Table 1).

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Farhad Ghazvinian Zanjani (1저자, 교신) 외 7명 (Arash Pourtaherian, Svitlana Zinger, David Anssari Moin, Frank Claessen, Teo Cherici, Sarah Parinussa, Peter H.N. de With) · Eindhoven University of Technology(TU/e), Promaton Co. Ltd.(암스테르담, 치과 AI 회사) |
| 학회/저널 · 연도 | Neurocomputing, vol. 453, pp. 286–298. 접수 2020-01-08, 수정 2020-04-03, 채택 2020-06-09, **온라인 2021-01-27**, 권호 2021-09. DOI 10.1016/j.neucom.2020.06.145 (DOI 문자열에 2020이 들어 있지만 출판 연도는 2021). 선행 학회판: "Mask-MCNet: Instance Segmentation in 3D Point Cloud of Intra-oral Scans", MICCAI 2019, LNCS pp. 128–136, DOI 10.1007/978-3-030-32254-0_15 (2019-10-10 온라인, 저자 순서가 다름: Zanjani, Anssari Moin, Claessen, Cherici, Parinussa, Pourtaherian, Zinger, de With). 학회판 본문은 paywall이라 **원문 미확인**(초록 수준만 확인: "98% IoU") |
| 링크 | [Paper (DOI)](https://doi.org/10.1016/j.neucom.2020.06.145) · [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0925231221001041) · [저자 기관 저장소 PDF (TU/e, 출판사 최종본)](https://research.tue.nl/files/174571754/1_s2.0_S0925231221001041_main.pdf) · [MICCAI 2019판 (DOI)](https://doi.org/10.1007/978-3-030-32254-0_15) · arXiv: 없음(찾지 못함) · Code: 없음(찾지 못함) · Data: 없음(비공개) |
| 태스크 | IOS point cloud의 치아 instance segmentation(치아별 3D bounding box 검출 + box 안 점 마스크). 치아 번호(FDI)는 "후처리 look-up table로 변환할 수 있다"고만 서술하고 방법·평가는 없음 |
| 대상 구조 | 치관(crown) 단위 치아 instance. 치은은 "치아가 아닌 점(undefined class)"으로 처리. 치근·치조골 없음(IOS 한계) |
| 데이터 | Dataset I: 성인 60명, 120 스캔(상·하악 각 1), **3Shape D500 데스크톱 스캐너로 인상(dental impression)을 스캔**, 악궁당 평균 약 180k 점(100k–310k), 정확도 20 µm 미만. Dataset II: 성인 24명, 48 스캔, **3Shape Trios Move 구강 스캐너**, 스캐너 간 일반화 평가에만 사용. 라벨: Meshmixer 3.4로 FDI 32 class 수작업, 치과 전문가 검수, 스캔당 평균 45분. 모두 비공개 |
| 핵심 지표 | Dataset I (5-fold CV): mIoU 0.98 · mAP 0.98 · mAR 0.97 · 실행 시간 14.6 s (Titan-X, Table 1). Dataset II: mIoU 0.97, box mAP@0.25 0.99 (Table 2) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#IOS` `#point-cloud` `#tooth-instance-segmentation` `#Mask-RCNN-style` `#Monte-Carlo-convolution` `#PointCNN` `#3D-anchor` `#DBSCAN` `#full-resolution`

---

## 1. 3줄 요약

1. **문제** — IOS 치아 분할을 17-class semantic 분할(치은 + 악궁당 치아 16개)로 풀면 (a) 이웃 치아(특히 소구치·대구치)의 치관 모양이 비슷해 배열·결손 같은 전역 문맥이 필요하고, (b) 전역 문맥을 보려면 전체 점군을 다운샘플링해야 해서 치아 경계의 고주파 곡률 정보가 사라진다.
2. **방법** — instance segmentation으로 다시 정의한다. 점군을 patch로 잘라 원 해상도로 처리하고, PointCNN backbone feature를 MCCNet으로 3D grid 노드에 옮긴 뒤 3D anchor 분류·회귀로 치아 box를 찾고, box 안의 점을 binary mask로 분할한다. patch 결과는 DBSCAN으로 묶어 치아당 하나의 검출만 남긴다.
3. **결과** — Dataset I에서 mIoU 0.98로, 비교한 semantic 분할 5종(최고 PointCNN++ 0.94)과 instance 분할 3종(최고 PointRCNN 0.97)보다 높다(Table 1). 다른 스캐너(Dataset II)에서는 0.97로 약 1%p만 떨어졌다(Table 2).

## 2. 그림으로 보는 논문

> Neurocomputing 본문은 HTML figure anchor를 확인하지 못해 TU/e 저장소의 출판사 최종본 PDF 페이지(`#page=N`)로 링크했다. 이 PDF는 앞에 표지 1쪽이 붙어 있어 **PDF 쪽 = 논문 쪽 − 284**다(예: 논문 289쪽 = PDF 5쪽).

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 한 악궁 IOS point cloud<br/>평균 약 180k 점, 원 해상도<br/>xyz (+ 선택적으로 normal)"] --> N["정규화<br/>평균 0, 분산 1"]
    N --> P["3D patch crop<br/>학습: 무작위, 보통 치아 2–4개<br/>추론: 악궁당 약 5개"]
    P --> B["Backbone: PointCNN<br/>점마다 256-d feature"]
    G["균일 3D grid<br/>해상도 0.03 (정규화 좌표)"] --> F["거리 기반 필터<br/>점에서 먼 노드 제거"]
    B --> MC["Monte Carlo ConvNet (RPN)<br/>표면 점 feature를 grid 노드로 전달<br/>노드마다 256-d"]
    F --> MC
    MC --> AN["노드마다 3D anchor k=2<br/>방향 없음 (axis-aligned)"]
    AN --> ROI["3D ROI align<br/>anchor 안 5³ 노드에<br/>triangular interpolation"]
    ROI --> DET["Detection branch<br/>anchor IoU 회귀 (MSE)"]
    ROI --> LOC["Localization branch<br/>중심·크기 offset 6개 회귀 (MSE)<br/>추론 시 2회 반복 적용"]
    DET --> POS["positive anchor 선택"]
    LOC --> POS
    POS --> CL["DBSCAN으로 box 군집화<br/>치아당 box 1개, outlier 제거"]
    POS --> CROP["box 안 점 3D crop"]
    B --> CROP
    CROP --> MASK["Mask branch<br/>X-Conv 3층, 점별 binary (CE)"]
    CL --> O["출력: 치아 instance별 점 마스크 + 3D box<br/>FDI 번호 변환은 범위 밖"]
    MASK --> O
```

추론 시 mask 생성과 DBSCAN 집계를 어떤 순서로 합치는지(군집 대표 box로 mask를 다시 뽑는지, 각 anchor의 mask를 합치는지)는 본문에 명확히 나와 있지 않다(**원문 미확인**). 위 그림은 Fig. 1, Fig. 6과 3.5.2절 서술을 합쳐 그린 것이다.

### 2.2 핵심 Figure 해설

#### Fig. 1 — Mask-MCNet 블록 다이어그램, 학습 모드 ([원문 보기, PDF p.5](https://research.tue.nl/files/174571754/1_s2.0_S0925231221001041_main.pdf#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 3D patch(n×3 또는 n×6) → Backbone Net → Monte Carlo ConvNet(RPN) → Triangular Interpolation → Detection / Localization Net, 그리고 3D Cropping → Mask generation Net으로 이어지는 전체 흐름 | 왼쪽 위 "Complete 3D grid → Distance-based Filtering → Non-uniform grid (anchor) domain"이 MCCNet의 출력 위치를 정한다. 텐서 크기(n×256, m×256, b×s³, b×1, b×6, b×n×2)가 화살표에 적혀 있다. Detection 출력 옆에 "≥ .3" 판정 마름모가 있다 | 2D Mask R-CNN의 3요소(backbone, RPN, 3개 head)를 점군으로 옮겼고, RPN 자리를 **MCCNet**이 차지한다. 표면에만 있는 점 정보를 치아 중심(빈 공간)까지 퍼뜨려야 box 중심·크기를 예측할 수 있다는 것이 설계 동기다. 참고로 본문은 학습 시 positive 기준을 IoU 0.4, negative를 0.2 미만으로 적었는데 그림의 0.3 판정이 추론 임계값인지는 설명이 없다 |

#### Fig. 2 — Monte Carlo convolution으로 점 feature를 grid 노드로 옮기기 ([원문 보기, PDF p.5](https://research.tue.nl/files/174571754/1_s2.0_S0925231221001041_main.pdf#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (왼쪽) 표면 S 위 점들의 feature를 학습 kernel g가 grid G의 노드 x로 모으는 과정, (오른쪽) 각 점 y_i의 밀도(PDF)를 kernel density estimation h로 추정 | 초록 구가 g의 구형 receptive field. 식 (2)에서 각 점 기여를 밀도 p(y_i\|x)로 나눠 점이 몰린 곳이 과대 반영되지 않게 한다 | 출력 위치가 입력 점 위에 있을 필요가 없고(노드에 바로 계산), 점 분포가 불균일해도 된다. 이 두 성질이 IOS(치아 경계에 점이 몰림)에 맞는다는 주장. Ablation에서는 g를 max-pooling으로 바꾼 변형과 비교한다(Table 5) |

#### Fig. 6 — 상세 구조, PointCNN backbone ([원문 보기, PDF p.8](https://research.tue.nl/files/174571754/1_s2.0_S0925231221001041_main.pdf#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Backbone(X-Conv 8층 + FC), RPN(Monte Carlo Conv 층 + 1×1 Conv + BN), Localization(FC 64-16-16-6), Detection(FC 64-16-16-1), Mask prediction(X-Conv 3층, 출력 2채널)의 층별 설정 | 노란 박스 = X-Conv(N, C, K, D), 파란 박스 = Monte Carlo Conv 층, 초록 = 1×1 Conv/FC. 각 branch 아래 빨간 점선 박스가 손실(CE, MSE) | head는 매우 작고(FC 16채널 수준) 무게는 backbone과 MCCNet에 있다. Mask head가 backbone feature를 그대로 받아 점 단위로 분류하므로 원 해상도 경계를 유지할 수 있다 |

#### Fig. 7 — DBSCAN으로 positive anchor 묶기 ([원문 보기, PDF p.8](https://research.tue.nl/files/174571754/1_s2.0_S0925231221001041_main.pdf#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 테스트 스캔 하나(왼쪽)와 모든 positive anchor 중심을 군집화해 치아마다 box 하나를 남긴 결과(오른쪽) | 색 = 군집(치아), 상자 = 최종 box, 점 = 각 anchor의 중심 | NMS 대신 DBSCAN을 써서 중심·크기가 튀는 false positive를 outlier로 버린다. 결국 "end-to-end"라고 하지만 추론에는 비학습 후처리(군집화, 반복 회귀)가 들어간다 |

#### Fig. 8 · Fig. 9 — 반복 회귀(recursive regression) ([원문 보기, PDF p.9](https://research.tue.nl/files/174571754/1_s2.0_S0925231221001041_main.pdf#page=9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 8: 입력 patch → grid와 positive 중심 → 1회차 변위 벡터 → 2회차 변위 벡터. Fig. 9: 반복 횟수에 따른 anchor 중심 추정 오차(정규화 좌표의 유클리드 거리) | 2회차에서 변위 벡터가 각 치아 중심으로 더 모인다 | 회귀를 같은 head로 다시 돌리는 단순한 negative feedback. 실제로는 2회만 돌렸고 "box 검출이 약간 좋아졌다"고만 서술 |

#### Fig. 10 — 정성 결과와 실패 사례 ([원문 보기, PDF p.10](https://research.tue.nl/files/174571754/1_s2.0_S0925231221001041_main.pdf#page=10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a–c) 정상 치열, (d–f) 치열 이상, (g) 스캔 아티팩트, (h–i) 데이터 결손, (j–l) 실패 사례 | 치아마다 다른 색 마스크와 색 상자(검출 box). 회색은 치은·나머지. (j–l)은 점선 원으로 오류 위치 표시 | 결손치·밀집·스캔 아티팩트가 있어도 치아별 box와 마스크가 대체로 맞다. 다만 결과가 대부분 "보기 좋은 사례" 위주다 |

**실패 사례**: Fig. 10 (j–l)에 실패가 세 장 있다. 그림으로 보면 (l)은 한 치아의 마스크(초록)가 인접 치은 쪽으로 번졌고, (j)·(k)는 점선 원 안 영역의 분할·검출 오류를 표시한다. 그러나 **본문은 실패 원인을 분석하지 않는다**(캡션에 "failure cases"라고만 적음). 데이터 결손(h–i), 스캔 아티팩트(g)는 성공 사례로 제시되었다. 사랑니·임플란트·브래킷·유치 같은 하위집단별 정량 분석은 없다.

#### Fig. 11 — grid 해상도의 영향 ([원문 보기, PDF p.12](https://research.tue.nl/files/174571754/1_s2.0_S0925231221001041_main.pdf#page=12))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| grid G 해상도(정규화 좌표 0.025–0.05)에 따른 (왼쪽) box 검출 mAP@0.25 / mAP@0.50, (오른쪽) mask mIoU / box mIoU | x축이 커질수록 grid가 성기다. 0.045를 넘으면 모든 지표가 급락하고, 0.05에서 mask mIoU가 0.5 아래로 떨어진다 | grid가 성기면 치아(특히 앞니)당 positive anchor 수가 모자라 DBSCAN 군집이 형성되지 않아 치아를 놓친다. 계산량과 타협해 0.03을 채택. **주의**: 그래프를 읽으면 0.03에서 mask mIoU가 약 0.91, mAP@0.50이 약 0.80인데 Table 1·3의 mIoU 0.98, mAP@0.5 0.94와 맞지 않는다(눈대중 판독이지만 차이가 크다). 캡션에도 "0.5 (mAP@.25)" 오타가 있다 |

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Dataset I, 5-fold CV, 치아 instance 분할 mIoU (Table 1):

```mermaid
xychart-beta
    title "Table 1 Dataset I mIoU (5-fold CV)"
    x-axis ["PointNet", "PointGrid", "MCCNet", "PointCNN", "PointCNN++", "MASC", "VoxelNet", "PointRCNN", "Mask-MCNet"]
    y-axis "mIoU" 0.7 --> 1.0
    bar [0.76, 0.80, 0.89, 0.88, 0.94, 0.93, 0.94, 0.97, 0.98]
```

같은 표의 실행 시간(초, NVIDIA Titan-X). 정확도와 속도의 trade-off가 뚜렷하다:

```mermaid
xychart-beta
    title "Table 1 실행 시간 (s)"
    x-axis ["PointNet", "PointGrid", "MCCNet", "PointCNN", "PointCNN++", "MASC", "VoxelNet", "PointRCNN", "Mask-MCNet"]
    y-axis "seconds" 0 --> 16
    bar [0.19, 0.88, 1.01, 0.66, 6.86, 1.31, 0.54, 0.23, 14.6]
```

### 3.2 핵심 수치 표

지표 정의(4.2절): mIoU = 모든 치아 instance의 평균 Jaccard index. mAP / mAR = 각 class를 one-versus-all binary 분할로 보고 precision·recall을 평균. box 검출은 3D IoU 0.25 / 0.5 기준 AP. 평가 방식 메모: semantic 분할 모델(PointNet 등)과 instance 모델을 같은 mIoU로 비교했는데, instance 예측을 어떤 class에 매칭했는지는 서술이 없다(**원문 미확인**). 거리 지표(HD, mm)는 없다.

Table 1 — Dataset I (5-fold CV):

| 방법 | 과제 | mIoU ↑ | mAP ↑ | mAR ↑ | 실행 시간 (s) ↓ | 비고 |
| --- | --- | --- | --- | --- | --- | --- |
| PointNet | semantic | 0.76 | 0.73 | 0.65 | 0.19 | |
| PointGrid | semantic | 0.80 | 0.75 | 0.70 | 0.88 | |
| MCCNet | semantic | 0.89 | 0.88 | 0.84 | 1.01 | |
| PointCNN | semantic | 0.88 | 0.87 | 0.83 | 0.66 | |
| PointCNN++ | semantic | 0.94 | 0.93 | 0.90 | 6.86 | 저자 선행 연구(MIDL 2019, 적대적 학습 + 비균일 재샘플링) |
| MASC | instance | 0.93 | 0.92 | 0.89 | 1.31 | |
| VoxelNet | instance | 0.94 | 0.94 | 0.91 | 0.54 | 원문 표에 ".91"로 표기 |
| PointRCNN | instance | 0.97 | 0.96 | 0.97 | 0.23 | 0.01 차이로 2위, 60배 이상 빠름 |
| **Mask-MCNet** | instance | **0.98** | **0.98** | **0.97** | 14.6 | 최고 정확도, 가장 느림 |

Table 2 — Dataset II(다른 스캐너, Dataset I로 학습한 모델 그대로 적용):

| 방법 | Mask mIoU | Mask mAP | Mask mAR | Box mIoU | Box mAP@0.25 | Box mAP@0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| MASC | 0.90 | 0.89 | 0.88 | 0.48 | 0.92 | 0.78 |
| VoxelNet | 0.92 | 0.92 | 0.88 | 0.50 | 0.90 | 0.80 |
| PointRCNN | 0.95 | 0.95 | 0.92 | 0.52 | 0.97 | 0.83 |
| **Mask-MCNet** | **0.97** | **0.96** | **0.94** | **0.53** | **0.99** | **0.84** |

box mIoU가 0.5 근처로 낮은 이유: 치아 box는 방향 없는 axis-aligned cube라 기울어진 치아에서 GT box와 겹침이 작아질 수밖에 없다(저자는 방향을 일부러 무시했다고 3.2.2절에 서술). 마스크 품질은 box 정확도와 크게 상관없다는 것이 저자의 입장.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 3–5, Dataset I (Mask mIoU / Mask mAP / Mask mAR / Box mIoU / Box mAP@0.25 / Box mAP@0.5):

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| Backbone PointCNN → PointNet (Table 3) | 0.98 / 0.98 / 0.97 / 0.64 / 1.0 / 0.94 → 0.97 / 0.97 / 0.94 / 0.65 / 1.0 / **0.72** | 마스크는 거의 그대로지만 엄격한 box 검출(mAP@0.5)이 크게 떨어진다. KNN 이웃을 쓰는 PointCNN이 지역 기하를 더 잘 잡는다 |
| 입력 보강 없음 vs mesh normal / PlanePCA normal / local covariance (Table 4) | 없음 0.97 / 0.97 / 0.96 / 0.62 / 1.0 / 0.93 → local covariance 0.98 / 0.98 / 0.97 / 0.65 / 1.0 / 0.95 (mesh normal은 0.98 / 0.98 / 0.97 / 0.64 / 1.0 / 0.94) | 이웃 기하를 넣으면 조금 좋아진다. PointCNN이 이미 KNN을 쓰므로 효과가 작다는 해석 |
| 결합 방식 MCCNet 학습 kernel → max-pooling (Table 5) | MLP Conv 0.98 / 0.98 / 0.97 / 0.71 / 1.0 / 0.95 → max-pooling 0.97 / 0.96 / 0.96 / 0.64 / 0.99 / 0.94 | 학습 kernel이 약간 낫다. box mIoU 차이(0.71 vs 0.64)가 가장 크다 |
| grid 해상도 0.025 → 0.05 (Fig. 11) | 0.045 이상에서 급락 | 0.03 채택(정확도와 계산량 타협) |
| 회귀 반복 1회 → 2회 (Fig. 9) | 중심 오차 감소(수치는 그래프만) | 2회 채택 |

**표 간 불일치 메모**: 기본 설정(PointCNN + MCCNet 학습 kernel)의 box mIoU가 Table 3에서는 0.64, Table 5에서는 0.71이다. Fig. 11의 0.03 지점 값도 Table 1·3과 다르다(2.2절 참조). 어떤 설정 차이 때문인지는 서술이 없다.

## 4. 방법 핵심

- **입력/출력**: 한 악궁의 point cloud(xyz, 선택적으로 normal → n×6). 평균 0·분산 1 정규화만 한다. 출력은 치아 instance별 점 마스크와 axis-aligned 3D box. 치아 번호는 출력하지 않는다.
- **백본**: PointCNN(X-Conv 8층, 점별 256-d feature). PointNet으로 바꾼 ablation 있음.
- **핵심 아이디어**:
  1. **MCCNet을 RPN으로 사용**: 표면 점 feature를 Monte Carlo convolution으로 균일 3D grid 노드(점에서 먼 노드는 거리 기준으로 제거)에 옮겨, 치아 속 빈 공간과 box 중심에도 feature가 생기게 한다.
  2. **3D anchor + 3D ROI align**: 노드마다 anchor k=2개(크기 [0.3, 0.3, 0.2], [0.15, 0.15, 0.2], 정규화 좌표, 방향 없음), anchor 안 5×5×5 노드에 triangular interpolation(가장 가까운 노드 3개의 거리 가중)으로 고정 길이 feature를 만든다.
  3. **patch 단위 원 해상도 처리 + DBSCAN 집계**: 다운샘플링·voxelization 없이 patch(치아 2–4개)를 처리하고, 겹치는 검출은 중심·크기 기준 DBSCAN으로 치아당 하나로 합친다. 회귀는 추론 시 2회 반복.
- **손실 함수**: L_total = L_det(anchor IoU 회귀, MSE, positive·negative 모두) + L_loc(offset 회귀, MSE, positive만) + L_mask(binary cross-entropy, positive만), 세 항 동일 가중.
- **학습 설정**: Adam, 1,000 epoch, batch 32(positive·negative anchor 반반), IoU 0.4 초과 positive / 0.2 미만 negative / 사이 값은 학습에서 제외. mask branch도 양 class를 같은 수로 샘플링. 추론 14.6 s/스캔(NVIDIA Titan-X). 느린 이유로 원 해상도 처리와 CPU 멀티스레드 triangular interpolation을 든다.
- **논문 내부 불일치**:
  - 3.2.2절은 anchor를 "4종(크기 2 × 비율 2)"이라고 쓰고, 3.5.1절은 "2종(k=2)"이라고 쓴다.
  - 결론은 "몇 초(a few seconds)"라고 쓰지만 Table 1은 14.6 s다.
  - 제목·초록은 "end-to-end"를 강조하지만 추론에는 DBSCAN과 반복 회귀 후처리가 있다.
  - Fig. 11 수치와 Table 1·3·5 수치가 어긋난다(위 참조).

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| IOS 치아 분할을 **instance 문제(검출 + 마스크)로 처음 정식화**한 딥러닝 연구(저자 주장). 이후 TSegNet·3DTeethSeg 계열의 "치아 중심/box를 먼저 찾고 치아별로 분할" 흐름의 출발점 | **데이터가 작다**: 60명 120 스캔으로 5-fold CV. 외부 검증 Dataset II도 24명. 공개 데이터·코드 없음 |
| 다운샘플링 없이 원 해상도로 처리해 치아 경계 곡률 정보를 유지 | 14.6 s/스캔으로 비교 모델 중 가장 느림(PointRCNN 0.23 s와 0.01 mIoU 차이) |
| 다른 스캐너(인상 스캔 D500 → 구강 스캐너 Trios Move)에서 mIoU 1%p만 하락 | 치아 번호(FDI)를 출력하지 않음. 번호 매기기는 "후처리 look-up"이라고만 하고 평가 없음 |
| box 검출·마스크를 분리 평가하고 backbone·입력·결합 방식·grid 해상도 ablation을 모두 보고 | box가 방향 없는 cube라 box mIoU가 0.5–0.7 수준. 기울어진 치아 위치 추정에는 부정확 |
| 논문이 CC BY-NC-ND 4.0 오픈 액세스 | 실패 사례 원인 분석 없음, 하위집단(사랑니·보철·브래킷) 분석 없음, 표 간·그림-표 간 수치 불일치. HD 같은 거리 지표 없음 |

**재현성**: 코드 ☐ (찾지 못함) · 가중치 ☐ · 데이터 ☐ (Promaton/TU/e 내부 데이터, 비공개). 논문 본문만 CC BY-NC-ND 4.0. 공동저자 다수가 Promaton 소속이라 상용화 관련 지식재산 제약이 있을 수 있음(논문에 특허 언급은 없음).

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - 모델·코드·데이터는 쓸 수 있는 것이 없다. 가져갈 것은 **설계 아이디어**다.
  - **"치아별 3D box + box 안 마스크" 출력 형식**은 로봇에 맞다. 로봇 경로 계획은 "몇 번 치아의 위치·크기·경계"를 원하므로, semantic 라벨보다 instance box·마스크가 바로 쓰기 좋다. 최근 공개 모델(3DTeethSeg'22 상위권, CrossTooth 등)을 쓸 때도 출력 후처리로 치아별 box와 중심을 함께 만들어 두는 것이 좋다.
  - **CBCT–IOS 정합**에서는 치아 instance 단위 대응점(치관 중심·box)이 초기 정합 후보가 된다. CBCT 쪽 ToothSeg처럼 치아별 instance가 있으면 같은 번호 치아끼리 짝을 지어 coarse 정합을 하고, 이후 표면 ICP로 정밀화하는 흐름을 생각할 수 있다. 다만 Mask-MCNet은 번호를 내지 않으므로 이 용도에는 번호까지 내는 후속 모델이 필요하다.
  - patch로 잘라 원 해상도를 유지하는 전략은, 치은 경계(마진)처럼 서브밀리미터 정밀도가 필요한 로봇 작업 영역에서 다운샘플링 기반 모델(TSegFormer는 10,000점)의 경계 오차를 줄이는 방법으로 참고할 만하다.
- **주의할 점**:
  - Dataset I은 **인상(impression)을 데스크톱 스캐너로 스캔**한 데이터다. 실제 구강 스캔(침·혀·볼 점막·움직임 아티팩트)과 다르다. 우리 로봇은 구강 스캐너 데이터를 쓸 가능성이 높으므로 Dataset II 결과(24명)만 참고할 수 있다.
  - 지표가 mIoU·mAP뿐이고 mm 단위 경계 오차가 없다. 로봇 안전 마진에는 경계 거리 오차를 직접 측정해야 한다.
  - 2019–2021년 연구로, 공개 벤치마크(Teeth3DS / 3DTeethSeg'22) 이전이다. 현재 기준 성능 비교는 공개 벤치마크 결과로 해야 한다.
- **다음 액션**:
  - [ ] 공개 벤치마크(Teeth3DS) 기반 최신 모델 출력에 "치아별 axis-aligned / oriented box + 중심점" 후처리를 붙여 로봇 경로 계획 입력 형식으로 정의 — 담당자 미정 — 기한 미정
  - [ ] CBCT(ToothSeg) 치아 instance와 IOS 치아 instance의 번호별 중심점으로 coarse 정합 → 표면 ICP 정밀화 프로토타입 검토 — 담당자 미정 — 기한 미정
  - [ ] 다운샘플링 기반 모델과 원 해상도 patch 처리 모델의 치은 경계 오차(mm)를 우리 IOS 몇 건에서 비교 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Xu et al. 2019 — 3D Tooth Segmentation and Labeling](../2018/2018_Xu_ToothSegLabeling.md) | 선행 연구: mesh 면 feature를 2D 이미지로 바꿔 CNN으로 분류하는 초기 딥러닝 IOS 분할 |
| [Lian et al. 2020 — MeshSegNet](../2020/2020_Lian_MeshSegNet.md) | 동시대 비교 대상: mesh cell semantic 분할(번호 class 직접 예측). Mask-MCNet은 instance 정식화로 대조 |
| [Cui et al. 2021 — TSegNet](../2020/2020_Cui_TSegNet.md) | 후속 흐름: 치아 중심점을 먼저 찾고 치아별로 분할하는 2단계 instance 방식. Mask-MCNet의 box 기반 검출과 같은 "detect-then-segment" 계열 |
| [Zhang et al. 2021 — TSGCNet](2021_Zhang_TSGCNet.md) | 동시대 semantic 분할 방법(좌표·normal two-stream GCN). 같은 해 출판 |
| [Ben-Hamadou et al. 2022 — Teeth3DS](../2022/2022_BenHamadou_Teeth3DS.md) | 이후 등장한 공개 IOS 데이터셋. Mask-MCNet의 비공개 데이터 한계를 해소 |
| [3DTeethSeg'22 Challenge (2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 공개 벤치마크에서 instance 분할·번호 부여를 함께 평가 |
| [Xiong et al. 2023 — TSegFormer](../2023/2023_Xiong_TSegFormer.md) | 대조: 다운샘플링(10,000점) + transformer semantic 분할. Mask-MCNet이 피하려 한 방식을 대규모 데이터로 밀어붙임 |
| [BATISNet (2025)](../2025/2025_BATISNet.md) | 후속: 치아 point cloud instance 분할 |
| [Jiang et al. 2020 — PointGroup](../2020/2020_Jiang_PointGroup.md) | 일반 3D instance 분할: box 없이 점 군집화로 instance를 찾는 bottom-up 방식. Mask-MCNet(top-down box 기반)과 대조 |
| [Schult et al. 2023 — Mask3D](../2023/2023_Schult_Mask3D.md) | 일반 3D instance 분할: box·anchor 없이 query 기반으로 마스크 직접 예측 |
| [ToothSeg (CBCT, 2025)](../../cbct/2025/2025_ToothSeg.md) | CBCT 치아 instance + FDI 번호. IOS instance와 결합하면 CBCT–IOS 치아 단위 정합의 대응점이 됨 |
| [STSR 2025 Challenge (CBCT 분할 + CBCT–IOS 정합)](../../cbct/2025/2025_STSRChallenge.md) | 응용 맥락: CBCT–IOS 정합 과제. 치아 instance 단위 대응점이 정합 초기값 후보가 될 수 있다 |
| [Cui et al. 2022 — Tooth & Alveolar Bone (CBCT)](../../cbct/2022/2022_Cui_ToothAlveolarBone.md) | CBCT 쪽 치아 instance 분할(치아 중심 검출 후 분할). 같은 detect-then-segment 사고방식 |
