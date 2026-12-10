# [SegDINO3D] SegDINO3D: 3D Instance Segmentation Empowered by Both Image-Level and Object-Level 2D Features

> **한 줄 요약**: 점군과 함께 찍힌 posed RGB-D 이미지에서 frozen 2D 검출 모델(DINO-X / Grounding DINO)의 image-level feature를 점마다 붙여 3D encoder로 문맥을 합치고(encoder), decoder에서는 3D box query가 2D 검출기의 object query를 거리 기반 mask로 골라 cross-attention하도록 해서, OneFormer3D baseline 대비 ScanNet200 val mAP 30.2 → 40.2(이전 최고 대비 +8.6), ScanNet200 hidden test mAP 34.6(+6.8)을 기록하고 학습 epoch를 432 → 88로 줄였다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Jinyuan Qu\*, Hongyang Li\* (공동 1저자) 외 6명 (Xingyu Chen, Shilong Liu, Yukai Shi, Tianhe Ren, Ruitao Jing, Lei Zhang†) · Tsinghua University, South China University of Technology, Zhongguancun Academy, Princeton University, International Digital Economy Academy(IDEA). 1·2저자는 IDEA Research 인턴 중 수행 |
| 학회/저널 · 연도 | **AAAI 2026** (AAAI-26). 공식 GitHub·arXiv 인용 정보 기준. 권·호·쪽(vol. 40, no. 11, pp. 8649–8658, DOI 10.1609/aaai.v40i11.37817)은 검색 색인 기준이며 AAAI OJS 페이지는 봇 차단으로 직접 확인하지 못했다(**원문 미확인**). arXiv v1 2025-09-19, v2 2025-11-28 |
| 링크 | [Paper (AAAI OJS)](https://ojs.aaai.org/index.php/AAAI/article/view/37817) · [arXiv 2509.16098](https://arxiv.org/abs/2509.16098) · [arXiv HTML v2](https://arxiv.org/html/2509.16098v2) · [arXiv PDF v2](https://arxiv.org/pdf/2509.16098v2) · [Code](https://github.com/IDEA-Research/SegDINO3D) (Apache-2.0) · [Project](https://idea-research.github.io/SegDINO3D/) · [사전 추출 DINO-X feature (Hugging Face)](https://huggingface.co/datasets/JinyuanQu/SegDINO3D) · Data: [ScanNet](http://www.scan-net.org/) |
| 태스크 | 3D 점군 instance segmentation (클래스 포함), 2D 이미지 feature 융합. 부산물로 axis-aligned 3D box도 예측 |
| 대상 구조 | 실내 장면 물체. ScanNetV2: instance 18 클래스(semantic 20). ScanNet200: instance 198 + semantic 2 클래스, 주석 빈도에 따라 head 66 / common 68 / tail 66 클래스 |
| 데이터 | ScanNetV2(train 1201 / val 312 / hidden test 100 장면, 점군 + RGB-D 이미지 + 카메라 내·외부 파라미터) · ScanNet200(같은 분할). S3DIS 등 다른 데이터셋 평가는 없음. voxel 2 cm |
| 핵심 지표 | ScanNet200 val: mAP 40.2 · mAP50 52.4 · mAP25 58.6, tail mAP 36.2 (Table 1, DINO-X판). ScanNet200 hidden test: mAP 34.6 · mAP50 45.4 · mAP25 51.1 (Table 1). ScanNetV2 val: mAP 64.0 · mAP50 81.5 · mAP25 88.9 (Table 2) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#3D-instance-segmentation` `#2D-3D-fusion` `#foundation-model` `#DINO-X` `#Grounding-DINO` `#DETR` `#box-query` `#query-based` `#ScanNet200` `#long-tail` `#OneFormer3D-baseline`

---

## 1. 3줄 요약

1. **문제** — 대부분의 3D instance 분할은 점군만 입력으로 쓰고, 점군을 재구성할 때 쓴 2D 이미지를 버린다. 2D feature를 점에 붙여 3D encoder에 넣는 방법(Locate3D류)은 3D 학습 데이터가 부족해 encoder를 지나면서 2D feature의 의미 판별력이 떨어진다. 그렇다고 decoder에서 2D feature map에 직접 cross-attention(BEVFormer식)하려면 장면당 수천 장의 이미지를 메모리에 올려야 한다.
2. **방법** — (a) **Encoder**: 점마다 카메라에 가장 가까운 가시 view k = 3개에서 2D feature를 샘플·평균(Nearest View Sampling)해 점군에 붙이고 3D sparse conv encoder로 전역 문맥을 합친다. (b) **Decoder**: 2D 검출기의 **object query**(장면당 최대 O = 2048개, 3D 중심 부여)를 2D 정보의 압축 표현으로 쓰고, 3D query가 근처 2D query만 보도록 거리 기반 attention mask를 건다(DACA-2D). (c) 3D query를 axis-aligned 3D box (x, y, z, l, w, h)로 만들고, 예측한 box 크기로 위치 attention을 비등방적으로 변조한다(BMCA-3D).
3. **결과** — ScanNet200 val mAP 40.2(이전 최고 Relation3D 31.6 대비 +8.6), hidden test 34.6(Mask3D 27.8 대비 +6.8). tail 클래스 mAP 36.2가 기존 방법의 common 클래스 성능(31.6)보다도 높다. ScanNetV2 val mAP 64.0(Relation3D 62.5 대비 +1.5, baseline OneFormer3D 59.3 대비 +4.7). 학습은 432 → 88 epoch로 약 5배 단축.

## 2. 그림으로 보는 논문

> arXiv HTML v2의 Figure anchor와 arXiv PDF v2 페이지 anchor로 링크했다. AAAI OJS PDF는 봇 차단으로 열지 못해 페이지 번호를 확인하지 못했다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    I["V장 posed RGB 이미지<br/>+ depth map + 카메라 K, T"] --> M2["frozen 2D DETR 계열 모델<br/>DINO-X 또는 Grounding DINO"]
    M2 --> X["2D image feature map"]
    M2 --> OQ["2D object queries<br/>고신뢰 객체만 유지"]
    X --> NVS["Nearest View Sampling<br/>점마다 가시 view 중<br/>카메라에 가장 가까운 k = 3개<br/>bilinear 샘플 후 평균"]
    P["점군 P"] --> CAT["점군 + F2D concat"]
    NVS --> CAT
    CAT --> ENC["3D encoder<br/>sparse conv U-Net, voxel 2 cm<br/>전역 문맥 융합"]
    ENC --> SP["superpoint 평균 pooling<br/>S3D"]
    OQ --> PRJ["2D mask 안 depth 역투영<br/>PAM medoid로 3D 중심<br/>FPS로 O = 2048개"]
    SP --> Q["3D object query 초기화<br/>content = superpoint feature<br/>position = box x,y,z,l,w,h<br/>학습 M개 무작위, 추론 전체"]
    Q --> B1["BMCA-3D<br/>box 크기로 위치 attention 변조<br/>superpoint에 mask cross-attention"]
    SP --> B1
    B1 --> B2["DACA-2D<br/>거리 기반 mask로 가까운<br/>2D object query에만 cross-attention"]
    PRJ --> B2
    B2 --> B3["self-attention + FFN"]
    B3 --> B4["box 잔차 회귀 + mask 갱신<br/>decoder L층 반복"]
    B4 --> OUT["instance mask + class + 3D box<br/>box에서 먼 mask 영역 제거"]
```

학습 손실은 L = λ1 · L_cls + L_bce + L_dice + λ2 · L_sem + λ3 · L_box(L1), λ1 = λ2 = λ3 = 0.5. 매칭 비용은 C_ik = −β1 · p(i, c_k) + C_mask + β2 · C_box(L1), β1 = β2 = 0.5이고, OneFormer3D의 disentangled matching을 그대로 쓴다. BMCA-3D의 위치 유사도는 축마다 PE(query 중심)·PE(superpoint 중심)에 (기준 크기 / 예측 box 크기) 비율을 곱해 더한 값이다(식 6–7).

### 2.2 핵심 Figure 해설

#### Fig. 1 — 2D feature 활용 방식 비교와 수렴 속도 ([원문 보기 arXiv](https://arxiv.org/html/2509.16098v2#S1.F1) · [PDF p.1](https://arxiv.org/pdf/2509.16098v2#page=1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 2D feature를 쓰는 여러 방식, (b) ScanNet200 val에서 epoch별 mAP 곡선 | (a) 검은 선 = 점군만(기존 대부분), 초록 점선 = 2D feature를 점에 매핑(OpenScene류), 노란 점선 = 매핑 후 3D encoder 통과(Locate3D류), 빨간 점선 = decoder가 2D에 직접 attention. (b) 주황 = 재현한 OneFormer3D, 빨강 = SegDINO3D | (b)에서 SegDINO3D는 **88 epoch에 39.8 mAP**, 재현 OneFormer3D는 **432 epoch에 29.3 mAP**. 강한 2D 사전지식이 3D 학습량을 크게 줄인다는 것이 핵심 메시지 |

#### Fig. 2 — 전체 구조, Nearest View Sampling, 2D object query 구성 ([원문 보기 arXiv](https://arxiv.org/html/2509.16098v2#S2.F2) · [PDF p.4](https://arxiv.org/pdf/2509.16098v2#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 전체 구조(기여 부분은 초록), (b) 점마다 가시 view와의 거리를 재서 top-k 가까운 view를 고르는 과정, (c) 2D object query에 3D 중심을 붙이는 과정 | (a) 왼쪽 2D Encoder/Decoder(눈송이 = frozen)에서 feature map X와 object query R이 나온다. X는 Nearest View Sampling으로 점군에, R은 decoder의 Distance-Aware CA-2D로 들어간다. 3D Encoder(불꽃 = 학습)는 2D feature + RGB가 붙은 점군을 처리. (c) 2D mask 안 픽셀을 depth로 역투영한 점들의 medoid를 3D 중심으로 쓰고, 오른쪽 초록 점이 장면 전체의 2D query 중심 분포 | **2D 정보를 두 번(encoder의 image-level, decoder의 object-level) 넣는 대칭 구조**가 핵심. 2D feature map을 decoder에 직접 넣지 않고 object query(장면당 2048개)로 압축해 메모리 문제를 피한다 |

#### Fig. 3 — baseline(OneFormer3D)과 정성 비교 ([원문 보기 arXiv](https://arxiv.org/html/2509.16098v2#A1.F3) · [PDF p.13](https://arxiv.org/pdf/2509.16098v2#page=13))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| ScanNet200 val 세 장면에서 OneFormer3D 공식 checkpoint와 SegDINO3D 예측 비교(신뢰도 0.5 초과만 표시) | **빨간 박스 = baseline이 놓친 instance, 파란 박스 = baseline이 잘못 분할한 instance, 초록 박스 = SegDINO3D가 추가로 찾은 instance** | (a) baseline은 책상·의자·라디에이터를 놓치고, 198개 instance 클래스에 없는 벽을 instance로 잘못 분할. (b) 창문 누락. (c) 벽의 그림·왼쪽 책장 누락, 벽·의자 오분할. 2D 의미 정보가 작은 물체·롱테일 클래스 검출을 살린다 |

#### Fig. 4 — box modulation의 효과 ([원문 보기 arXiv](https://arxiv.org/html/2509.16098v2#A1.F4) · [PDF p.14](https://arxiv.org/pdf/2509.16098v2#page=14))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 입력 RGB와 GT, (b) box modulation을 적용한 위치 유사도, (c) 적용하지 않은 위치 유사도. 위는 긴 라디에이터, 아래는 의자 query | 초록 점 = 현재 query 위치. 빨강 = superpoint와의 유사도 높음, 파랑 = 낮음. 초록 박스 = 유사도가 높은 영역 | modulation 없이는 위치 유사도가 **등방성(구형)**이라 물체 크기를 반영하지 못한다. modulation 후에는 **타원형**으로 물체 모양에 맞게 늘어난다(긴 라디에이터 → 길쭉한 attention) |

#### Fig. 5 — 예측 3D box와 3D instance mask ([원문 보기 arXiv](https://arxiv.org/html/2509.16098v2#A1.F5) · [PDF p.15](https://arxiv.org/pdf/2509.16098v2#page=15))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 장면별 instance mask와 대응 axis-aligned 3D box 예측 | 색 = instance, 선 = 예측 box | box 회귀가 보조 과제일 뿐 아니라 detection 출력으로도 쓸 수 있다. box 정확도 수치는 보고하지 않았다 |

**실패 사례**: 논문은 SegDINO3D 자체의 실패 사례를 보여 주지 않는다(Fig. 3은 baseline의 실패만 표시). 확인 가능한 약점은 다음과 같다. (1) Fig. 3(a)에서 SegDINO3D가 GT에 주석되지 않은 책상을 분할했는데, 실제로는 맞는 예측이어도 지표상 false positive가 된다. (2) hidden test의 tail 클래스 mAP는 22.9로 head(43.7)의 절반 수준이라 롱테일 문제가 해소된 것은 아니다(Table 1). (3) 2D 검출기에 의존하므로 2D 검출기가 놓치는 물체, depth 경계 잡음(본문 A.3: 물체 경계의 depth가 배경 값으로 튀는 문제)에 영향을 받는다. (4) in-the-wild 영상 재구성 점군에서의 강건성은 보충 자료 영상으로만 제시되고 정량 결과는 없다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

ScanNet200 validation, 전체 mAP (Table 1):

```mermaid
xychart-beta
    title "Table 1 ScanNet200 val mAP"
    x-axis ["OpenMask3D", "Open3DIS", "Mask3D", "MAFT", "OneFormer3D", "ODIN", "Relation3D", "Ours-GDINO", "Ours-DINO-X"]
    y-axis "mAP" 10 --> 45
    bar [15.4, 23.7, 27.4, 29.2, 30.2, 31.5, 31.6, 36.2, 40.2]
```

ScanNetV2 validation, mAP (Table 2):

```mermaid
xychart-beta
    title "Table 2 ScanNetV2 val mAP"
    x-axis ["SoftGroup", "TD3D", "ODIN", "Mask3D", "SPFormer", "OneFormer3D", "MAFT", "Spherical Mask", "Relation3D", "SegDINO3D"]
    y-axis "mAP" 40 --> 66
    bar [46.0, 47.3, 50.0, 55.2, 56.3, 59.3, 59.9, 62.3, 62.5, 64.0]
```

핵심 구성요소 누적 ablation, ScanNet200 val mAP (Table 3, DINO-X):

```mermaid
xychart-beta
    title "Table 3 ablation ScanNet200 val mAP"
    x-axis ["Baseline", "+Img", "+Obj", "+Img+Obj", "+Mod", "+box filter"]
    y-axis "mAP" 20 --> 42
    bar [26.8, 35.2, 33.0, 38.3, 39.8, 40.2]
```

### 3.2 핵심 수치 표

지표 정의: mAP = IoU 0.50–0.95(0.05 간격) 평균 AP, mAP50 / mAP25 = IoU 0.5 / 0.25에서의 AP. Head / Common / Tail = ScanNet200 클래스를 주석 빈도로 나눈 하위 집합.

Table 1 — ScanNet200 (mAP / mAP50 / mAP25, 하위 집합은 mAP만 발췌):

| 방법 | 분할 | mAP | mAP50 | mAP25 | Head mAP | Common mAP | Tail mAP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OpenMask3D (2023) | val | 15.4 | 19.9 | 23.1 | – | – | – |
| Mask3D (2023) | val | 27.4 | 37.0 | 42.3 | 40.3 | 22.4 | 18.2 |
| MAFT (2023) | val | 29.2 | 38.2 | 43.3 | – | – | – |
| Open-YOLO 3D (2024) | val | 24.7 | 31.7 | 36.2 | 27.8 | 24.3 | 21.6 |
| OneFormer3D (2024) | val | 30.2 | 40.9 | 44.6 | 42.0 | 27.0 | 20.1 |
| ODIN (2024) | val | 31.5 | 45.3 | 53.1 | 37.5 | 31.6 | 24.1 |
| Relation3D (2025) | val | 31.6 | 41.2 | 45.6 | – | – | – |
| Ours-Grounding DINO | val | 36.2 | 47.6 | 54.2 | 44.8 | 32.0 | 31.1 |
| **Ours-DINO-X** | val | **40.2** | **52.4** | **58.6** | **46.3** | **37.4** | **36.2** |
| Mask3D (2023) | test | 27.8 | 38.8 | 44.5 | 38.3 | 26.3 | 16.8 |
| TD3D (2024) | test | 21.1 | 32.0 | 37.9 | 33.2 | 17.7 | 10.3 |
| ODIN (2024) | test | 26.5 | 38.1 | 45.1 | 34.9 | 26.8 | 16.3 |
| **Ours-DINO-X** | test | **34.6** | **45.4** | **51.1** | **43.7** | **35.3** | **22.9** |

이 표의 OneFormer3D 값(30.2 / 40.9 / 44.6)은 OneFormer3D 논문 Table 4(30.6 / 40.8 / 45.4)가 아니라 공개 checkpoint 값(OneFormer3D GitHub README와 동일)이다. "+8.6"은 Relation3D(31.6) 대비, "+6.8"은 test의 Mask3D(27.8) 대비다. 검색 결과에 따르면 AAAI 판은 val 향상을 "+8.7"로 적었다고 하나 AAAI PDF를 열지 못해 **원문 미확인**.

Table 2 — ScanNetV2 val:

| 방법 | mAP | mAP50 | mAP25 | 비고 |
| --- | --- | --- | --- | --- |
| SoftGroup (2022) | 46.0 | 67.6 | 78.9 | |
| Mask3D (2023) | 55.2 | 73.7 | 83.5 | |
| SPFormer (2023) | 56.3 | 73.9 | 82.9 | |
| QueryFormer (2023) | 56.5 | 74.2 | 83.3 | |
| OneFormer3D (2024) | 59.3 | 78.1 | 86.4 | **baseline** |
| MAFT (2023) | 59.9 | 76.5 | – | |
| ODIN (2024) | 50.0 | 71.0 | 83.6 | RGB-D 2D/3D 통합 모델 |
| Spherical Mask (2024) | 62.3 | 79.9 | 88.2 | |
| Relation3D (2025) | 62.5 | 80.2 | 87.0 | 이전 최고 |
| **SegDINO3D (DINO-X)** | **64.0** | **81.5** | **88.9** | baseline 대비 +4.7, 이전 최고 대비 +1.5 |

ScanNetV2 향상폭이 ScanNet200보다 작은 이유를 저자는 "2D 표현의 판별력은 200 클래스처럼 세분화된 설정에서 특히 유리하기 때문"이라고 설명한다. ScanNetV2 hidden test 결과는 보고하지 않았다.

Table 8 (부록 A.1) — 추론 효율, ScanNet200 val, RTX 3090:

| 항목 | Baseline (OneFormer3D) | SegDINO3D |
| --- | --- | --- |
| 장면당 추론 시간 (ms) | 310 | 350 |
| GPU 메모리 최대 예약 (GB) | 15.0 | 15.5 |

단 이 시간은 **2D feature 준비를 뺀 값**이다. DINO-X로 장면 이미지 feature를 뽑는 데(프레임 5장 간격 샘플) 원해상도(폭 1536)에서 장면당 평균 94.3 s, 폭 768에서 22.3 s(성능 −0.5 mAP)가 걸린다. Nearest View Sampling은 장면당 0.8 ms.

### 3.3 Ablation — 무엇이 효과가 있었나

모두 ScanNet200 val. Table 3은 DINO-X 기준(Grounding DINO 기준 Table 11도 경향 동일: 27.7 → 33.4 / 31.1 → 34.6 → 36.0 → 36.2).

| 제거·변경한 구성요소 | 성능 변화 (mAP) | 해석 |
| --- | --- | --- |
| Baseline (2D 없음, modulation 없음) | 26.8 | 출발점(Table 3 row 1) |
| + image-level feature (encoder) | 35.2 (**+8.4**) | 단일 구성요소 중 효과가 가장 큼 |
| + object-level feature (decoder)만 | 33.0 (+6.2) | 2D object query만으로도 큰 효과 |
| image + object 둘 다 | 38.3 (+3.1 vs row 2) | 두 수준이 상보적 |
| + box-modulated cross-attention | 39.8 (+1.5) | box 크기로 위치 attention 변조 |
| + 예측 box로 먼 mask 제거 | 40.2 (+0.4) | 추가 비용이 거의 없는 후처리 |
| 3D encoder 문맥 융합 대신 MLP 융합 (Table 4) | 39.8 → 35.9 (**−3.9**) | 2D feature를 붙인 뒤 전역 3D 문맥 융합이 필요 |
| nearest → farthest view 샘플링 (Table 5) | 39.8 → 36.2 (−3.6) | 카메라에 가까운 view일수록 정보가 많다 |
| distance-aware mask 제거 (Table 6) | 39.8 → 36.3 (−3.5) | 모든 2D query를 보게 하면 혼동이 생긴다 |
| box query 단계별 (Table 7) | 중심 PE 38.1 → + box 회귀 37.8 → + box modulation 39.8 | 중심 위치 임베딩·box 회귀만으로는 효과가 없고 **크기로 attention을 변조해야** +1.5 |
| 2D object query 대신 2D feature map을 점에 매핑해 decoder에 넣기 (Table 9) | 39.8 → 35.7 (−4.1) | object query라는 압축 표현이 더 효과적 |
| 학습 때 2D object query 70% dropout 제거 (Table 10) | 39.8 → 39.2 (−0.6) | dropout은 작은 augmentation 효과 |

## 4. 방법 핵심

- **입력/출력**: 장면 점군 + V장의 posed RGB 이미지 + depth map + 카메라 내·외부 파라미터 → 클래스가 붙은 instance mask(superpoint 단위)와 axis-aligned 3D box.
- **백본**: 2D는 **frozen** DETR 계열 검출기(DINO-X 또는 Grounding DINO, Grounding DINO판은 SAM과 함께 feature를 추출하는 공개 스크립트 제공). 3D encoder는 sparse conv U-Net(MinkowskiEngine 계열, voxel 2 cm). decoder·학습 설정은 OneFormer3D를 baseline으로 거의 그대로 따른다(disentangled matching, query를 superpoint feature로 초기화).
- **핵심 아이디어**:
  1. **Nearest View Sampling**: 점을 각 view에 투영해 depth map과 비교한 가시성 검사를 하고, 카메라 중심과의 거리가 가장 가까운 k = 3개 view에서 feature를 bilinear 샘플해 평균. 이후 3D encoder로 전역 문맥 융합.
  2. **2D object query를 decoder 메모리로 사용(DACA-2D)**: 고신뢰 2D 객체만 남기고, 2D mask 안 depth를 역투영한 점들의 PAM medoid(이상치에 강함)를 3D 중심으로 둔 뒤 FPS로 2048개로 줄인다. 3D query ↔ 2D query 거리 mask는 "2D 객체 ↔ superpoint 거리(τ_dist)" 관계를 먼저 만들고, 현재 예측 mask로 superpoint ↔ 3D query 대응을 이어 간접적으로 구한다. 2D 객체는 부분 관측이라 중심이 실제 3D 물체 중심과 어긋나기 때문이다.
  3. **3D box query + box-modulated cross-attention(BMCA-3D)**: query 위치 부분을 (x, y, z, l, w, h)로 두고(초기 크기 0.5 고정, 중심 = 해당 superpoint 중심), 층마다 잔차 회귀. 사인 위치 인코딩(T = 20)의 유사도를 축별로 예측 box 크기 대비 기준 크기의 비율로 변조해 attention을 물체 모양에 맞춘다(DAB-DETR의 2D 아이디어를 3D로).
- **손실 함수**: OneFormer3D와 같은 L_cls(CE), L_bce + L_dice(superpoint mask), L_sem(BCE)에 box L1 손실 L_box 추가. 가중치 0.5. 매칭 비용에도 box L1(β2 = 0.5) 추가.
- **학습 설정**: AdamW, lr 1e-4, weight decay 0.05, batch 4, poly scheduler(0.9). augmentation = 수평 flip, z축 회전, elastic distortion, random scaling. **88 epoch**(DINO-X판, baseline 432 epoch), Grounding DINO판은 108 epoch. 학습·추론 모두 **RTX 3090 한 장**으로 가능하다고 서술. 학습 효율을 위해 2D feature와 2D object query는 미리 계산해 디스크에 저장. 학습 때 2D object query 70%를 무작위로 버린다.
- **사전학습 백본(GitHub README)**: ScanNet200 학습은 Mask3D checkpoint, ScanNet 학습은 SSTNet checkpoint에서 3D 백본을 초기화.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 2D 사전지식을 encoder(image-level)와 decoder(object-level) **두 번** 넣는 설계가 ablation으로 각각 검증됨(+8.4, +6.2, 합쳐서 +11.5) | **posed RGB-D 이미지와 카메라 파라미터가 반드시 필요**하다. 점군·메쉬만 있는 데이터에는 그대로 쓸 수 없다 |
| ScanNet200 롱테일에서 특히 큰 향상(tail val mAP 20.1 → 36.2 vs OneFormer3D). 3D 라벨이 적은 클래스를 2D가 메워 준다 | 최고 성능판은 **DINO-X**에 의존. DINO-X는 API로 제공되는 모델이라 로컬에서 feature를 직접 뽑으려면 API를 써야 한다(공개 저장소는 미리 뽑은 feature만 제공) |
| 2D feature map 대신 object query로 압축해 장면당 수천 장 이미지 문제를 메모리 효율적으로 해결. 추론 오버헤드 +40 ms, +0.5 GB | 2D feature 추출 비용이 장면당 22–94 s(오프라인 전제). 실시간 용도에는 부적합 |
| 학습 epoch 432 → 88로 약 5배 단축, RTX 3090 한 장으로 학습 가능 | 평가 데이터가 ScanNet 계열 실내 장면뿐(S3DIS 등 미평가). ScanNetV2 hidden test 결과 없음 |
| 코드·checkpoint·사전 추출 2D feature 공개, 코드 Apache-2.0 | SegDINO3D 자신의 실패 사례 분석이 없다. box 정확도 지표도 없다 |
| box-modulated attention이 물체 크기에 맞게 attention 모양을 바꾸는 것을 시각적으로 확인(Fig. 4) | axis-aligned box만 쓴다. 회전된·곡선을 따라 놓인 길쭉한 물체에서는 box가 모양을 잘 대표하지 못할 수 있다(논문에서 다루지 않음) |

**재현성**: 코드 ☑ (Apache-2.0) · 가중치 ☑ (ScanNet val, ScanNet200 val checkpoint, Google Drive. 별도 가중치 라이선스 표기는 원문 미확인) · 데이터 ◐ (ScanNet 공개, 이용약관 별도. DINO-X 2D feature는 Hugging Face에 공개, 데이터 카드 메타데이터상 license "other"/이름 apache-2.0). README에 OneFormer3D(CC BY-NC 4.0) 등을 감사 대상으로 적고 있어, OneFormer3D 유래 코드가 포함되었는지는 상업 이용 전 확인이 필요하다.

## 6. 우리 프로젝트에 주는 시사점

IOS 치아 분할 관점에서 SegDINO3D의 질문은 "3D 라벨이 적을 때 2D foundation model의 지식을 어떻게 3D instance 분할로 옮기나"다. IOS 공개 라벨 데이터는 수천 건 규모로 작고, 치아는 개수가 정해진(악궁당 최대 16개) 순서 있는 물체가 촘촘히 붙은 구조라는 점이 실내 장면과 다르다.

- **바로 쓸 수 있는 것**:
  - **다시점 렌더링으로 "posed RGB-D"를 만들어 내기**: IOS 내보내기 파일은 보통 메쉬(STL/PLY/OBJ)뿐이라 SegDINO3D 입력 조건을 그대로 충족하지 못한다. 하지만 3DTeethSAM처럼 메쉬를 여러 시점에서 렌더링하면 **정확한 카메라 파라미터와 잡음 없는 depth(z-buffer)**를 공짜로 얻는다. 그러면 Nearest View Sampling(가시성 검사 + top-k view)과 2D 객체 역투영이 실내 장면보다 오히려 깔끔해지고, depth 경계 잡음 때문에 도입한 PAM medoid도 덜 중요해진다.
  - **image-level + object-level 두 경로 구조**: 렌더링된 교합면·협측 view에서 2D 치아 검출기(DETR 계열이면 object query가 나온다)를 돌려 (a) 픽셀 feature는 메쉬 정점에 붙여 3D encoder로 문맥 융합하고, (b) 치아 단위 object query는 decoder의 메모리로 쓴다. 3DTeethSAM이 2D 분할 결과(마스크)를 3D로 올리는 방식이라면, SegDINO3D는 **2D 중간 feature와 query까지 3D 학습에 넣는** 방식이라는 점이 다르다.
  - **Box query = 치아 크기 사전지식**: 치아는 유형별로 크기·종횡비가 뚜렷하다(앞니는 근원심 폭이 좁고, 어금니는 넓다). box 크기로 attention 모양을 바꾸는 BMCA-3D는 "옆 치아로 attention이 새는" 문제를 줄이는 데 직접 맞는다. Table 7에서 box 회귀만으로는 효과가 없고 modulation까지 해야 +1.5였다는 점도 참고.
  - **Distance-aware mask = 인접 치아 혼동 억제**: 3D query가 공간적으로 가까운 2D query만 보게 하는 장치는 촘촘히 붙은 치아에서 필수다. 다만 τ_dist를 실내 장면 스케일이 아니라 mm 스케일로 새로 잡아야 하고, 접촉면 근처에서는 이웃 치아 2D query도 범위 안에 들어오므로 효과를 우리 데이터로 확인해야 한다.
  - **빠른 수렴·롱테일 개선**: 강한 2D 사전지식이 3D 학습 epoch를 1/5로 줄이고 tail 클래스를 크게 올렸다. IOS의 드문 경우(사랑니, 유치·영구치 혼합, 과잉치, 보철·임플란트 크라운)도 일종의 tail 클래스라, 2D 사전지식이 도움이 될 가능성이 있다(우리 데이터로 검증할 가설).
  - **OneFormer3D 계열과 호환**: decoder·매칭이 OneFormer3D 기반이므로, OneFormer3D식 panoptic 정식화(잇몸 = stuff, 치아 = thing)에 SegDINO3D의 2D 융합 모듈을 얹는 조합이 자연스럽다.
- **주의할 점**:
  - **2D 모델의 도메인 갭**: DINO-X / Grounding DINO는 자연 이미지로 학습된 범용 검출기다. 색·질감이 없는 렌더링 메쉬 이미지에서 "tooth" 단위 검출이 잘 될지, FDI 번호까지 구분할지는 보장되지 않는다. 렌더링 IOS view로 2D 치아 검출기를 따로 fine-tune해야 할 가능성이 높다.
  - **라이선스·운영**: 코드는 Apache-2.0으로 상업 이용이 허용되는 라이선스지만, (1) 최고 성능판은 DINO-X API 의존이라 **환자 데이터를 외부 API로 보내야** 하고 API 이용약관(상업 조건)은 원문 미확인, (2) 공개 checkpoint는 ScanNet(비상업 연구용 약관)으로 학습되었고 3D 백본은 Mask3D·SSTNet checkpoint에서 초기화, (3) baseline인 OneFormer3D 코드는 CC BY-NC 4.0이다. 제품에는 Grounding DINO(Apache-2.0)판 경로 또는 자체 2D 검출기 + IOS 데이터로 처음부터 학습한 가중치를 쓰는 편이 안전하다. 법무 확인 필요.
  - **축 정렬 box의 한계**: 치아는 곡선 악궁을 따라 회전된 채 놓여 있어 스캔 좌표계의 axis-aligned box는 송곳니·소구치 부근에서 모양을 잘 대표하지 못한다. 악궁 좌표계로 정규화하거나 oriented box로 바꾸는 확장을 검토해야 한다(논문에 없는 우리 쪽 가설).
  - **비용**: 2D feature 준비가 장면당 수십 초(오프라인 전제). 로봇 수술 중 실시간 갱신이 아니라 **수술 전 계획 단계** 처리로 보는 것이 맞다.
- **다음 액션**:
  - [ ] Teeth3DS 메쉬를 교합면·협측·설측 등 다시점으로 렌더링(RGB 대신 음영/법선 이미지 + depth + 카메라 파라미터)하는 파이프라인 구성 — 담당자 미정 — 기한 미정
  - [ ] 렌더링 view에서 Grounding DINO(Apache-2.0)로 "tooth" 프롬프트 zero-shot 검출 품질 확인 → 부족하면 2D 치아 검출기 fine-tune — 담당자 미정 — 기한 미정
  - [ ] OneFormer3D식 IOS baseline에 (a) image-level feature만, (b) object-level query만, (c) 둘 다를 붙여 Table 3식 ablation을 IOS에서 재현 — 담당자 미정 — 기한 미정
  - [ ] 3DTeethSAM(2D 마스크를 3D로 올리기)과 SegDINO3D식(2D feature·query를 3D 학습에 융합) 비교 설계 — 담당자 미정 — 기한 미정
  - [ ] DINO-X API 이용약관·SegDINO3D 코드의 OneFormer3D 유래 여부 법무 검토 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [OneFormer3D (Kolodiazhnyi et al., CVPR 2024)](../2024/2024_Kolodiazhnyi_OneFormer3D.md) | **baseline**: decoder 구조·disentangled matching·query 초기화·손실·학습 설정을 그대로 물려받음. ScanNet200 val mAP 30.2 → 40.2 |
| [Mask3D (Schult et al., ICRA 2023)](../2023/2023_Schult_Mask3D.md) | 비교 대상: query 기반 3D instance 분할. ScanNet200 val 27.4 / test 27.8 mAP. ScanNet200 학습 시 3D 백본 초기화에 Mask3D checkpoint 사용 |
| [SoftGroup (Vu et al., CVPR 2022)](../2022/2022_Vu_SoftGroup.md) | 비교 대상: grouping 기반. ScanNetV2 val mAP 46.0 |
| [PointGroup (Jiang et al., CVPR 2020)](../2020/2020_Jiang_PointGroup.md) | 선행 연구: grouping 기반 3D instance 분할의 출발점(본문 관련 연구에서 인용) |
| [3DTeethSAM (Lu et al., 2025)](../2026/2026_Lu_3DTeethSAM.md) | IOS 쪽 대응 관계: IOS를 다시점 렌더링해 2D foundation model을 쓰는 방식. SegDINO3D식 feature·query 융합을 IOS에 옮길 때 렌더링 파이프라인의 참고 대상 |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../2022/2022_BenHamadou_Teeth3DS.md) | 적용 대상 데이터: 렌더링 기반 2D–3D 융합을 시험할 공개 IOS 데이터셋 |
| [3DTeethSeg22 Challenge (Ben-Hamadou et al., 2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 적용 대상 벤치마크: IOS 치아 분할·번호 부여 평가 |
| [TSegFormer (Xiong et al., 2023)](../2023/2023_Xiong_TSegFormer.md) | 대조: IOS 순수 3D transformer 분할. 2D 사전지식 없이 3D만 쓰는 계열 |
| [MeshSegNet (Lian et al., 2020)](../2020/2020_Lian_MeshSegNet.md) | 대조: IOS 메쉬 semantic 분할(3D 전용) |
| [TSGCNet (Zhang et al., 2021)](../2021/2021_Zhang_TSGCNet.md) | 대조: IOS graph conv semantic 분할(3D 전용) |
| [TSegNet (Cui et al., 2021)](../2020/2020_Cui_TSegNet.md) | 대조: IOS 치아 중심 검출 후 분할하는 2단계 instance 방식 |
| [Mask-MCNet (Zanjani et al., 2021)](../2021/2021_Zanjani_MaskMCNet.md) | 대조: IOS proposal 기반 instance 분할 |
| [Xu et al. 2019 — Tooth Segmentation & Labeling](../2018/2018_Xu_ToothSegLabeling.md) | 선행 연구: IOS 치아 분할·라벨링 초기 딥러닝 방법 |
| [CrossTooth (2025)](../2025/2025_CrossTooth.md) | 관련 연구: IOS 치아 분할 최신 연구(상세는 해당 리뷰 참고) |
| [BATISNet (2025)](../2025/2025_BATISNet.md) | 관련 연구: IOS 치아 instance 분할(상세는 해당 리뷰 참고) |
| [TSegAgent (2026)](../2026/2026_TSegAgent.md) | 관련 연구: IOS 치아 분할 최신 연구(상세는 해당 리뷰 참고) |
