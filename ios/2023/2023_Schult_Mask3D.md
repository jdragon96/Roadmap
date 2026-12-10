# [Mask3D] Mask3D: Mask Transformer for 3D Semantic Instance Segmentation

> **한 줄 요약**: 중심 투표(offset voting)와 손으로 튜닝한 군집화를 모두 버리고, Mask2Former식 Transformer decoder가 instance query 100개를 sparse conv backbone의 다중 스케일 feature에 반복 cross-attention시켜 query와 점 feature의 내적으로 instance 마스크를 바로 예측하는 방식으로, ScanNet v2 test mAP 56.6(SoftGroup 50.4 대비 +6.2)과 ScanNet200·S3DIS·STPLS3D 최고 성능을 낸 첫 Transformer 기반 3D instance 분할 방법.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Jonas Schult, Francis Engelmann, Alexander Hermans, Or Litany, Siyu Tang, Bastian Leibe (총 6명) · RWTH Aachen University, ETH Zürich, ETH AI Center, NVIDIA |
| 학회/저널 · 연도 | ICRA 2023 (2023 IEEE International Conference on Robotics and Automation), pp. 8216–8223, DOI 10.1109/ICRA48891.2023.10160590 (Crossref 확인). arXiv v1 2022-10, v2(2023-04-12)가 camera-ready. 보충자료(Fig. 5–7, Table V–VII)는 arXiv 판에 포함 |
| 링크 | [Paper (DOI)](https://doi.org/10.1109/ICRA48891.2023.10160590) · [arXiv 2210.03105](https://arxiv.org/abs/2210.03105) · [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/2210.03105) · [Project](https://jonasschult.github.io/Mask3D/) · [Code](https://github.com/JonasSchult/Mask3D) (MIT) · Data: [ScanNet](http://www.scan-net.org/), [ScanNet200 benchmark](https://kaldir.vc.in.tum.de/scannet_benchmark/scannet200_semantic_instance_3d), [S3DIS](http://buildingparser.stanford.edu/dataset.html), [STPLS3D (arXiv 2203.09065)](https://arxiv.org/abs/2203.09065) |
| 태스크 | 3D 포인트 클라우드 semantic instance segmentation (instance마다 이진 마스크 + 클래스) |
| 대상 구조 | 실내 장면 물체(ScanNet v2 18개 클래스, ScanNet200 200개 클래스 head/common/tail, S3DIS 13개 클래스)와 합성 항공 도시 장면 물체(STPLS3D 14개 클래스) |
| 데이터 | ScanNet v2: train 1,202 / val 312 / hidden test 100 (논문 표기) · ScanNet200: ScanNet과 같은 분할 · S3DIS: 3개 건물 6개 area 272 scan(Area 5, 6-fold CV) · STPLS3D: 합성 도시 25개 장면 약 6 km² · 모두 공개. ScanNet voxel 2 cm |
| 핵심 지표 | ScanNet v2 test mAP/mAP50 56.6/78.0, val 55.2/73.7 (Table I) · S3DIS Area 5 AP 56.6(ScanNet 사전학습 시 57.8), 6-fold AP 64.5 (Table II) · ScanNet200 head/common/tail AP 38.3/26.3/16.8 · STPLS3D mAP 57.3 (Table III) · 339 ms/scan (TITAN X, 후처리 제외) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#3D-instance-segmentation` `#point-cloud` `#transformer` `#mask-transformer` `#instance-query` `#Hungarian-matching` `#Mask2Former` `#MinkowskiEngine` `#ScanNet` `#ScanNet200` `#S3DIS` `#STPLS3D`

---

## 1. 3줄 요약

1. **문제** — 당시 SOTA(PointGroup, HAIS, SoftGroup, 3D-MPA 등)는 거의 다 "중심 투표 + 기하 군집화"였다. 중심·box·occupancy 같은 손으로 고른 기하 속성을 예측하고, dual-set grouping·proposal 집계 같은 휴리스틱으로 묶으며, 마스크를 직접 학습하지 않고 투표에 대한 대리 손실(proxy loss)로 학습한다.
2. **방법** — 각 instance를 query 하나로 표현한다. Transformer decoder가 query를 backbone의 다중 스케일 voxel feature에 (masked) cross-attention하고 query끼리 self-attention하며 12단계 정제한다. 마스크 = sigmoid(점 feature · query 임베딩) > 0.5. 학습은 Hungarian matching으로 예측–GT 마스크를 1:1 대응시킨 뒤 Dice + BCE 마스크 손실과 클래스 CE로 직접 최적화한다.
3. **결과** — ScanNet v2 test mAP **56.6**(SoftGroup 50.4 대비 +6.2), S3DIS 6-fold AP 64.5(+10.1), STPLS3D mAP 57.3, ScanNet200에서도 큰 폭 1위. 추론 339 ms로 HAIS와 같고 SoftGroup(345 ms)보다 빠르다.

## 2. 그림으로 보는 논문

> 그림 링크는 ar5iv HTML의 figure anchor와 arXiv v2 PDF 페이지(`#page=N`)를 함께 걸었다. ICRA 판(8쪽)에는 보충자료 그림·표가 없을 수 있어 arXiv 판 기준으로 정리했다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력 포인트 클라우드<br/>N x 6, xyz + RGB"] --> V["Voxelize<br/>ScanNet 2 cm<br/>voxel 색 = 평균 RGB"]
    V --> B["Sparse conv U-Net<br/>Minkowski Res16UNet34C"]
    B --> F0["최고 해상도 feature F0<br/>마스크 계산용"]
    B --> FR["다중 스케일 feature F1..F4<br/>각각 128차원으로 선형 투영"]
    Q0["instance query K = 100<br/>FPS로 뽑은 점 위치 + Fourier 위치 인코딩<br/>feature는 0으로 시작"] --> D["Transformer decoder 1층<br/>masked cross-attention to Fr<br/>query 간 self-attention, FFN"]
    FR --> D
    D --> MM["Mask module<br/>클래스: linear, C + 1<br/>마스크: sigmoid of F0 dot MLP(query)"]
    F0 --> MM
    MM -->|"중간 마스크를 다음 층의 attention mask로<br/>coarse to fine 4개 스케일 x 3회 = 12단계, 가중치 공유"| D
    MM --> OUT["최종 instance<br/>마스크 > 0.5, 클래스 확률 x 평균 마스크 확률 = 신뢰도"]
    OUT --> DB["선택적 후처리: DBSCAN<br/>떨어진 두 물체가 한 마스크면 분리"]
```

학습 시 Hungarian matching 비용 = 2.0 × Dice + 5.0 × BCE + 2.0 × CE(클래스), 매칭 안 된 query는 no-object 클래스로 학습(가중치 0.1). 손실은 12개 중간 출력 모두에 붙는다(deep supervision). NMS가 없다. 중복은 query 간 self-attention이 막는다.

### 2.2 핵심 Figure 해설

#### Fig. 1 — Mask3D 개념 ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.03105#S1.F1) · [arXiv PDF p.1](https://arxiv.org/pdf/2210.03105v2#page=1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 입력 3D 장면 → instance heatmap → 3D semantic instance | 가운데 그림은 query 하나와 모든 점 사이의 유사도(heatmap) | "투표하고 묶기"가 아니라 "query마다 전체 점에 대한 heatmap을 그리고 임계값으로 자르기"라는 발상 전환을 한 장으로 보여준다 |

#### Fig. 2 — 모델 구조 (단순화) ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.03105#S2.F2) · [arXiv PDF p.3](https://arxiv.org/pdf/2210.03105v2#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| feature backbone, Transformer decoder(query refinement), mask module의 연결. 층 수를 줄인 단순화 그림 | 아래쪽 backbone decoder의 각 해상도 feature가 위쪽 query refinement 층으로 들어가고, 각 층 뒤 mask module이 클래스와 heatmap을 내며, 0.5 임계값과 해상도 조정 후 다음 층의 attention mask가 된다 | 구조가 Mask2Former를 3D sparse voxel로 옮긴 것이다. 3D 전용 부품은 backbone(MinkowskiEngine)과 FPS 기반 non-parametric query, 그리고 메모리를 줄이는 sampled cross-attention 정도다 |

#### Fig. 5 — 전체 모델 (보충자료) ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.03105#S1.F5) · [arXiv PDF p.9](https://arxiv.org/pdf/2210.03105v2#page=9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| backbone 5개 스케일(채널 96, 96, 128, 256, 256)과 모든 query 정제 층을 다 그린 구조 | Fig. 2의 생략 없는 판 | 실제 설정 확인용. decoder 입력은 128차원, 8-head attention, FFN 1024차원, dropout 없음 |

#### Fig. 3 — query 수와 decoder 층 수 ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.03105#S4.F3) · [arXiv PDF p.6](https://arxiv.org/pdf/2210.03105v2#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 왼쪽: K = 100, 200으로 학습한 모델을 추론 때 query 수를 바꿔 평가한 mAP. 오른쪽: decoder 층별 마스크 품질 (ScanNet val, 5 cm) | 가로축 = 추론 query 수 / decoder 층, 세로축 = mAP | 학습 K를 100 → 200으로 늘리면 약간 상승(메모리 비용). 추론 때 더 적게 쓰면 성능 하락 대신 빠름, 더 많이 쓰면 보통 1 mAP 미만 상승. 마스크 품질은 4층까지 빠르게 오르고 이후 완만. 그래프의 개별 수치는 본문에 없음(원문 미확인) |

#### Fig. 4 — ScanNet 정성 결과와 실패 사례 ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.03105#S4.F4) · [arXiv PDF p.6](https://arxiv.org/pdf/2210.03105v2#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 예측 instance 마스크와 예측 semantic의 짝. 왼쪽 아래는 실패 사례(창문 두 개가 한 instance)의 heatmap과, PCA로 3D 투영해 RGB로 그린 점 feature | instance별 색 / 클래스별 색. heatmap은 query와의 유사도 | 어수선함·스캔 아티팩트·비슷한 물체 다수에도 강건하다. 다만 attention이 장면 전체를 볼 수 있어서, **멀리 떨어져 있어도 생김새·semantic이 비슷한 두 물체가 한 instance로 합쳐지는** 체계적 오류가 있다 |

#### Fig. 6 — SoftGroup과 정성 비교 (보충자료) ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.03105#S1.F6) · [arXiv PDF p.11](https://arxiv.org/pdf/2210.03105v2#page=11))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 위: 큰 U자형 테이블 하나. 아래: 나란히 놓인 의자 8개. SoftGroup의 중심 투표(빨강)·예측과 Mask3D 예측 비교 | (b) SoftGroup 중심 투표, (c) SoftGroup 결과, (e) Mask3D 결과 | SoftGroup은 비볼록 대형 물체의 중심을 못 맞혀 테이블을 두 조각으로 나누고, 붙은 의자들은 한 덩어리로 묶었다가 정제 단계에서 통째로 버려 8개를 모두 놓친다. Mask3D는 중심 가정이 없어 둘 다 대부분 맞힌다. **촘촘히 붙은 같은 클래스 instance**에서 투표 방식의 약점을 보여주는 가장 중요한 그림 |

#### Fig. 7 — DBSCAN 후처리 분석 (보충자료) ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2210.03105#S1.F7) · [arXiv PDF p.12](https://arxiv.org/pdf/2210.03105v2#page=12))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) RGB 점, (b) DBSCAN 없이 창문 두 개가 한 instance, (c) 창문 query heatmap, (d) DBSCAN 적용 후 분리, (e)–(f) SoftGroup 중심 투표와 예측 | (c)에서 떨어진 두 창문이 모두 높은 반응 | 마스크별로 DBSCAN을 돌려 공간적으로 이어진 덩어리마다 새 instance로 쪼개고 신뢰도를 식 (7)로 다시 계산한다. 투표 방식은 기하 사전지식이 있어 이 오류가 없다 |

**실패 사례**: (1) 멀리 떨어진 비슷한 물체 두 개가 한 마스크로 합쳐진다(Fig. 4 왼쪽 아래, Fig. 7). 원인은 전역 attention + 비슷한 점 feature. DBSCAN 후처리로 대부분 해결되며 ScanNet val AP 54.3 → 55.1(ε = 0.9), S3DIS Area 5 AP 55.7 → 57.8(ε = 0.6)(Table VII). (2) query 수 K가 장면의 물체 수 상한이다. 학습 메모리 때문에 K = 100으로 고정했다(2 cm voxel 기준).

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

ScanNet v2 hidden test mAP (Table I, 2022-09-13 기준, 일부 방법 발췌):

```mermaid
xychart-beta
    title "Table I ScanNet v2 test mAP (%)"
    x-axis ["DyCo3D", "PointGroup", "MaskGroup", "HAIS", "OccuSeg", "SoftGroup", "SSTNet", "Mask3D"]
    y-axis "mAP (%)" 35 --> 60
    bar [39.5, 40.7, 43.4, 45.7, 48.6, 50.4, 50.6, 56.6]
```

마스크 손실 ablation, ScanNet val 5 cm mAP (Table IV b):

```mermaid
xychart-beta
    title "Table IV b 마스크 손실별 val mAP (%)"
    x-axis ["BCE only", "Dice only", "Dice + BCE"]
    y-axis "mAP (%)" 20 --> 45
    bar [27.0, 38.0, 40.6]
```

### 3.2 핵심 수치 표

ScanNet v2 (Table I, 18개 클래스. 추론 시간은 val 평균, TITAN X, 후처리 제외):

| 방법 | val mAP ↑ | val mAP50 ↑ | test mAP ↑ | test mAP50 ↑ | 추론 (ms) |
| --- | --- | --- | --- | --- | --- |
| 3D-MPA | 35.5 | 59.1 | 35.5 | 61.1 | - |
| DyCo3D | 35.4 | 57.6 | 39.5 | 64.1 | - |
| PointGroup | 34.8 | 56.7 | 40.7 | 63.6 | 452 |
| MaskGroup | 42.0 | 63.3 | 43.4 | 66.4 | - |
| OccuSeg | 44.2 | 60.7 | 48.6 | 67.2 | 1904 |
| SSTNet | 49.4 | 64.3 | 50.6 | 69.8 | 428 |
| HAIS | 43.5 | 64.1 | 45.7 | 69.9 | 339 |
| SoftGroup | 46.0 | 67.6 | 50.4 | 76.1 | 345 |
| **Mask3D** | **55.2** | **73.7** | **56.6** | **78.0** | 339 |

S3DIS (Table II). 아래 두 행은 ScanNet 사전학습 후 S3DIS fine-tune(HAIS·SoftGroup과 같은 조건):

| 방법 | A5 AP | A5 AP50 | A5 Prec50 | A5 Rec50 | 6-fold AP | 6-fold AP50 | 6-fold Prec50 | 6-fold Rec50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PointGroup | - | 57.8 | 61.9 | 62.1 | - | 64.0 | 69.6 | 69.2 |
| SSTNet | 42.7 | 59.3 | 65.5 | 64.2 | 54.1 | 67.8 | 73.5 | 73.4 |
| **Mask3D (scratch)** | 56.6 | 68.4 | 68.7 | 66.3 | **64.5** | **75.5** | 72.8 | **74.5** |
| HAIS (사전학습) | - | - | 71.1 | 65.0 | - | - | 73.2 | 69.4 |
| SoftGroup (사전학습) | 51.6 | 66.1 | 73.6 | 66.6 | 54.4 | 68.9 | 75.3 | 69.8 |
| **Mask3D (사전학습)** | **57.8** | **71.9** | **74.3** | 63.7 | 61.8 | 74.3 | **76.5** | 66.2 |

Prec50/Rec50 계산 시 신뢰도 80% 미만 마스크는 제거했다. 6-fold에서는 사전학습판(61.8)이 scratch(64.5)보다 낮다.

ScanNet200 (Table III 왼쪽, AP): CSC 22.3 / 8.2 / 4.6 · Mink34D 24.6 / 8.3 / 4.3 · LGround 27.5 / 10.8 / 6.0 · **Mask3D 38.3 / 26.3 / 16.8** (head / common / tail). STPLS3D (Table III 오른쪽, mAP / mAP50): PointGroup 23.3 / 38.5 · HAIS 35.1 / 46.7 · SoftGroup 46.2 / 61.8 · **Mask3D 57.3 / 74.3**.

모델 크기 (Table VI): HAIS 30.856M · SoftGroup 30.858M · **Mask3D 39.617M**(backbone 37.856M + 나머지 1.761M) · Mask3D-small 18.958M(backbone 17.205M). 파라미터의 90% 넘게가 backbone이다.

**수치 불일치 메모**: (1) 초록·본문은 ScanNet test "+6.2 mAP"라고 하지만, 자기 Table I에서 test mAP 2위는 SSTNet 50.6이라 차이는 +6.0이다(+6.2는 SoftGroup 50.4 기준). (2) 초록은 ScanNet200 test "+12.4 mAP", 본문은 "10.8 mAP"다. Table III에는 head/common/tail만 있어 전체 mAP를 확인할 수 없다(10.8은 head 38.3 − 27.5와 일치). (3) 초록은 STPLS3D "+11.2"인데 Table III로 계산하면 57.3 − 46.2 = 11.1. (4) Table I val mAP 55.2와 Table VII의 DBSCAN 최적값 55.1이 0.1 차이. 어느 쪽이 맞는지는 원문 미확인.

### 3.3 Ablation — 무엇이 효과가 있었나

Table IV·V는 ScanNet val, 5 cm voxel(최종 모델 2 cm와 다름).

| 제거·변경한 구성요소 | 성능 변화 (mAP) | 해석 |
| --- | --- | --- |
| Query: 학습되는 위치 + 학습되는 feature (parametric) | 39.7 ± 0.7 | DETR·Mask2Former 방식 (Table IV a) |
| **Query: FPS 점 위치 + feature 0 (non-parametric, 최종)** | **40.6 ± 0.3** | 3DETR과 같은 방식. 추론 때 query 수를 재학습 없이 바꿀 수 있음 |
| Query: FPS 점 위치 + 그 점의 feature | 38.4 ± 0.3 | 오히려 두 방식보다 나쁨 |
| 마스크 손실 BCE만 | 27.0 ± 0.6 | 전경(한 물체) 점이 배경보다 훨씬 적은 불균형에 약함 (Table IV b) |
| 마스크 손실 Dice만 | 38.0 ± 0.3 | 불균형에 강함 |
| **Dice + BCE 가중합 (최종)** | **40.6 ± 0.3** | 둘을 합쳐 추가 상승 |
| Backbone StratifiedFormer (18.8M) | 31.1 (mAP50 54.6) | Transformer backbone도 동작은 하나 아직 낮음 (Table V) |
| Backbone Res16UNet18B (17.2M) | 40.0 (mAP50 63.7) | 절반 크기 backbone으로도 비슷 → 성능이 파라미터 수 덕이 아님 |
| **Backbone Res16UNet34C (37.9M, 최종)** | **40.9 (mAP50 64.4)** | |
| DBSCAN 후처리 없음 → ε = 0.9 (ScanNet val 2 cm) | AP 54.3 → 55.1, AP50 73.0 → 73.7 | 떨어진 물체 합침 오류 교정 (Table VII) |
| DBSCAN 없음 → ε = 0.6 (S3DIS Area 5 2 cm) | AP 55.7 → 57.8 | S3DIS에서 효과가 더 큼 |

## 4. 방법 핵심

- **입력/출력**: 색 있는 포인트 클라우드 P ∈ R^(N×6) → voxel M0개 → query K = 100개 각각에 대해 클래스(C + 1, no-object 포함)와 voxel 단위 이진 마스크. 신뢰도 = 클래스 softmax 확률 × (마스크 내부 voxel의 평균 마스크 확률).
- **백본**: MinkowskiEngine 기반 sparse conv U-Net, Res16UNet34C. decoder 쪽 5개 해상도 feature를 128차원으로 투영해 사용. query는 coarse한 4개 해상도(r ≥ 1)에 attend, 마스크는 최고 해상도 F0로 계산.
- **핵심 아이디어**:
  1. **Instance query + 마스크 = 내적**: 군집화 없이 query 임베딩과 점 feature의 유사도 heatmap을 0.5로 잘라 마스크를 만든다. 클래스도 query에서 바로 나와 점별 semantic 다수결이 필요 없다.
  2. **Masked cross-attention**: 각 query는 직전 층이 예측한 자기 마스크 안의 voxel에만 attend(바깥은 −∞). Mask2Former에서 가져온 장치.
  3. **Non-parametric query**: FPS로 뽑은 점 위치로 query 위치 인코딩을 만들고 feature는 0으로 시작. 장면마다 다른 query가 생긴다.
  4. **Sampled cross-attention**: 배치마다 점 수가 달라서 voxel feature를 padding하고, 너무 많으면 층마다 voxel을 다시 샘플링(dropout과 비슷한 효과). 추론 땐 전체 voxel 사용. 2 cm 고해상도 학습을 가능하게 한 핵심 메모리 절감책이라고 서술.
- **손실 함수**: Hungarian matching 비용 λ_dice = λ_cl = 2.0, λ_BCE = 5.0. 매칭 후 L_mask = λ_BCE·BCE + λ_dice·Dice, 클래스는 CE(no-object 가중치 0.1). 12개 decoder 층의 중간 출력 모두에 손실.
- **학습 설정**: AdamW, one-cycle lr(최대 1e-4), 600 epoch(1000 epoch은 개선 없음), 2 cm voxel 학습 한 번에 NVIDIA A40 1장으로 78시간. 증강: 수평 뒤집기, z축 회전, elastic distortion, 무작위 scaling, 색 jitter·밝기·대비. ScanNet에서는 메모리 절감을 위해 Felzenszwalb graph segmentation으로 만든 segment 단위로 query–feature 내적을 계산. S3DIS는 6 m × 6 m 블록 crop으로 1000 epoch 학습, 테스트는 전체 장면. 추론 339 ms(TITAN X, 후처리 제외).

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 중심 투표·반경·NMS·ScoreNet 같은 손 설계 부품이 없다. 데이터셋을 바꿔도 구조·학습법 수정 없이 실내·실외·롱테일(ScanNet200)에서 모두 1위 | 전역 attention 때문에 멀리 떨어진 비슷한 물체를 한 instance로 합치는 체계적 오류. 결국 DBSCAN이라는 기하 후처리가 다시 필요하다 |
| 마스크를 Dice + BCE로 직접 학습하고 Hungarian matching으로 1:1 대응 → 크고 비볼록한 물체, 촘촘히 붙은 물체에 강하다(Fig. 6) | 학습이 무겁다. A40 한 장으로 78시간, query 수 K는 메모리 때문에 100으로 제한 |
| Ablation이 query 종류·손실·backbone·후처리까지 고르게 있고, 표준편차까지 보고(Table IV) | Ablation은 5 cm, 최종은 2 cm라 ablation 결론이 최종 설정에서도 같은지는 보장되지 않는다 |
| 코드·데이터셋별 체크포인트·상세 점수·시각화를 모두 공개(MIT) | 초록·본문·표 사이 개선 폭 수치가 여러 군데 어긋난다(3.2 메모) |
| 추론 339 ms로 기존 bottom-up 방법과 같은 수준 | ScanNet에서 superpoint(Felzenszwalb segment) 단위 계산을 써서, segment 경계가 마스크 경계 정밀도를 제한할 수 있다 |

**재현성**: 코드 ☑ (MIT, MinkowskiEngine 의존 = MIT) · 가중치 ☑ (ScanNet val/test, ScanNet200, S3DIS area별 scratch·사전학습, STPLS3D. RWTH 서버) · 데이터 ☑ (모두 공개. ScanNet 이용약관은 "non-commercial research and educational purposes" 한정, ScanNet200은 ScanNet 기반). README에 "easy setup" 포크(cvg/Mask3D) 안내가 있다.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **치아는 query 기반 마스크 예측에 특히 잘 맞는 instance 집합이다.** 실내 장면은 물체 수가 들쭉날쭉해 K = 100 같은 넉넉한 query가 필요하지만, 치아는 **악궁당 최대 16개(FDI), 순서가 정해진 집합**이다. query를 "FDI 번호 슬롯"으로 두는 parametric query 설계가 자연스럽고, 결손치는 Hungarian matching의 no-object 클래스로 그대로 처리된다. Mask3D는 실내 장면에서 non-parametric(FPS) query가 parametric보다 0.9 mAP 낫다고 했지만(Table IV a), 고정·순서 집합인 치아에서는 결과가 다를 수 있으니 우리 데이터로 둘 다 비교할 가치가 있다. 치과 쪽 [BATISNet](../2025/2025_BATISNet.md)이 초록 기준 "learnable dental query" 기반이라 이 방향과 일치한다.
  - **Fig. 6이 치열 상황 그 자체다.** "같은 클래스 물체 여러 개가 나란히 붙어 있음"은 투표 방식(SoftGroup)의 약점이고 query 방식의 강점이다. 치아는 접촉점으로 붙어 있고 잇몸 표면으로 이어져 있어, 중심 투표 + 거리 묶기([PointGroup](../2020/2020_Jiang_PointGroup.md), [SoftGroup](../2022/2022_Vu_SoftGroup.md), 치과 [TSegNet](../2020/2020_Cui_TSegNet.md) 계열)보다 마스크 직접 예측이 유리할 근거가 된다. 잇몸처럼 크고 U자형인 비볼록 구조도 중심 가정이 없는 쪽이 낫다(U자형 테이블 사례).
  - **Dice + BCE 마스크 손실**: 치아 하나는 전체 IOS 점의 작은 비율만 차지하므로 전경·배경 불균형이 크다. BCE만 쓰면 크게 떨어진다(27.0 vs 40.6, Table IV b). 치아 마스크 손실은 Dice를 반드시 포함.
  - 코드 MIT, MinkowskiEngine MIT라 상업 제품에 코드를 쓰는 데 라이선스 장애는 없다(고지 유지).
- **주의할 점**:
  - **좌우 대칭 치아 합침 위험**: Mask3D의 대표 실패가 "멀리 떨어진 비슷한 물체(창문 두 개)를 한 instance로 합침"이다. 치열에서 이에 해당하는 것이 **좌우 동명 치아**(예: 13과 23, 36과 46)다. 모양·semantic이 거의 같고 악궁 반대편에 있다. 이게 합쳐지면 로봇이 엉뚱한 쪽 치아를 대상으로 삼는 위험이 생긴다. 대책: (a) 메시 연결성(geodesic) 기반 connected component로 마스크 분리(DBSCAN의 메시판), (b) 위치 인코딩에 좌우 구분이 확실히 들어가게 좌표계 정규화(교합평면·정중선 정렬), (c) 좌우 뒤집기 augmentation은 FDI 라벨을 함께 바꾸지 않으면 번호 학습을 망친다(Mask3D는 수평 뒤집기를 쓰지만 실내 클래스는 좌우 구분이 없다).
  - **Superpoint 경계**: ScanNet에서 Felzenszwalb segment 단위로 마스크를 계산하는데, IOS에서 segment가 치아–잇몸 경계나 인접면을 가로지르면 경계 정밀도가 segment 크기에 묶인다. 로봇 작업에 중요한 치은 경계 정밀도를 위해 점(정점) 단위 마스크를 유지하거나 segment를 아주 잘게 만들 것.
  - **해상도·자원**: 2 cm voxel, A40 78시간은 방 크기 기준이다. IOS는 mm 이하 해상도가 필요하고 정점 수가 많아 voxel 크기·sampled cross-attention 상한을 다시 정해야 한다. 대신 IOS 데이터셋은 장면 수가 적어 전체 학습 시간은 짧을 수 있다.
  - **가중치 라이선스**: 공개 체크포인트는 ScanNet(비상업 연구·교육 한정)·S3DIS·STPLS3D 학습분이고 실내/도시 장면용이다. 치아에는 우리 데이터 또는 라이선스를 확인한 IOS 데이터([Teeth3DS](../2022/2022_BenHamadou_Teeth3DS.md))로 새로 학습해야 하며, ScanNet 사전학습 가중치로 초기화한 모델을 상업 제품에 넣는 것은 피한다.
- **다음 액션**:
  - [ ] Mask3D 코드(또는 cvg/Mask3D 간편 설정판)에 IOS 로더를 붙여 Teeth3DS 일부로 학습, 같은 split에서 SoftGroup 베이스라인과 치아 단위 F1·IoU·FDI 정확도 비교 — 담당자 미정 — 기한 미정
  - [ ] query 설계 비교: FPS non-parametric(K = 32 내외) vs FDI 슬롯 parametric(악궁당 16) — 담당자 미정 — 기한 미정
  - [ ] 좌우 동명 치아 합침 빈도 측정 + 메시 connected component 후처리 효과 확인 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [PointGroup (Jiang et al., CVPR 2020)](../2020/2020_Jiang_PointGroup.md) | 선행 연구(대조): Mask3D가 버린 "중심 투표 + dual-set grouping" 휴리스틱의 원형. ScanNet test mAP 40.7 |
| [SoftGroup (Vu et al., CVPR 2022)](../2022/2022_Vu_SoftGroup.md) | 직접 비교 대상: 당시 최고 투표 기반 방법. test mAP 50.4 → 56.6. 보충자료 Fig. 6에서 실패 사례 비교 |
| [OneFormer3D (Kolodiazhnyi et al., 2024)](../2024/2024_Kolodiazhnyi_OneFormer3D.md) | 후속 연구: Mask3D 계열 query 기반을 semantic·instance·panoptic 통합으로 확장 |
| [SegDINO3D (2025)](../2026/2026_SegDINO3D.md) | 후속 계열: 최신 query 기반 3D instance 분할 |
| [BATISNet (2025)](../2025/2025_BATISNet.md) | 치과 적용: 초록 기준 learnable dental query 기반 proposal-free IOS 치아 instance 분할 + boundary-aware loss. Mask3D식 query 설계의 치과판 |
| [TSegFormer (Xiong et al., 2023)](../2023/2023_Xiong_TSegFormer.md) | 치과: Transformer 기반 IOS 분할 |
| [TSegNet (Cui et al., 2021)](../2020/2020_Cui_TSegNet.md) | 치과 대조: 중심 예측 기반(투표 계열) IOS 치아 분할 |
| [Mask-MCNet (Zanjani et al., 2021)](../2021/2021_Zanjani_MaskMCNet.md) | 치과 대조: proposal(detection) 기반 IOS 치아 instance 분할 |
| [MeshSegNet (Lian et al., 2020)](../2020/2020_Lian_MeshSegNet.md) | 치과 대조: 메시 셀 단위 semantic 분할 |
| [TSGCNet (Zhang et al., 2021)](../2021/2021_Zhang_TSGCNet.md) | 치과 대조: 2-stream graph 기반 semantic 분할 |
| [Xu et al. 2019 — Tooth Segmentation and Labeling](../2018/2018_Xu_ToothSegLabeling.md) | 치과 선행 연구 |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../2022/2022_BenHamadou_Teeth3DS.md) | 데이터셋: IOS 치아 분할·번호 공개 데이터 |
| [3DTeethSeg22 Challenge (Ben-Hamadou et al., 2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 벤치마크: Teeth3DS 기반 챌린지 |
| [CrossTooth (2025)](../2025/2025_CrossTooth.md) | 치과 최신: IOS 치아 분할 |
| [3DTeethSAM (Lu et al., 2025)](../2026/2026_Lu_3DTeethSAM.md) | 치과 최신: SAM 계열 foundation model 활용 |
| [TSegAgent (2026)](../2026/2026_TSegAgent.md) | 치과 최신: 학습 없이 foundation model 기반 분할 |
