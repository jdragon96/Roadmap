# [OneFormer3D] OneFormer3D: One Transformer for Unified Point Cloud Segmentation

> **한 줄 요약**: SPFormer의 transformer decoder에 고정 순서 semantic query를 instance query와 나란히 넣고, instance query를 superpoint feature로 초기화(query selection)한 뒤 Hungarian 대신 "query = superpoint = 1개 GT" 대응으로 바로 매칭(disentangled matching)해서, 한 번 학습한 단일 모델로 instance·semantic·panoptic 3D 분할을 모두 해내고 ScanNet val mAP 59.3 / PQ 71.2, ScanNet200 val mAP50 40.8, ScanNet hidden test mAP50 80.1(당시 1위)을 기록했다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Maxim Kolodiazhnyi, Anna Vorontsova, Anton Konushin, Danila Rukhovich (4명) · Samsung Research |
| 학회/저널 · 연도 | CVPR 2024, pp. 20943–20953 (CVF Open Access bibtex 기준). arXiv v1 2023-11-24 (v1만 있음) |
| 링크 | [Paper (CVF)](https://openaccess.thecvf.com/content/CVPR2024/html/Kolodiazhnyi_OneFormer3D_One_Transformer_for_Unified_Point_Cloud_Segmentation_CVPR_2024_paper.html) · [PDF (CVF)](https://openaccess.thecvf.com/content/CVPR2024/papers/Kolodiazhnyi_OneFormer3D_One_Transformer_for_Unified_Point_Cloud_Segmentation_CVPR_2024_paper.pdf) · [Supp (CVF)](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Kolodiazhnyi_OneFormer3D_One_Transformer_CVPR_2024_supplemental.pdf) · [arXiv 2311.14405](https://arxiv.org/abs/2311.14405) · [arXiv HTML](https://arxiv.org/html/2311.14405v1) · [Code](https://github.com/filaPro/oneformer3d) (**CC BY-NC 4.0**, 비상업) · Data: [ScanNet](http://www.scan-net.org/) · [S3DIS](http://buildingparser.stanford.edu/dataset.html) |
| 태스크 | 3D 점군 instance + semantic + panoptic 분할을 단일 모델·단일 학습으로 (부가로 3D object detection) |
| 대상 구조 | 실내 장면 물체. ScanNet: instance 18 클래스(+ wall, floor = semantic/panoptic 20 클래스). ScanNet200: instance 198 + semantic 2 클래스(롱테일). S3DIS: 13 클래스(가구 5개 = thing, 나머지 8개 = stuff) |
| 데이터 | ScanNetV2 1,613 스캔(train 1201 / val 312 / hidden test 100) · ScanNet200(ScanNet과 같은 분할) · S3DIS 272 장면, 6개 area(Area-5 검증 + 6-fold CV) · 사전학습용 Structured3D(합성, 21,835 장면). 입력 점마다 xyz + RGB(6차원). voxel 2 cm(ScanNet/ScanNet200), 5 cm(S3DIS) |
| 핵심 지표 | ScanNet val: mAP 59.3 · mAP50 78.1 · mIoU 76.6 · PQ 71.2 (Table 2). ScanNet hidden test: mAP50 80.1 · mAP25 89.6 (Table 2). ScanNet200 val: mAP 30.6 · mAP50 40.8 · mIoU 30.1 · PQ 31.2 (Table 4). S3DIS Area-5: mAP50 72.0 · mIoU 72.4 · PQ 62.2 (Table 3) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#3D-instance-segmentation` `#panoptic` `#unified-segmentation` `#query-based` `#transformer-decoder` `#superpoint` `#disentangled-matching` `#ScanNet` `#ScanNet200` `#S3DIS` `#CC-BY-NC`

---

## 1. 3줄 요약

1. **문제** — 3D 점군의 semantic·instance·panoptic 분할은 과제마다 구조가 전혀 다른 모델(U-Net류, clustering·detection·transformer 기반 instance 모델, 2D 투영 기반 panoptic)로 따로 풀어 왔다. 과제 간 관계를 활용하지 못하고, 2D의 통합 모델(MaskFormer류)처럼 학습하면 과제별로 따로 학습해야 최고 성능이 나와 비용이 세 배가 된다. 또한 transformer 기반 3D instance 분할은 Hungarian 매칭 때문에 학습이 길고 불안정하다고 저자는 지적한다.
2. **방법** — SPFormer를 기반으로 (a) decoder에 semantic query(클래스당 1개, 고정 순서라 매칭 불필요)를 instance query와 함께 넣어 하나의 decoder에서 instance·semantic kernel을 동시에 낸다. (b) instance query를 superpoint(또는 voxel) feature로 초기화하고 학습 때 무작위로 절반만 쓴다(query selection). (c) "각 query는 자기 superpoint 하나에, 각 superpoint는 GT instance 하나에 속한다"는 사실로 query와 GT를 바로 잇는 disentangled matching으로 Hungarian을 없앤다(복잡도 O(K_ins³) → O(K_ins)).
3. **결과** — panoptic 데이터로 한 번만 학습한 모델이 과제별 SOTA를 모두 넘었다. ScanNet val mAP 59.3(SPFormer 56.3 대비 +3.0), PQ 71.2(기존 최고 TUPPer-Map 50.2 대비 +21.0), ScanNet hidden test mAP50 80.1(Mask3D 78.0 대비 +2.1), ScanNet200 mAP50 40.8(Mask3D 37.0 대비 +3.8).

## 2. 그림으로 보는 논문

> arXiv HTML에서 Figure anchor로 링크했다. 본문 Figure(1, 2)는 CVF PDF 페이지 anchor도 함께 단다. 정성 결과 Fig. 3·4와 추론 시간 Table 11은 arXiv 부록(Appendix B·C)에 있으며 CVF 본문 PDF에는 없다(CVF supplementary에 있는지는 원문 미확인).

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력 점군<br/>N x 6 (xyz + RGB)"] --> B["Sparse 3D U-Net<br/>MinkUNet식 sparse conv<br/>voxel 2 cm (S3DIS 5 cm)"]
    B --> C["Flexible pooling<br/>superpoint 평균 pooling<br/>또는 voxel pooling"]
    C --> QS["Query selection<br/>pooled feature로 instance query 초기화<br/>학습 때 무작위 절반만 사용"]
    SQ["Semantic queries<br/>클래스당 1개, 랜덤 초기화"] --> DEC
    QS --> DEC["Transformer decoder x 6<br/>query self-attention<br/>superpoint feature에 cross-attention"]
    C -->|"key / value"| DEC
    DEC --> IK["Instance kernels + class score"]
    DEC --> SK["Semantic kernels"]
    IK --> IM["instance mask = superpoint feature x kernel<br/>threshold, score = p x q, matrix-NMS"]
    SK --> SM["semantic mask"]
    IM --> PAN["Panoptic<br/>semantic 위에 instance를<br/>score 오름차순으로 덮어쓰기"]
    SM --> PAN
    IK -.->|"학습 때만"| DM["Disentangled matching<br/>query = superpoint = GT 1개<br/>O(K_ins), Hungarian 없음"]
    SK -.->|"학습 때만"| SL["semantic loss (BCE)<br/>고정 순서라 매칭 없음"]
```

학습 손실은 L = 0.5 · L_cls(CE) + L_bce + L_dice + L_sem(BCE). 매칭 비용은 C_ik = −0.5 · p(i, c_k) + (BCE + Laplace smoothing Dice)이고, i번째 query의 superpoint가 k번째 GT에 속하지 않으면 +∞로 둔다(식 3). 결과적으로 GT마다 비용이 가장 낮은 proposal 하나만 고르면 된다.

### 2.2 핵심 Figure 해설

#### Fig. 1 — 과제별 모델 vs. 통합 모델 ([원문 보기 arXiv](https://arxiv.org/html/2311.14405v1#S0.F1) · [CVF PDF p.1](https://openaccess.thecvf.com/content/CVPR2024/papers/Kolodiazhnyi_OneFormer3D_One_Transformer_for_Unified_Point_Cloud_Segmentation_CVPR_2024_paper.pdf#page=1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 기존 방식(semantic·instance·panoptic 모델을 따로 학습)과 OneFormer3D(하나의 통합 모델) 비교 개념도 | 왼쪽은 점군 하나에 모델 세 개가 각자 SOTA를 내는 구조, 오른쪽은 모델 하나가 세 과제 SOTA를 동시에 내는 구조 | "multi-task train-once": 가중치 한 벌로 세 출력. 학습 시간이 1/3로 준다고 본문(4.3절)에서 서술 |

#### Fig. 2 — OneFormer3D 구조 ([원문 보기 arXiv](https://arxiv.org/html/2311.14405v1#S3.F2) · [CVF PDF p.3](https://openaccess.thecvf.com/content/CVPR2024/papers/Kolodiazhnyi_OneFormer3D_One_Transformer_for_Unified_Point_Cloud_Segmentation_CVPR_2024_paper.pdf#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Sparse 3D U-Net → flexible pooling → query selection → 6층 transformer decoder → instance·semantic kernel → 세 가지 출력 | **파란색 = SPFormer에서 물려받은 부분, 빨간색 = 새로 추가한 부분**(flexible pooling, query selection, semantic queries, disentangled matching). 점선 = 학습 때만 쓰는 요소(매칭) | 새 구성요소가 모두 "decoder 입력과 매칭"에 몰려 있다. 백본·decoder 본체는 SPFormer 그대로라 다른 transformer 기반 3D instance 모델(예: Mask3D)로 바꿔 끼울 수 있다고 저자가 명시 |

#### Fig. 3 — ScanNet val 정성 결과 ([원문 보기](https://arxiv.org/html/2311.14405v1#A3.F3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| ScanNet val 장면별 입력 점군, GT panoptic, 예측 instance·semantic·panoptic | 왼쪽에서 오른쪽으로 Input, Ground Truth, Instance, Semantic, Panoptic. 색은 instance별 또는 클래스별 | 한 번의 forward로 세 출력이 서로 일관되게 나온다. 다만 실패 사례 표시(박스·화살표)나 실패 분석 서술은 없다 |

#### Fig. 4 — S3DIS Area-5 정성 결과 ([원문 보기](https://arxiv.org/html/2311.14405v1#A3.F4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| S3DIS Area-5 장면에서 Fig. 3과 같은 배치의 예측 | 벽·천장·바닥(stuff)과 의자·책상 등(thing)이 panoptic에서 함께 나타남 | 장면 규모가 커서 voxel 5 cm로 학습. stuff 비중이 큰 장면에서도 같은 구조가 동작함을 보여 준다 |

**실패 사례**: 논문에 실패 사례 Figure나 한계 절은 없다. 대신 부록 per-class 표에서 약점이 드러난다. (1) S3DIS Area-5 panoptic에서 **beam PQ 0.0**, column 40.9, table 43.9, clutter 43.9로 가늘거나 다른 구조물에 붙은 클래스가 약하다(Table 9). (2) ScanNet hidden test per-class mAP50에서 18개 중 11개만 1위이고, **curtain 66.8**(SPFormer 81.5), **desk 68.5**(Mask3D 81.0, TD3D 81.2)는 경쟁 방법보다 크게 낮다(Table 10). (3) hidden test mAP(엄격한 IoU 평균)는 56.6으로 Mask3D와 **동률**이라, mAP50·mAP25만큼 확실한 우위는 아니다(Table 2). (4) 본문은 ScanNet val panoptic에서 "모든 클래스를 경쟁 방법보다 정확히 분할한다"고 쓰지만, Table 8의 bookshelf PQ는 SceneGraphFusion 56.4 > OneFormer3D 55.2다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

ScanNet validation, instance mAP (Table 2, 같은 표의 대표 baseline만 발췌):

```mermaid
xychart-beta
    title "Table 2 ScanNet val instance mAP"
    x-axis ["PointGroup", "SoftGroup", "TD3D", "ISBNet", "Mask3D", "SPFormer", "OneFormer3D"]
    y-axis "mAP" 30 --> 62
    bar [34.8, 45.8, 47.3, 54.5, 55.2, 56.3, 59.3]
```

ScanNet200 validation, instance mAP50 (Table 4):

```mermaid
xychart-beta
    title "Table 4 ScanNet200 val instance mAP50"
    x-axis ["PointGroup", "PointGroup+LGround", "TD3D", "Mask3D", "OneFormer3D"]
    y-axis "mAP50" 20 --> 45
    bar [24.5, 26.1, 34.8, 37.0, 40.8]
```

ScanNet validation, panoptic PQ (Table 2):

```mermaid
xychart-beta
    title "Table 2 ScanNet val panoptic PQ"
    x-axis ["SceneGraphFusion", "PanopticFusion", "TUPPer-Map", "OneFormer3D"]
    y-axis "PQ" 0 --> 80
    bar [31.5, 33.5, 50.2, 71.2]
```

### 3.2 핵심 수치 표

지표 정의: mAP = IoU 0.50–0.95(0.05 간격) 평균 AP, mAP50 / mAP25 = IoU 0.5 / 0.25에서 AP. mIoU = semantic 분할 평균 IoU. PQ = panoptic quality(PQth = thing, PQst = stuff). S3DIS는 mPrec50 / mRec50도 보고.

Table 2 — ScanNet (val은 대표 baseline 발췌, hidden test는 2023-11-17 기준):

| 방법 | 분할 | mAP25 | mAP50 | mAP | mIoU | PQ | 비고 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PointGroup | val | 71.3 | 56.7 | 34.8 |  |  | grouping 기반 |
| SoftGroup | val | 78.9 | 67.6 | 45.8 |  |  | grouping 기반 |
| ISBNet | val | 82.5 | 73.1 | 54.5 |  |  |  |
| SPFormer | val | 82.9 | 73.9 | 56.3 |  |  | **baseline** |
| Mask3D | val | 83.5 | 73.7 | 55.2 |  |  | query 기반 |
| PointTransformerV2 | val |  |  |  | 75.4 |  | semantic 전용 |
| TUPPer-Map | val |  |  |  |  | 50.2 | 2D 투영 기반 panoptic |
| **OneFormer3D** | val | **86.4** | **78.1** | **59.3** | **76.6** | **71.2** | PQth 69.6 · PQst 86.1 |
| SoftGroup | test | 86.5 | 76.1 | 50.4 |  |  |  |
| SPFormer | test | 85.1 | 77.0 | 54.9 |  |  |  |
| Mask3D | test | 87.0 | 78.0 | **56.6** |  |  |  |
| TD3D | test | 87.5 | 75.1 | 48.9 |  |  |  |
| **OneFormer3D** | test | **89.6** | **80.1** | **56.6** |  |  | mAP는 Mask3D와 동률 |

CVF 판 Table 2에는 arXiv v1에 없던 Stratified Transformer(semantic mIoU 74.3) 행이 추가되어 있다. 결론(OneFormer3D 76.6이 최고)은 같다.

Table 4 — ScanNet200 val:

| 방법 | mAP25 | mAP50 | mAP | mIoU | PQ / PQth / PQst |
| --- | --- | --- | --- | --- | --- |
| PointGroup |  | 24.5 |  |  |  |
| PointGroup + LGround |  | 26.1 |  |  |  |
| TD3D | 40.4 | 34.8 | 23.1 |  |  |
| Mask3D | 42.3 | 37.0 | 27.4 |  |  |
| MinkUNet |  |  |  | 25.0 |  |
| MinkUNet + LGround |  |  |  | 28.9 |  |
| **OneFormer3D** | **45.4** | **40.8** | **30.6** | **30.1** | **31.2 / 30.7 / 78.6** |

PointGroup 두 행의 값이 어느 열(mAP25 / mAP50)에 속하는지는 arXiv HTML 표 구조로는 mAP50 열이지만, CVF PDF 텍스트 추출로는 열 구분이 애매하다(원문 표 이미지로 재확인 권장).

Table 3 — S3DIS:

| 방법 | 설정 | mAP50 | mAP | mPrec50 | mRec50 | mIoU | PQ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SoftGroup | Area-5 | 66.1 | 51.6 | 73.6 | 66.6 |  |  |
| Mask3D | Area-5 | 71.9 | 57.8 | 74.3 | 63.7 |  |  |
| PointTransformerV2 | Area-5 |  |  |  |  | 71.6 |  |
| **OneFormer3D** | Area-5 | **72.0** | **58.7** | **79.7** | **73.0** | **72.4** | **62.2** |
| Mask3D | 6-fold | 74.3 | 61.8 | 76.5 | 66.2 |  |  |
| PointNeXt-XL | 6-fold |  |  |  |  | 74.9 |  |
| **OneFormer3D** | 6-fold | **75.8** | **63.0** | **82.3** | **74.1** | **75.0** | **68.5** |

초록의 "S3DIS +0.8 mIoU"는 Area-5에서 PointTransformerV2 71.6 대비 값이다. CVF 판 Table 3에는 Stratified Transformer(Area-5 mIoU 72.0) 행이 있어서 그 기준으로는 차이가 +0.4다.

Table 11 (arXiv 부록 B) — ScanNet val 추론 시간, RTX 3090:

| 방법 | 총 시간 (ms) | mAP50 | 구성 |
| --- | --- | --- | --- |
| PointGroup | 372 | 56.7 | grouping이 CPU+GPU 218 ms |
| SoftGroup | 266 | 67.6 |  |
| Mask3D (DBSCAN 포함) | 19,851 | 73.7 | DBSCAN(CPU) 19,630 ms |
| Mask3D (clustering 없음) | 221 | 73.0 |  |
| SPFormer | 215 | 73.9 | superpoint 추출(CPU) 168 ms |
| **OneFormer3D** | **221** | **78.1** | superpoint 168 + backbone 26 + pooling 4 + decoder 23 ms |

SPFormer 대비 추론 시간 증가는 3% 미만(저자 서술). 총 221 ms 중 **superpoint 추출(CPU)이 168 ms로 약 76%**를 차지한다. 본문 4.3절은 "거의 절반"이라고 쓰지만 이 표 기준으로는 그보다 크다.

Table 1 — 3D object detection(예측 instance를 axis-aligned box로 감싸기, 추가 학습 없음), ScanNet val: OneFormer3D mAP25 76.9 / mAP50 65.3, CAGroup3D 75.1 / 61.3. 본문은 "65.1 mAP50"이라고 써서 표(65.3)와 다르다.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 5 — query 초기화·매칭 (ScanNet val, instance):

| 제거·변경한 구성요소 | 성능 변화 (mAP25 / mAP50 / mAP) | 해석 |
| --- | --- | --- |
| SPFormer baseline (랜덤 query + Hungarian) | 82.9 / 73.9 / 56.3 | 출발점 |
| OneFormer3D, Hungarian (semantic query 공동학습만) | 84.4 / 75.6 / 58.0 | 공동학습 재구현만으로 소폭 상승 |
| + query selection, Hungarian | 84.6 / 75.9 / 58.1 | **QS 단독은 거의 효과 없음** |
| + query selection + disentangled matching | **86.4 / 78.1 / 59.3** | 둘을 함께 써야 효과. 저자도 "조합해서 써야 한다"고 명시 |

Table 6 — 사전학습·pooling (S3DIS Area-5):

| 제거·변경한 구성요소 | 성능 변화 (mAP50 / mIoU) | 해석 |
| --- | --- | --- |
| SPFormer, ScanNet 사전학습, superpoint | 66.8 / – | baseline |
| OneFormer3D, 사전학습 없음, voxel | 60.5 / 59.1 | S3DIS는 272 장면뿐이라 처음부터 학습하면 낮다 |
| + ScanNet 사전학습, voxel | 68.5 / 69.3 | **+8.0 / +10.2**. 사전학습 효과가 가장 크다 |
| + ScanNet 사전학습, superpoint | 67.1 / 68.1 | S3DIS에서는 voxel(5 cm)이 superpoint보다 1.2 이상 높음 |
| Structured3D(합성)만 사전학습, voxel | 65.1 / 66.2 | 합성 데이터만으로도 사전학습 효과 |
| ScanNet + Structured3D 사전학습, voxel | **72.0 / 72.4** | 실제 + 합성 혼합이 최고. 사전학습 없는 경우 대비 +11.5 / +13.3 |

Table 7 — 공동 학습 (ScanNet val):

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| instance query만 | mAP50 78.1 | |
| semantic query만 | mIoU 72.8 | 큰 decoder가 semantic 단독 과제에 과적합한다고 저자 추정 |
| 둘 다 (OneFormer3D) | mAP50 78.1 · mIoU **76.6** · PQ 71.2 | instance는 그대로, semantic이 표 기준 +3.8 (본문은 "+3.4"로 서술, 표와 불일치). panoptic은 추가 비용 없이 얻음 |

## 4. 방법 핵심

- **입력/출력**: 장면 점군 전체(점마다 xyz + RGB, 6차원) → instance mask + 클래스 점수, 클래스별 semantic mask, 둘을 합친 panoptic mask. mask 단위는 superpoint(또는 voxel).
- **백본**: Sparse 3D U-Net(Minkowski 방식 sparse conv), MMDetection3D로 구현. GitHub README 기준으로 ScanNet은 SpConv 백본(SSTNet checkpoint로 초기화), ScanNet200은 MinkowskiEngine 백본(Mask3D checkpoint로 초기화), S3DIS는 SpConv 백본(Structured3D + ScanNet 사전학습)이다.
- **공개 코드 설정이 논문과 다른 점(README)**: ScanNet·ScanNet200 공개 모델은 "별도 semantic query 없이 instance query에서 semantic을 바로 예측"하고, S3DIS 공개 모델은 "superpoint pooling 없음, query selection 없음, 별도 semantic query 사용" 설정이다. 논문 그대로의 구성을 재현하려면 config를 확인해야 한다.
- **핵심 아이디어**:
  1. **Semantic query 병렬 추가**: K_sem개 semantic query는 클래스 순서가 고정이라 매칭 없이 GT semantic mask와 바로 BCE. instance query와 같은 decoder를 공유한다.
  2. **Query selection(단순화)**: 2D DINO·Deformable DETR의 query selection을 3D에 맞게 줄인 것. objectness 점수 없이 pooled superpoint feature로 instance query를 초기화하고, 학습 때 무작위 절반만 남겨 augmentation 효과를 낸다. 추론 때는 전부 사용.
  3. **Disentangled matching**: query ↔ superpoint ↔ GT instance가 1:1:1로 이어진다는 구조를 이용해 비용 행렬 대부분을 +∞로 두고, GT마다 최소 비용 proposal 하나만 고른다. Hungarian(O(K³))이 필요 없다(O(K)).
  4. **Flexible pooling**: superpoint(그래프 기반 over-segmentation) 또는 voxel로 pooling. voxel은 superpoint 알고리즘 선택·튜닝이 필요 없고 2배 이상 빠르다.
- **손실 함수**: L = 0.5 · L_cls(CE) + L_bce + L_dice + L_sem(BCE). 매칭 비용의 class 가중치 λ = 0.5.
- **학습 설정**: SPFormer 설정 그대로. AdamW, lr 1e-4, weight decay 0.05, batch 4, poly scheduler(0.9), **512 epoch**. augmentation = 수평 flip, z축 회전, elastic distortion, random scaling. 학습 GPU 종류·학습 시간은 **원문 미확인**. 추론은 RTX 3090에서 ScanNet 장면당 221 ms(Table 11).
- **instance query 개수**: 추론 때 모든 superpoint가 query가 되므로 장면마다 다르다. 고정 개수는 논문에 없다.
- **추론 후처리**: mask = superpoint feature와 kernel의 내적 → threshold. mask score q(threshold를 넘은 확률의 평균) × class 확률 p로 순위를 매기고 matrix-NMS.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 모델 한 개·학습 한 번으로 instance·semantic·panoptic을 모두 SOTA 수준으로. 과제별 모델을 따로 유지할 필요가 없다 | 실내 장면(ScanNet·S3DIS)만 평가. 물체 크기·밀도·개수 분포가 전혀 다른 도메인(의료 표면 메쉬 등)은 검증 없음 |
| Hungarian을 없앤 disentangled matching은 구현이 단순하고 학습이 안정적이라고 주장(Table 5에서 효과 확인) | disentangled matching은 "superpoint가 GT instance 하나에만 속한다"는 가정에 의존. superpoint가 경계를 넘으면 매칭과 mask 모두 오염된다 |
| SPFormer와 거의 같은 추론 시간(221 ms vs 215 ms)으로 mAP50 +4.2 | 추론 시간의 약 76%가 CPU superpoint 추출(168 ms). voxel pooling으로 대체 가능하지만 ScanNet 계열에서는 superpoint를 씀 |
| semantic 공동학습이 semantic mIoU를 높이는 정규화 효과(Table 7) | 실패 사례·한계 서술이 없다. per-class 표에서 가늘거나 붙어 있는 구조(beam, column, curtain, desk)에 약함 |
| 코드·사전학습 checkpoint(ScanNet, ScanNet200, S3DIS, Structured3D 사전학습) 공개 | 코드가 **CC BY-NC 4.0**이라 상업적 사용 불가. ScanNet 학습 가중치는 ScanNet 이용약관(비상업 연구용)도 함께 걸린다 |
| ScanNet hidden test mAP50·mAP25 1위(2023-11-17 기준) | 같은 test의 mAP는 Mask3D와 동률(56.6). 본문 수치와 표 수치가 어긋나는 곳이 몇 군데 있다(65.1 vs 65.3, +3.4 vs +3.8, "거의 절반" vs 76%) |

**재현성**: 코드 ☑ (CC BY-NC 4.0, MMDetection3D 기반) · 가중치 ☑ (GitHub v1.0 release: ScanNet, ScanNet200, S3DIS Area-5, ScanNet + Structured3D 사전학습. README는 공개 checkpoint 수치가 논문과 "조금 다를 수 있다"고 명시하며 ScanNet mAP 59.3 / PQ 70.7, ScanNet200 mAP 30.2 등을 제시) · 데이터 ☑ (ScanNet·S3DIS·Structured3D 공개, 각 이용약관 별도).

## 6. 우리 프로젝트에 주는 시사점

IOS(구강 스캔) 치아 분할은 "잇몸(stuff) 위에 고정 개수(최대 16개/악궁), 순서가 정해진, 촘촘히 붙은 치아(thing)"를 나누는 문제다. 즉 **IOS 치아 분할은 본질적으로 panoptic 분할**이고, OneFormer3D는 이 구조와 잘 맞는다.

- **바로 쓸 수 있는 것**:
  - **Panoptic 정식화 그대로 옮기기**: 잇몸·배경 = semantic(stuff) query, 개별 치아 = instance(thing) query. 하나의 decoder에서 "잇몸 마스크 + 치아별 마스크 + 클래스(FDI 번호)"를 동시에 낼 수 있다. Table 7처럼 공동학습이 semantic 쪽 품질을 올린다면 잇몸 경계(치은 마진) 품질에도 도움이 될 가능성이 있다(우리 데이터로 검증 필요한 가설).
  - **FDI 번호를 "고정 순서 query"로 다루는 발상**: OneFormer3D의 semantic query는 클래스 순서가 고정이라 매칭이 필요 없다. 치아는 FDI 번호마다 한 악궁에 최대 1개이므로, "FDI 번호당 query 1개(고정 순서)"로 두면 instance 분할과 번호 부여를 매칭 없이 한 번에 할 수 있다. 다만 결손치·과잉치·유치 혼재·잔근에서는 이 1:1 가정이 깨지므로, instance query(번호 무관 치아 검출) + semantic query(번호) 병행 구조가 더 안전하다.
  - **Disentangled matching ↔ 메쉬 over-segmentation**: IOS 메쉬는 곡률 기반 영역 분할(superpoint에 해당)을 만들기 쉽다. 치아–치아, 치아–잇몸 경계는 곡률이 큰 오목한 골(interproximal, gingival margin)이라 곡률 기반 superpoint가 경계를 잘 지킬 수 있다. 그러면 "superpoint 하나 = 치아 하나" 가정이 실내 장면보다 오히려 잘 맞을 수 있고, Hungarian 없는 O(K) 매칭으로 학습이 단순해진다.
  - **Query selection = superpoint feature로 query 초기화**: 치아 개수가 적고(≤16/악궁) 위치가 악궁 곡선을 따라 예측 가능하므로, 랜덤 query보다 데이터 의존 초기화가 효과적일 가능성이 높다. 단 Table 5에서 QS는 disentangled matching과 함께일 때만 효과가 있었다.
  - **사전학습 교훈(Table 6)**: 작은 데이터(S3DIS 272 장면)에서는 대규모 사전학습(+ 합성 데이터)이 +11.5 mAP50까지 차이를 냈다. IOS도 공개 라벨 데이터가 수천 건 규모이므로, 라벨 없는 IOS 대량 자가지도 사전학습이나 합성 치열 메쉬 사전학습을 검토할 근거가 된다.
- **주의할 점**:
  - **라이선스**: 공식 코드가 **CC BY-NC 4.0 → 상업 제품(치과 로봇)에 코드·가중치를 쓸 수 없다**. 연구·프로토타입 검증용으로만 쓰고, 제품에는 논문을 보고 독립 재구현해야 한다(MMDetection3D 자체는 Apache-2.0이지만 OneFormer3D 코드는 별개). 공개 가중치는 ScanNet 데이터로 학습되어 ScanNet 이용약관(비상업)도 걸린다. 어차피 도메인이 달라 IOS용 가중치는 새로 학습해야 한다.
  - **스케일·해상도**: voxel 2 cm는 치아 한 개(수 mm–1 cm대)보다 크다. IOS에 쓰려면 voxel 크기를 서브 mm로 다시 잡아야 하고, sparse conv 메모리·receptive field 설계를 새로 해야 한다.
  - **입력 특징**: 논문 입력은 xyz + RGB. IOS는 스캐너·데이터셋에 따라 색이 없을 수 있어 법선·곡률 등 기하 특징으로 바꿔야 한다.
  - **촘촘히 붙은 instance**: per-class 표에서 가늘거나 다른 구조에 붙은 클래스(beam 0.0 PQ, column 40.9 PQ)가 약했다. 인접면이 맞닿은 치아, 브리지·보철로 연결된 치아는 이와 비슷한 어려운 경우다. 경계 superpoint의 순도가 성능을 좌우할 것이다.
  - **정렬된 집합 제약이 없다**: OneFormer3D에는 "치아는 악궁을 따라 순서대로 놓인다"는 사전지식을 넣는 장치가 없다. 번호 순서 일관성은 후처리(예: 동적계획법 번호 정렬)나 위치 인코딩으로 따로 넣어야 한다.
  - **2D foundation feature 미사용**: OneFormer3D는 순수 3D 입력이다. 3DTeethSAM처럼 IOS를 여러 시점으로 렌더링해 2D foundation model을 쓰는 방식과는 정반대 축이며, 이 축의 확장이 후속 [SegDINO3D](../2026/2026_SegDINO3D.md)다(OneFormer3D를 baseline으로 사용).
- **다음 액션**:
  - [ ] Teeth3DS(3DTeethSeg22) 데이터로 OneFormer3D 구조를 **연구용으로** 학습해 보고, 치아 instance 성능을 IOS 전용 방법과 비교 — 담당자 미정 — 기한 미정
  - [ ] IOS 메쉬 곡률 기반 superpoint의 경계 순도(superpoint 중 두 개 이상 GT 치아·잇몸에 걸치는 비율) 측정 — disentangled matching 적용 가능성 판단용 — 담당자 미정 — 기한 미정
  - [ ] "FDI 번호당 고정 query" vs "instance query + 번호 분류" 두 정식화를 결손치·유치 혼재 사례에서 비교 — 담당자 미정 — 기한 미정
  - [ ] 제품용으로는 CC BY-NC 코드를 쓰지 않는 clean-room 재구현 계획 수립(법무 확인 포함) — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [PointGroup (Jiang et al., CVPR 2020)](../2020/2020_Jiang_PointGroup.md) | 비교 대상: grouping(clustering) 기반 3D instance 분할 대표. ScanNet val mAP 34.8, 추론 372 ms(Table 2, 11) |
| [SoftGroup (Vu et al., CVPR 2022)](../2022/2022_Vu_SoftGroup.md) | 비교 대상: soft grouping + top-down refinement. ScanNet val mAP 45.8 |
| [Mask3D (Schult et al., ICRA 2023)](../2023/2023_Schult_Mask3D.md) | 비교 대상·대안 baseline: query 기반 3D instance 분할. 저자는 SPFormer 대신 Mask3D에도 같은 아이디어를 쓸 수 있다고 서술 |
| [SegDINO3D (Qu et al., AAAI 2026)](../2026/2026_SegDINO3D.md) | 후속 연구: OneFormer3D를 baseline으로 삼아 2D foundation feature(image-level + object-level)를 결합. disentangled matching 등 설정을 그대로 물려받음 |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../2022/2022_BenHamadou_Teeth3DS.md) | 적용 대상 데이터: OneFormer3D 구조를 IOS에 옮겨 시험할 때 쓸 공개 IOS 데이터셋 |
| [3DTeethSeg22 Challenge (Ben-Hamadou et al., 2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 적용 대상 벤치마크: IOS 치아 분할·번호 부여 평가 프로토콜 |
| [MeshSegNet (Lian et al., 2020)](../2020/2020_Lian_MeshSegNet.md) | 대조: IOS 메쉬 셀 단위 semantic 분할(번호별 클래스). instance query 없이 semantic만으로 치아를 나누는 계열 |
| [TSGCNet (Zhang et al., 2021)](../2021/2021_Zhang_TSGCNet.md) | 대조: IOS 메쉬 graph conv 기반 semantic 분할 |
| [TSegNet (Cui et al., 2021)](../2020/2020_Cui_TSegNet.md) | 대조: IOS에서 치아 중심점 검출 후 치아별 분할하는 2단계 instance 방식. OneFormer3D는 query로 한 번에 처리 |
| [Mask-MCNet (Zanjani et al., 2021)](../2021/2021_Zanjani_MaskMCNet.md) | 대조: IOS proposal 기반 instance 분할 |
| [Xu et al. 2019 — Tooth Segmentation & Labeling](../2018/2018_Xu_ToothSegLabeling.md) | 선행 연구: IOS 치아 분할·라벨링 초기 딥러닝 방법 |
| [TSegFormer (Xiong et al., 2023)](../2023/2023_Xiong_TSegFormer.md) | 비교 관점: IOS 치아 분할에 transformer를 쓴 연구. decoder query 방식과의 차이는 해당 리뷰 참고 |
| [CrossTooth (2025)](../2025/2025_CrossTooth.md) | 관련 연구: IOS 치아 분할 최신 연구(상세는 해당 리뷰 참고) |
| [3DTeethSAM (Lu et al., 2025)](../2026/2026_Lu_3DTeethSAM.md) | 대조: IOS를 다시점 렌더링해 2D foundation model(SAM 계열)을 쓰는 방식. OneFormer3D는 순수 3D 입력 |
| [BATISNet (2025)](../2025/2025_BATISNet.md) | 관련 연구: IOS 치아 instance 분할(상세는 해당 리뷰 참고) |
| [TSegAgent (2026)](../2026/2026_TSegAgent.md) | 관련 연구: IOS 치아 분할 최신 연구(상세는 해당 리뷰 참고) |
