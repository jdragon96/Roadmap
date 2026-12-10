# [BATISNet] BATISNet: Instance Segmentation of Tooth Point Clouds with Boundary Awareness

> **한 줄 요약**: 치아 분할을 per-point semantic 분류가 아니라 Mask2Former식 "learnable query → instance mask + 클래스 + confidence" 문제로 바꾸고, PointMLP를 U-Net으로 개조한 backbone, 경계 점에만 거는 focal 형태의 경계 손실, Graph Cut 후처리를 더해서, 3DTeethSeg'22 상악 379건(16,000점으로 다운샘플)에서 mIoU 84.42%·mAP 81.93%를 냈다. 같은 조건에서 학습한 7개 방법보다 높다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Yating Cai, Yanghui Xu, Zehua Hu, Jiazhou Chen\*(교신, cjz@zjut.edu.cn), Jing Huang · Zhejiang University of Technology(앞 4명. Jiazhou Chen은 Zhejiang Key Laboratory of Visual Information Intelligent Processing 겸임), Zhejiang Gongshang University(Jing Huang) |
| 학회/저널 · 연도 | **arXiv 프리프린트만 있음**(2512.24201v1, 2025-12-30, cs.GR, "10 pages, 4 figures"). 학회·저널 게재 정보는 찾지 못함(2026-12-10 기준). 연도 규칙에 따라 2025 |
| 링크 | [arXiv](https://arxiv.org/abs/2512.24201) · [arXiv HTML](https://arxiv.org/html/2512.24201v1) · [PDF](https://arxiv.org/pdf/2512.24201v1) · Code: **없음**(논문과 웹 검색 모두에서 찾지 못함) · [Data: 3DTeethSeg'22 / Teeth3DS](https://github.com/abenhamadou/3DTeethSeg22_challenge) |
| 태스크 | IOS point cloud 치아 instance 분할 + 치아 클래스 분류(16 클래스, 좌우 대칭 위치는 같은 클래스) |
| 대상 구조 | 상악 IOS의 치관(사랑니 포함 16개)과 잇몸(배경 T0). **하악은 실험에 없음** |
| 데이터 | MICCAI 3DTeethSeg'22 챌린지 공개 데이터 중 **상악 모델만** 학습 254 / 테스트 125건. 모두 16,000점으로 균일 다운샘플. 사랑니 포함 모델은 학습·테스트 각 약 5%. 하위 분석용 "complex" 부분집합(결손치·위치 이상 치아)은 테스트 125건에서 골랐고, 건수는 **원문 미확인** |
| 핵심 지표 | OA 95.20 · mACC 90.19 · mIoU 84.42 · mAP 81.93 (AP@0.5 88.89, AP@0.9 67.57) (Table 1, 2, 단위 %) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#IOS` `#point-cloud` `#tooth-instance-segmentation` `#query-based` `#Mask2Former` `#PointMLP` `#boundary-loss` `#focal-loss` `#graph-cut` `#3DTeethSeg22`

---

## 1. 3줄 요약

1. **문제** — 대부분의 IOS 치아 분할은 점마다 16+1 클래스를 붙이는 semantic 분할이다. 치아가 촘촘히 붙어 있고 경계가 흐리며 결손치·위치 이상 치아가 있으면, 한 치아 안에 라벨이 섞이거나 이웃 치아와 붙는다. 기존 instance 방법(TSegNet, MaskMCNet 등)은 centroid나 box 같은 중간 proposal의 품질에 의존한다.
2. **방법** — proposal 없이, M개의 learnable instance query와 per-point embedding을 곱해 instance mask를 직접 만든다(mask, class, confidence 세 branch + NMS). 경계 점 집합 B에만 focal loss(γ=2)를 거는 Instance Boundary Loss를 추가하고, 마지막에 Graph Cut으로 점 라벨을 매끄럽게 다듬는다.
3. **결과** — 같은 데이터, 같은 조건으로 재학습한 7개 방법 대비 mIoU 84.42%로 가장 높다(backbone인 PointMLP 대비 +4.13). instance 지표 mAP는 81.93%로 THISNet 대비 +6.91이다. 어려운 사례 부분집합에서도 mAP 70.33%로 가장 높다.

## 2. 그림으로 보는 논문

> 그림 링크는 arXiv HTML(v1)의 figure anchor다. 쪽 번호는 arXiv PDF 기준(10쪽)이다. **arXiv HTML 판의 Fig. 3 이미지는 열 제목 3개(PointNet2, CurveNet, Ours)가 검은 막대로 가려져 있다.** 열 이름은 PDF p.7에서 확인해야 한다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 상악 IOS point cloud<br/>16,000점으로 다운샘플<br/>좌표 + 법선 + 대응 grid 3점의 좌표·법선"] --> C["Conv1D + Norm<br/>고차원 임베딩"]
    C --> ENC["Encoder 블록 x3<br/>FPS, KNN, Geometric Affine<br/>Conv 잔차, max pooling"]
    ENC --> DEC["Decoder 블록 x3<br/>upsample, interpolation<br/>encoder skip connection"]
    ENC --> GA["Global-local feature aggregation<br/>encoder 출력 concat, max pool<br/>N번 repeat"]
    DEC --> GA
    GA --> FBB["F_bb: N x C 점 feature"]
    FBB --> EPP["per-point embedding E_pp"]
    FBB --> EM["mask embedding E_m<br/>instance query M개와 곱"]
    Q["learnable instance query<br/>Q_ins: M x C_ins"] --> EM
    EM --> CLS["class branch<br/>Conv1D 선형 분류"]
    EM --> CONF["confidence branch<br/>Linear + 활성화"]
    EM --> MASK["mask branch<br/>E_pp x E_m: N x M"]
    EPP --> MASK
    MASK --> NMS["세 branch 결합 + NMS"]
    CLS --> NMS
    CONF --> NMS
    NMS --> GC["Graph Cut 후처리<br/>KNN 그래프, smoothing 가중치 2<br/>거리 + 법선 유사도 edge weight"]
    GC --> O["출력: 점별 치아 instance + 클래스<br/>T1-T16, 잇몸 T0"]
```

학습 손실은 λ_cls·L_cls(CE) + λ_mask·L_mask(BCE + Dice) + λ_obj·L_obj(confidence) + λ_ibl·L_ibl(경계 focal, λ_ibl = 0.006)이다. 예측과 GT는 Hungarian matching으로 짝짓는다(식 3–4).

### 2.2 핵심 Figure 해설

#### Fig. 1 — BATISNet 전체 구조 ([원문 보기](https://arxiv.org/html/2512.24201v1#S2.F1), [PDF p.3](https://arxiv.org/pdf/2512.24201v1#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 왼쪽 위는 feature extraction backbone(Encoder·Decoder 블록 x3 + Feature Aggregation), 오른쪽 위는 instance segmentation module, 아래는 Encoder Block, Decoder Block, Feature Aggregation의 상세 구조, 오른쪽 아래는 경계 손실(빨간 점이 경계 점) | ×는 곱, C는 concat, R은 repeat. 출력은 Ins Confidence(M×1), Ins class(M×C_cls), Ins mask(N×M) 세 개 | 구조 자체는 **Mask2Former/OneFormer의 query-mask 곱 패턴을 3D 점에 단순하게 옮긴 것**이다. masked attention 같은 Transformer decoder 층의 세부(층 수, attention 형태)는 그림과 본문에 없다. 본문은 "simplified Transformer decoder"라고만 적었다 |

#### Fig. 2 — Graph Cut 전후 비교 ([원문 보기](https://arxiv.org/html/2512.24201v1#S3.F2), [PDF p.5](https://arxiv.org/pdf/2512.24201v1#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 네트워크 예측(전)과 Graph Cut 후 결과 | 색이 치아 클래스다. 작은 섬처럼 튀는 오분류 점을 비교한다 | 작은 결함이 사라진다고 서술한다. 정량 효과는 Table 5에서 OA +0.85, mIoU +0.60, mAP +2.02(BL 있는 상태 기준)다 |

#### Fig. 3 — 어려운 사례 정성 비교 ([원문 보기](https://arxiv.org/html/2512.24201v1#S4.F3), [PDF p.7, 열 제목 확인용](https://arxiv.org/pdf/2512.24201v1#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 결손치, (b) 공간이 유지되지 않은 치아 상실(간격은 없는데 견치 T3가 사실상 없음), (c) 부분 맹출 + 결손치, (d) 사랑니. 열은 GT, DGCNN, PointNet2, PointMLP, TSGCNet, CurveNet, Fast-TGCN, THISNet, BATISNet(ours) | 분홍 화살표가 비교 지점이다. 한 치아 안에 여러 색이 섞이거나 잇몸으로 번지면 오류 | semantic 방법은 (b)처럼 "자리는 있는데 번호가 하나 빠진" 경우 이웃 치아 번호를 밀어서 틀리기 쉽다. BATISNet은 instance 단위로 판단해 번호를 유지한다고 주장한다. (c)에서는 PointNet2, TSGCNet, Fast-TGCN이 크게 무너진다 |

**캡션 불일치**: Fig. 3 캡션은 "eight competing methods and our method"라고 하지만, 실제 열은 비교 방법 **7개** + Ours다. Table 1 캡션도 "seven competing methods"다.

#### Fig. 4 — 치아 번호 체계 ([원문 보기](https://arxiv.org/html/2512.24201v1#S4.F4), [PDF p.7](https://arxiv.org/pdf/2512.24201v1#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 상악 치아 T1–T16(중절치부터 사랑니까지 한쪽 8개씩)과 잇몸 T0 | T1/T9 = 중절치, …, T8/T16 = 사랑니 | 좌우 대칭 위치를 **같은 카테고리**로 본다(캡션). FDI처럼 좌우를 구분하는 번호와는 정의가 달라서, FDI 번호가 필요한 응용에는 좌우 구분 후처리가 따로 필요하다 |

**실패 사례**: 논문은 자기 방법의 실패 사례를 따로 보여주지 않는다. 확인할 수 있는 약점은 다음과 같다. (1) 어려운 사례 부분집합에서 mIoU가 84.42 → 73.23, mAP가 81.93 → 70.33으로 약 11점 떨어진다(Table 3). (2) AP@0.9가 67.57%다. 경계까지 정확한 instance는 3개 중 2개 정도다. (3) 16,000점으로 다운샘플한 상태에서 학습과 평가를 했다. 저자도 결론에서 "고해상도 point cloud를 직접 처리하지 못하고, 단순화 과정에서 세부가 손실된다"고 한계로 적었다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

instance 수준 mAP (Table 2, %, IoU 0.5–0.95 평균):

```mermaid
xychart-beta
    title "Table 2 mAP on 3DTeethSeg22 maxillary test (%)"
    x-axis ["PointNet2", "CurveNet", "DGCNN", "THISNet", "PointMLP", "Fast-TGCN", "TSGCNet", "BATISNet"]
    y-axis "mAP (%)" 40 --> 90
    bar [50.46, 73.22, 74.70, 75.02, 75.22, 76.22, 77.57, 81.93]
```

semantic 수준 mIoU (Table 1, %):

```mermaid
xychart-beta
    title "Table 1 mIoU on 3DTeethSeg22 maxillary test (%)"
    x-axis ["PointNet2", "THISNet", "DGCNN", "CurveNet", "PointMLP", "Fast-TGCN", "TSGCNet", "BATISNet"]
    y-axis "mIoU (%)" 60 --> 90
    bar [68.03, 76.28, 78.88, 79.20, 80.29, 82.11, 82.47, 84.42]
```

### 3.2 핵심 수치 표

모든 비교 방법은 "공식 구현으로 같은 조건에서 학습·테스트"했다고 적었다. AP 계산에서는 semantic 방법의 라벨 하나를 instance 하나로 간주하고 잇몸은 제외한다.

Table 1 + Table 2 — 3DTeethSeg'22 상악 테스트 125건 (%):

| 방법 | 범주 | OA ↑ | mACC ↑ | mIoU ↑ | AP@0.5 | AP@0.7 | AP@0.9 | mAP ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DGCNN | Semantic | 93.60 | 85.80 | 78.88 | 86.40 | 76.90 | 59.12 | 74.70 |
| PointNet2 | Semantic | 88.28 | 80.10 | 68.03 | 81.55 | 63.03 | 0.18 | 50.46 |
| PointMLP | Semantic | 94.78 | 86.84 | 80.29 | 80.46 | 76.86 | 63.89 | 75.22 |
| TSGCNet | Semantic | 94.98 | 88.90 | 82.47 | 86.14 | 80.49 | 63.95 | 77.57 |
| CurveNet | Semantic | 94.16 | 87.04 | 79.20 | 81.25 | 75.29 | 61.07 | 73.22 |
| Fast-TGCN | Semantic | 95.03 | 88.33 | 82.11 | 82.68 | 80.88 | 62.03 | 76.22 |
| THISNet | Instance | 92.93 | 82.34 | 76.28 | 85.46 | 78.87 | 56.77 | 75.02 |
| **BATISNet** | Instance | **95.20** | **90.19** | **84.42** | **88.89** | **85.00** | **67.57** | **81.93** |

Table 3 — 테스트셋에서 고른 어려운 사례 부분집합(결손치, 위치 이상 치아. 건수 **원문 미확인**):

| 방법 | OA | mACC | mIoU | mAP |
| --- | --- | --- | --- | --- |
| DGCNN | 88.91 | 76.58 | 65.34 | 59.59 |
| PointNet2 | 84.15 | 71.33 | 57.36 | 42.48 |
| PointMLP | 90.25 | 76.11 | 66.07 | 65.12 |
| TSGCNet | 90.35 | 79.85 | 71.09 | 63.43 |
| CurveNet | 89.00 | 77.08 | 65.70 | 57.56 |
| Fast-TGCN | 91.12 | 81.39 | 72.09 | 65.79 |
| THISNet | 85.77 | 68.50 | 58.41 | 59.46 |
| **BATISNet** | **91.15** | **81.96** | **73.23** | **70.33** |

본문 수치 확인: PointMLP 대비 mACC +3.35, mIoU +4.13은 표와 맞다. THISNet 대비 "최소 3% 향상"도 맞다(AP@0.5 +3.43이 최소, AP@0.9 +10.80이 최대). 어려운 사례에서 OA 차이는 Fast-TGCN 대비 +0.03으로 사실상 같다. 차이는 mAP(+4.54)에서 난다.

**기타 불일치 메모**: (1) 평가 지표 설명에 Dice를 포함했지만 **Dice 수치는 어느 표에도 없다.** (2) 3장 도입부는 구성요소를 "Sec. 3.2 backbone, 3.3 instance module, 3.4 boundary loss"라고 부르지만, 실제 절 번호는 3.1, 3.2, 3.3이다. (3) 125건을 4.1절은 test, Table 3 캡션과 본문은 "validation set"이라고 부른다. 별도 검증셋이 있었는지는 **원문 미확인**이다.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 4 — instance 모듈:

| 제거·변경한 구성요소 | 성능 변화 (OA / mACC / mIoU / mAP) | 해석 |
| --- | --- | --- |
| instance 모듈을 MLP semantic head로 교체 | 80.81 / 59.54 / 55.06 / 54.14 | 전체 모델(95.20 / 90.19 / 84.42 / 81.93) 대비 mIoU −29.4. **이상한 점**: 같은 backbone 계열인 PointMLP 단독(Table 1, mIoU 80.29)보다도 25점 낮다. U-Net 개조 backbone에 MLP head만 단 설정이 왜 이렇게 나쁜지 설명이 없다 |

Table 5 — 경계 손실(BL)과 Graph Cut(GC):

| GC | BL | OA | mACC | mIoU | mAP | 해석 |
| --- | --- | --- | --- | --- | --- | --- |
| × | × | 94.09 | 85.23 | 79.69 | 78.64 | 둘 다 없음 |
| ✓ | × | 94.91 | 87.40 | 82.32 | 79.39 | GC만 써도 mIoU +2.63 |
| × | ✓ | 94.35 | **90.22** | 83.82 | 79.91 | BL만: mACC가 크게 오른다(+4.99) |
| ✓ | ✓ | **95.20** | 90.19 | **84.42** | **81.93** | 전체 |

본문은 "전체 모델이 모든 지표에서 최고"라고 쓰지만, **mACC는 BL만 쓴 설정(90.22)이 전체(90.19)보다 근소하게 높다.** 그리고 HTML과 PDF 표 모두 해당 칸이 "8 3.82%"로 조판 오류가 있다(83.82로 읽음). 경계 손실의 효과를 경계 전용 지표(경계 IoU, 경계 거리)로 측정하지 않은 점도 아쉽다.

## 4. 방법 핵심

- **입력/출력**: 16,000점 상악 IOS point cloud. 점 feature는 좌표, 법선, 그리고 "점이 대응하는 grid의 세 점의 좌표와 법선"이다(mesh 삼각형 꼭짓점으로 보이지만 본문 표현은 "grid"). 출력은 instance mask(N×M), 클래스, confidence → NMS → Graph Cut → 점별 라벨.
- **백본**: PointMLP를 encoder 3블록 / decoder 3블록 U-Net으로 개조했다. encoder는 FPS → KNN → Geometric Affine(식 1) → Conv 잔차 → max pooling. 여기에 global-local aggregation을 붙인다(encoder 출력을 concat하고 max pool한 global feature를 N번 복제해 decoder 출력과 concat, 식 2).
- **핵심 아이디어**:
  1. **proposal-free query instance 분할**: query M개 × 점 embedding으로 mask를 직접 만든다. 결손치처럼 치아 수가 달라져도 query confidence로 처리한다.
  2. **Instance Boundary Loss**: 경계 점 집합 B에 대해서만 focal 형태의 CE를 건다(γ=2). 곡률 기반 경계 손실(TSegFormer)이 고곡률 영역에 치우치는 문제를 피한다는 주장이다. 경계 점을 정의하는 규칙(이웃 반경, k)은 **원문 미확인**.
  3. **Graph Cut 후처리**: data term −log P, smoothness 가중치 λ=2. edge weight는 (1 − 정규화 거리)·(1 + 법선 코사인 유사도)/2.
- **손실 함수**: L = λ_cls·CE + λ_mask·(BCE + Dice) + λ_obj·L_obj + λ_ibl·L_ibl. λ_ibl = 0.006만 명시했고, 나머지 λ, query 수 M, NMS 임계값은 **원문 미확인**.
- **학습 설정**: NVIDIA RTX 3090 1장(단수 표현), PyTorch, batch 6, 300 epoch, 초기 lr 1e-3(본문 표기 "e^{-3}"). 추론 시간과 파라미터 수는 **원문 미확인**.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| semantic과 instance 지표(mAP, AP@0.5–0.9)를 함께 보고해, "번호는 맞는데 치아 하나가 쪼개지는" 오류를 수치로 드러냈다 | **상악 379건, 16,000점 다운샘플**이라는 작은 설정. 하악, 전체 해상도, 다른 데이터셋 실험이 없다 |
| 7개 비교 방법을 같은 데이터, 같은 조건으로 재학습해 비교 | **코드 비공개.** 재현이 어렵다 |
| 어려운 사례 부분집합(결손치, 위치 이상)을 따로 평가(Table 3) | 그 부분집합의 크기와 선정 기준이 불명확하다 |
| 경계 손실이 가볍다(경계 점에 focal CE 한 항). 다른 3D 분할 모델에 바로 붙일 수 있다 | 경계 손실 효과를 경계 전용 지표로 측정하지 않았다. mm 거리 지표가 없다. ablation 표와 본문 주장이 어긋난다(mACC) |
| 구조가 단순하다(PointMLP + 단순 query decoder) | 캡션, 절 번호, Dice 누락, 조판 오류 등 원고 완성도가 낮다. 3DTeethSeg'22 공식 지표(TLA, TSA, TIR)와 챌린지 상위 방법(ToothGroupNet 등)과의 비교가 없다 |

**재현성**: 코드 ☐ · 가중치 ☐ · 데이터 ☑ (3DTeethSeg'22 / Teeth3DS 공개, CC BY-NC-ND 4.0, 상업 이용 별도 라이선스). 다만 사용한 상악 254/125건의 목록은 공개하지 않았다(**원문 미확인**). 논문 텍스트는 arXiv 기본 라이선스(non-exclusive distribution)다.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - 코드와 가중치가 없어서 모델 자체를 가져다 쓸 수는 없다. 가져갈 것은 **설계 요소 두 가지**다. (1) 경계 점에만 거는 focal 경계 손실: 우리가 IOS 분할 모델을 학습할 때(예: Mask3D, OneFormer3D 같은 공개 query 기반 3D instance 모델을 IOS에 fine-tune할 때) 손실 한 줄로 추가해 볼 수 있다. (2) Graph Cut 후처리(거리 + 법선 edge weight): 어떤 분할 모델 출력에도 붙일 수 있는 범용 후처리다. 3DTeethSAM도 같은 Graph Cut을 쓴다.
  - **치은연(치아-잇몸 경계)이 로봇에 중요하다**: 로봇 경로 계획에서 치은연은 접근 금지선이자 작업 기준선이다. "경계 점만 따로 가중하는" 손실은 이 목적에 맞는 방향이다. 하지만 이 논문은 경계 정확도를 경계 지표로 보여주지 않았으므로, 효과는 우리가 경계 지표로 검증해야 한다.
- **주의할 점**:
  - **16,000점 다운샘플**: 일반 IOS mesh는 이보다 점이 훨씬 많다(우리 스캐너 기준 점 수는 확인 필요). 다운샘플한 점 간격으로는 mm 이하의 치은연 정밀도를 보장할 수 없다. 원 해상도로 라벨을 되돌리는 업샘플 단계(KNN 투표 등)와 그 오차를 따로 평가해야 한다.
  - **좌우 같은 클래스**: Fig. 4 정의상 좌우 대칭 치아가 같은 카테고리다. FDI(좌우 구분) 번호가 필요한 CBCT–IOS 치아별 대응에는 좌우 분리 규칙(정중선 기준)을 추가해야 한다.
  - **상악만**: 하악 성능은 알 수 없다. 하악은 혀, 구강저 등 잇몸 형태가 달라 별도 검증이 필요하다.
  - **라벨 예산**: 완전 지도학습 방법이다(상악 254건 전체 라벨). 우리처럼 라벨 예산이 작은 팀에게 "라벨 몇 건이면 되는가"에 대한 정보가 없다.
- **SAM2 / SAM3 관점**: BATISNet은 foundation model을 쓰지 않는 순수 3D 지도학습 방법이다. 라벨 예산이 작은 우리 상황에서 현실적인 조합은 다음과 같다. ① SAM 계열([3DTeethSAM](../2026/2026_Lu_3DTeethSAM.md)은 SAM2 adapter 학습, [TSegAgent](../2026/2026_TSegAgent.md)는 SAM3 zero-shot)로 IOS 사전 라벨을 만든다. ② 사람이 경계를 수정한다. ③ 수정된 라벨로 BATISNet 같은 경량 3D 모델을 학습한다. 3D 모델은 추론이 빠르고 렌더링 시점의 가림(occlusion) 문제가 없어서, 로봇 쪽 실시간 처리에는 2D 다시점 방식보다 유리할 수 있다. 다만 이 장점은 이 논문에서 추론 시간을 보고하지 않아 **추정**일 뿐이다.
- **다음 액션**:
  - [ ] 우리 IOS 분할 실험 손실 함수에 "경계 점 focal CE" 항을 넣은 경우와 뺀 경우를 비교(경계 IoU와 치은연 표면 거리 mm로 평가) — 담당자 미정 — 기한 미정
  - [ ] 원 해상도 IOS와 16k 다운샘플 사이 라벨 업샘플 오차(경계 거리) 측정 — 담당자 미정 — 기한 미정
  - [ ] 저자에게 코드 공개 여부 문의(교신저자 이메일은 논문에 있음) — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../2022/2022_BenHamadou_Teeth3DS.md) | 데이터 출처(같은 데이터) |
| [3DTeethSeg'22 Challenge (Ben-Hamadou et al., 2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 실험 데이터(논문이 인용한 [1]). 챌린지 공식 지표와 상위 방법은 이 논문에서 비교하지 않음 |
| [MeshSegNet (Lian et al., 2020)](../2020/2020_Lian_MeshSegNet.md) | 선행 semantic 분할 계열. BATISNet은 Lian et al.의 "MeshSNet"(end-to-end tooth labeling)을 [14]로 인용하고, Graph Cut 후처리의 출처 중 하나로 든다. 그 [14]가 TMI 2020 MeshSegNet과 같은 논문인지는 이 리뷰에서 확인하지 않았다 |
| [TSGCNet (Zhang et al., 2021)](../2021/2021_Zhang_TSGCNet.md) | 비교 대상(semantic 중 최강, mIoU 82.47) |
| [TSegNet (Cui et al., 2021)](../2020/2020_Cui_TSegNet.md) | 선행 instance 방법(centroid 기반 2단계). BATISNet이 "proposal 의존"이라고 비판한 계열 |
| [MaskMCNet (Zanjani et al., 2021)](../2021/2021_Zanjani_MaskMCNet.md) | 선행 instance 방법(box proposal 기반). 같은 비판 대상 |
| [TSegFormer (Xiong et al., 2023)](../2023/2023_Xiong_TSegFormer.md) | 곡률 기반 경계 손실. BATISNet 경계 손실의 대조군 |
| [Xu et al. 2019 — Tooth Seg & Labeling](../2018/2018_Xu_ToothSegLabeling.md) | 초기 IOS 딥러닝 분할 + 경계 처리 |
| [CrossTooth (2025)](2025_CrossTooth.md) | 동시기 경계 보존 IOS 분할(CVPR 2025) |
| [3DTeethSAM (Lu et al., 2025)](../2026/2026_Lu_3DTeethSAM.md) | 동시기 연구. SAM2 + 다시점 2D. 같은 Graph Cut 후처리. 두 논문 사이 직접 비교는 없음 |
| [TSegAgent (2026)](../2026/2026_TSegAgent.md) | zero-shot SAM3 노선. 라벨 없는 사전 라벨 생성기로 BATISNet류 3D 모델 학습 데이터를 만드는 조합 후보 |
| [PointGroup (Jiang et al., 2020)](../2020/2020_Jiang_PointGroup.md) · [SoftGroup (Vu et al., 2022)](../2022/2022_Vu_SoftGroup.md) | 범용 3D instance 분할의 grouping 계열. BATISNet은 이 계열이 아니라 query 계열 |
| [Mask3D (Schult et al., 2023)](../2023/2023_Schult_Mask3D.md) · [OneFormer3D (Kolodiazhnyi et al., 2024)](../2024/2024_Kolodiazhnyi_OneFormer3D.md) | **같은 설계 계열(query → mask)의 범용 3D 방법.** BATISNet은 Mask2Former/OneFormer를 인용하지만 이들 3D 버전과 비교하지는 않았다. 공개 코드가 있는 이쪽이 우리 실험의 출발점으로 더 현실적이다 |
| [SegDINO3D (2025)](../2026/2026_SegDINO3D.md) | 2D foundation feature를 3D instance 분할에 넣는 범용 방법. BATISNet backbone 대체 후보 |
