# [3DTeethSAM] 3DTeethSAM: Taming SAM2 for 3D Teeth Segmentation

> **한 줄 요약**: IOS 치아 mesh를 7개 정도의 고정 시점 2D 이미지로 렌더링하고, SAM2(Hiera-L) 가중치는 얼린 채 가벼운 adapter 3개(자동 prompt 생성, mask 정제, 치아 번호 분류)와 DGAP 플러그인만 학습해 2D에서 분할한 뒤, 다수결 투표와 Graph Cut으로 3D에 되돌려서 Teeth3DS 공식 테스트셋 600건에서 T-mIoU 91.90%를 기록했다. 비교 표의 차순위인 ToothGroupNet은 90.16%이고, 사랑니 IoU는 83.29%(ToothGroupNet 68.2%)다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Zhiguo Lu¹, Jianwen Lou¹\*(교신) 외 4명 (Mingjun Ma², Hairong Jin³, Youyi Zheng³, Kun Zhou³) · ¹Zhejiang University School of Software Technology, ²Tianjin University College of Intelligence and Computing, ³Zhejiang University State Key Lab of CAD&CG |
| 학회/저널 · 연도 | **AAAI 2026**: Proceedings of the AAAI Conference on Artificial Intelligence 40(9), pp. 7609–7617, DOI 10.1609/aaai.v40i9.37702, 출판일 2026-03-14(Crossref 기준). arXiv v1은 2025-12-12에 올라왔다(comments: "Accepted by AAAI 2026"). 정식 게재 연도 기준으로 **2026 폴더**에 둔다. GitHub README에는 "AAAI 2026, oral"이라고 적혀 있다(oral 여부는 AAAI 측 자료로 확인하지 못함) |
| 링크 | [Paper (AAAI OJS)](https://ojs.aaai.org/index.php/AAAI/article/view/37702) · [AAAI PDF](https://ojs.aaai.org/index.php/AAAI/article/download/37702/41664) · [arXiv 2512.11557](https://arxiv.org/abs/2512.11557) · [arXiv HTML](https://arxiv.org/html/2512.11557v1) · [Code](https://github.com/Crisitofy/3DTeethSAM) (**LICENSE 파일 없음**) · [Data: Teeth3DS+ (OSF)](https://osf.io/xctdy/) |
| 태스크 | IOS 치아 분할 + 치아 번호 부여. vertex마다 17개 클래스(치아 16개 + 잇몸 배경) 중 하나를 붙인다. 한 악궁 안에서 각 번호가 하나의 instance가 된다 |
| 대상 구조 | 상악 또는 하악 IOS mesh 한 개의 치관과 잇몸. 치근 정보는 IOS에 없으므로 대상이 아님 |
| 데이터 | Teeth3DS(3DTeethSeg'22 벤치마크): 환자 900명, 고해상도 IOS 1,800건(상·하악). 공식 분할 학습 1,200 / 테스트 600. 데이터 라이선스는 CC BY-NC-ND 4.0(상업 이용은 별도 계약) |
| 핵심 지표 | Teeth3DS 테스트: OA 95.48 · T-mIoU 91.90 · B-IoU 70.05 · Dice 94.33 (Table 1, 단위 %) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#IOS` `#tooth-segmentation` `#SAM2` `#foundation-model-adaptation` `#multi-view-rendering` `#2D-to-3D-lifting` `#adapter` `#deformable-attention` `#Teeth3DS` `#AAAI2026`

---

## 1. 3줄 요약

1. **문제** — 기존 IOS 치아 분할 방법(PointNet++, TSGCNet, TSRNet 등)은 mesh나 point cloud 위에서 3D 네트워크를 처음부터 학습한다. 그래서 고해상도 mesh로 확장하기 어렵고, 라벨 데이터가 부족해 사랑니 같은 희귀 치아에서 약하다. 반대로 SAM2는 대규모 2D 사전학습의 이점이 있지만 2D 모델이고, 사람이 prompt를 줘야 하며, 클래스를 구분하지 못한다(class-agnostic).
2. **방법** — mesh를 고정 시점들에서 512×512로 렌더링하고, SAM2는 얼린 채 다음 네 가지만 학습한다. ① DETR식 query 16개로 prompt embedding을 자동 생성하는 PEG, ② UNet 구조의 Mask Refiner, ③ 치아 번호 분류기, ④ image encoder 3단계에 넣은 DGAP. 2D 결과는 시점 간 다수결 투표로 vertex에 되돌리고 Graph Cut으로 다듬는다.
3. **결과** — Teeth3DS에서 T-mIoU 91.90%로, 비교 표의 11개 방법 중 가장 높다(차순위 ToothGroupNet 90.16%). 사랑니(T8/16) IoU는 83.29%로 ToothGroupNet 68.2%보다 15.09점 높다.

## 2. 그림으로 보는 논문

> 그림 링크는 arXiv HTML의 figure anchor다. 쪽 번호는 arXiv PDF 기준이다(9쪽). AAAI PDF는 자동 접근이 차단돼(OJS bot 차단) 쪽 배치를 확인하지 못했다. 다만 AAAI 판도 7609–7617, 즉 9쪽이다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: IOS mesh 1개<br/>상악 또는 하악, 원 해상도<br/>downsampling 없음"] --> N["정규화<br/>중심을 원점으로, 치관이 위를 향하게 회전"]
    N --> R["다시점 렌더링<br/>512x512 RGB<br/>정면·후면·측면 여러 시점<br/>repo 기본값 7 views"]
    R --> E["SAM2 image encoder<br/>Hiera-L, 가중치 동결<br/>+ DGAP: 3단계 global attention 블록"]
    E --> P["Prompt Embedding Generator<br/>Transformer decoder, query 16개<br/>+ 치아 존재 confidence"]
    E --> D["SAM2 mask decoder, 동결<br/>16채널 coarse mask"]
    P --> D
    D --> MR["Mask Refiner<br/>UNet, 3-stream 입력<br/>이미지 + coarse mask + image embedding"]
    E --> MC["Mask Classifier<br/>Transformer decoder, query 16개<br/>17-class: 치아 16 + 배경"]
    MR --> L["2D에서 3D로 lifting<br/>투영을 역으로 따라가 vertex에 라벨 부여<br/>시점 간 최빈값 투표"]
    MC --> L
    L --> G["Graph Cut 후처리<br/>구멍 메우기, 경계 보정"]
    G --> O["출력: vertex별 치아 번호<br/>치아 16 + 잇몸"]
```

학습되는 부분은 PEG, Mask Refiner, Mask Classifier, DGAP뿐이다. SAM2의 encoder와 decoder는 그대로 둔다. 손실은 Hungarian matching 뒤에 λ_MC·L_MC + λ_PEG·L_PEG + λ_MR·L_MR로 계산한다(식 2–5).

### 2.2 핵심 Figure 해설

#### Fig. 1 — 3DTeethSAM 파이프라인 ([원문 보기](https://arxiv.org/html/2512.11557v1#S0.F1), [arXiv PDF p.2](https://arxiv.org/pdf/2512.11557v1#page=2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 3D mesh에서 출발해 렌더링 뷰, SAM2 adaptation, coarse 2D mask, refined 2D mask, 2D-to-3D lifting을 거쳐 3D 결과에 이르는 전 과정 | 불꽃 아이콘은 학습 대상(PEG, Mask Classifier, Mask Refiner, DGAP), 눈송이 아이콘은 동결된 SAM2다. 가운데 coarse mask 격자는 행이 view, 열이 채널(치아 1–16)이다 | **SAM2는 한 번도 fine-tune하지 않는다.** 바깥에 붙인 adapter만으로 자동 prompt, 번호 분류, 경계 정제를 해결한다. 채널 순서를 번호로 그대로 쓰지 않고 별도 분류기가 채널마다 번호를 붙인다 |

#### Fig. 2 · Fig. 3 — DGAP 구조와 효과 ([Fig. 2](https://arxiv.org/html/2512.11557v1#Sx3.F2), [Fig. 3](https://arxiv.org/html/2512.11557v1#Sx3.F3), [arXiv PDF p.4](https://arxiv.org/pdf/2512.11557v1#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 2: Offset Net이 참조점 grid를 변형하는 DGAP 구조. Fig. 3: (a) 렌더링 이미지, (b) DGAP 적용 후 attention heatmap, (c) 치아 모양을 따라 변형된 sampling point | Fig. 3(c)에서 sampling point가 배경 대신 치열 위로 모인다 | Deformable attention(Xia et al. 2022)을 바꿔서 **Q·K·V를 모두** 변형된 feature map에서 만들고, 변형 전 feature와 skip connection으로 합친다. 기존 블록 앞에 끼우는 plug-and-play 모듈이라 encoder 내부 구현은 건드리지 않는다 |

#### Fig. 4 — 방법별 정성 비교 ([원문 보기](https://arxiv.org/html/2512.11557v1#Sx3.F4), [arXiv PDF p.6](https://arxiv.org/pdf/2512.11557v1#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 5개 사례에서 원본 mesh, TSRNet, CBANet, TeethGNN, ISBNet, ToothGroupNet, DilatedSegNet, Ours, GT를 비교한다. 본문은 사례를 치아 밀집(crowding), 맹출 중 치아, 무치악 부위, 복잡한 잇몸, 전체 악궁으로 설명한다 | 색이 치아 번호다. 빨간 점선 타원이 비교 지점이다 | 비교 방법들에서는 한 치아 안에 두 색이 섞이거나(번호 혼동), 잇몸으로 라벨이 새거나, 이웃 치아와 합쳐지는 오류가 보인다. Ours는 타원 영역에서 GT와 가장 가깝다. 단 그림 캡션은 "Visual comparison of different methods" 한 줄이고, 사례 설명은 본문에만 있다 |

#### Fig. 5 — DGAP 유무에 따른 학습 loss 곡선 ([원문 보기](https://arxiv.org/html/2512.11557v1#Sx4.F5), [arXiv PDF p.6](https://arxiv.org/pdf/2512.11557v1#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Teeth3DS 학습 loss. 파랑은 DGAP 있음, 주황은 DGAP 없음 | x축은 학습 진행, y축은 loss | DGAP가 있으면 더 빨리 수렴하고 최종 loss도 더 낮다. 저자는 DGAP가 정확도와 학습 효율을 함께 올린다고 주장한다. 다만 수렴 시간을 숫자(시간, epoch)로는 제시하지 않았다 |

#### Fig. 6 — Mask Classifier ablation 정성 결과 ([원문 보기](https://arxiv.org/html/2512.11557v1#Sx4.F6), [arXiv PDF p.7](https://arxiv.org/pdf/2512.11557v1#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 분류기가 있을 때와 없을 때의 결과 | 빨간 타원이 분류기가 번호를 바로잡은 곳이다 | 채널 인덱스를 번호로 그대로 쓰면, 특히 결손치가 있을 때 채널과 번호가 어긋난다. 별도 분류기(배경 클래스 포함 17-way)가 이를 해결한다. 형태가 비슷한 이웃 치아에서 효과가 크다 |

**실패 사례**: 논문은 **자기 방법의 실패 사례를 따로 보여주지 않는다.** 확인할 수 있는 약점은 다음과 같다. (1) PEG를 빼고 GT 마스크 중심점을 point prompt로 주면 T-mIoU가 52.46%로 무너진다(Table 2). 즉 바닐라 SAM2에 점 prompt만 주는 방식은 이 과제에서 쓸 수 없다. (2) 최고 성능에서도 B-IoU가 70.05%다. 치아-치아, 치아-잇몸 경계 근처 vertex의 약 30%는 IoU 기준으로 틀린다. (3) 렌더링 시점에서 보이지 않는 vertex(깊은 치간부, 언더컷)는 2D 투표에 참여하지 못한다. 이런 vertex는 Graph Cut에 의존하는데, 그 영향을 정량화하지 않았다. (4) 사랑니 IoU 83.29%는 다른 치아(89–94%)보다 여전히 낮다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Teeth3DS 테스트셋 T-mIoU (Table 1, %):

```mermaid
xychart-beta
    title "Table 1 Teeth3DS T-mIoU (%)"
    x-axis ["TSegNet", "iMeshSegNet", "PT", "TSGCNet", "DGCNN", "IsbNet", "TeethGNN", "DilatedSegNet", "TSRNet", "CBAnet", "ToothGroupNet", "3DTeethSAM"]
    y-axis "T-mIoU (%)" 50 --> 95
    bar [59.81, 67.65, 71.52, 79.79, 80.08, 81.01, 83.89, 86.55, 86.56, 86.77, 90.16, 91.90]
```

사랑니 T8/16 IoU (Table 1, %): 대규모 2D 사전학습이 희귀 클래스에서 가장 큰 차이를 낸다.

```mermaid
xychart-beta
    title "Table 1 wisdom tooth T8/16 IoU (%)"
    x-axis ["iMeshSegNet", "TSegNet", "PT", "IsbNet", "TSGCNet", "DGCNN", "DilatedSegNet", "TeethGNN", "ToothGroupNet", "TSRNet", "CBAnet", "3DTeethSAM"]
    y-axis "IoU (%)" 0 --> 90
    bar [0.00, 0.00, 2.27, 26.75, 34.23, 52.42, 62.49, 66.54, 68.2, 70.82, 76.88, 83.29]
```

### 3.2 핵심 수치 표

지표 정의(본문): OA는 vertex 단위 정확도, T-mIoU(표의 Tall)는 치아 instance별 IoU의 평균, B-IoU(표의 Ball)는 경계 vertex(k=10 이웃 안에 다른 라벨이 있는 vertex)만으로 계산한 IoU, Dice는 전체 영역 겹침이다. 3DTeethSeg'22 챌린지 공식 지표(TLA·TSA·TIR)는 보고하지 않는다.

Table 1 — Teeth3DS 테스트셋 (%), 표에 실린 순서:

| 방법 | OA ↑ | T-mIoU ↑ | B-IoU ↑ | Dice ↑ | T8/16 IoU | 비고 |
| --- | --- | --- | --- | --- | --- | --- |
| iMeshSegNet (Wu et al. 2022) | 82.45 | 67.65 | 26.31 | 77.58 | 00.00 | mesh |
| TSegNet (Cui et al. 2021) | 78.22 | 59.81 | 28.00 | 67.35 | 00.00 | instance 2단계 |
| TeethGNN (Zheng et al. 2022) | 90.96 | 83.89 | 48.49 | 88.46 | 66.54 | GNN |
| TSRNet (Jin et al. 2024) | 92.87 | 86.56 | 51.11 | 90.91 | 70.82 | 같은 그룹(Zheng, Zhou) |
| ToothGroupNet (Ben-Hamadou et al. 2023) | 95.19 | 90.16 | 69.30 | 92.88 | 68.2 | 3DTeethSeg'22 우승팀 방법 |
| TSGCNet (Zhang et al. 2021) | 89.84 | 79.79 | 36.98 | 86.73 | 34.23 | two-stream GCN |
| IsbNet (Ngo et al. 2023) | 91.53 | 81.01 | 39.61 | 87.65 | 26.75 | 범용 3D instance seg |
| DGCNN (Wang et al. 2019) | 90.21 | 80.08 | 28.60 | 87.27 | 52.42 | point cloud |
| CBAnet (Jin et al. 2025) | 92.81 | 86.77 | 50.81 | 91.16 | 76.88 | 같은 그룹 |
| PT (Zhao et al. 2021a) | 86.15 | 71.52 | 29.22 | 78.84 | 2.27 | Point Transformer |
| DilatedSegNet (Krenmayr et al. 2024) | 93.40 | 86.55 | 51.57 | 91.26 | 62.49 | mesh |
| **3DTeethSAM** | **95.48** | **91.90** | **70.05** | **94.33** | **83.29** | SAM2 + adapter |

치아군별 IoU(T1/9 … T8/16)에서도 3DTeethSAM이 8개 군 모두 가장 높다(93.28 / 93.36 / 93.16 / 93.79 / 91.65 / 90.73 / 89.10 / 83.29). 표에서 직접 대조해 확인했다.

**표와 본문의 불일치 메모**:
- 본문은 비교 대상이 "PointNet++, DGCNN, MeshSegNet, iMeshSegNet, TeethGNN, TSGCNet, TSRNet, ToothGroupNet" 등이라고 쓰지만, Table 1에는 **PointNet++와 MeshSegNet이 없다**. 대신 TSegNet, IsbNet, CBAnet, PT, DilatedSegNet이 있다. 개수(11개)는 맞다.
- 비교 수치를 저자가 재학습해 얻었는지, 문헌에서 가져왔는지 밝히지 않았다(**원문 미확인**). 공식 분할(1,200/600)을 따랐다고만 적었다.
- 초록은 "3DTeethSeg benchmark", 본문은 "Teeth3DS"라고 부른다. 같은 데이터다.
- "trainable parameter가 더 적다"고 주장하지만 파라미터 수는 제시하지 않았다.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 2 (Teeth3DS, 전체 모델에서 하나씩 제거):

| 제거·변경한 구성요소 | 성능 변화 (OA / T-mIoU / B-IoU / Dice) | 해석 |
| --- | --- | --- |
| 전체 모델 | 95.48 / 91.90 / 70.05 / 94.33 | 기준 |
| DGAP 제거 | 94.87 / 90.61 / 66.64 / 93.45 | T-mIoU −1.29, **B-IoU −3.41**. 경계 정확도에 가장 큰 기여. 수렴도 느려진다(Fig. 5) |
| **PEG 제거** (GT 마스크 중심점을 point prompt로 사용) | 76.52 / **52.46** / 28.17 / 58.88 | **T-mIoU −39.44.** GT로 만든 "이상적인" 점 prompt보다 학습된 prompt embedding이 압도적으로 낫다. 바닐라 SAM2 + 점 prompt로는 이 과제가 안 된다는 뜻 |
| Mask Refiner 제거 | 95.13 / 91.10 / 68.43 / 93.67 | T-mIoU −0.80, B-IoU −1.62 |
| Mask Classifier 제거 (채널 = 번호 고정) | 95.21 / 91.31 / 67.56 / 93.98 | T-mIoU −0.59, B-IoU −2.49. 결손치에서 채널-번호가 어긋나는 문제 |

본문에 나온 감소폭(−39.44, −1.29, −3.41, −0.80, −1.62, −0.59, −2.49)은 모두 표의 값과 계산이 맞는다. 렌더링 시점 수, 해상도(512 이외), lifting 투표 방식, Graph Cut 유무에 대한 ablation은 **없다**.

## 4. 방법 핵심

- **입력/출력**: 상악 또는 하악 IOS mesh 한 개(원 해상도) → vertex별 17-class 라벨(치아 16 + 잇몸). 학습 시 GT 라벨도 같은 시점에서 16채널 mask map으로 렌더링한다.
- **백본**: SAM2 Hiera-L(동결). repo 설정은 `sam2.1_hiera_large.pt`, 즉 SAM2.1이다. 논문 본문은 "SAM2 (Hiera-L)"라고만 적었다.
- **핵심 아이디어**:
  1. **3D 문제를 2D foundation model 문제로 바꾼다.** 렌더링 → 2D 분할 → 투영을 역으로 따라가 투표. 3D 네트워크를 처음부터 학습할 필요가 없다.
  2. **자동 prompt(PEG)**: DETR식 learnable query 16개를 Transformer decoder로 SAM2 prompt embedding으로 바꾼다. query마다 confidence를 같이 내서 결손치를 처리한다.
  3. **번호 분류의 분리(Mask Classifier)**: 같은 구조의 decoder와 MLP·softmax로 query마다 17-class(배경 포함)를 예측한다. 채널 인덱스와 번호를 분리한다.
  4. **DGAP**: Hiera 3단계의 global attention 블록마다 deformable sampling을 추가한다. Q·K·V를 모두 변형된 map에서 만들고, 원래 feature와 skip connection으로 합친다.
- **손실 함수**: L_total = 1.0·L_MC + 1.0·L_PEG + 2.0·L_MR. L_MC는 17-class CE(matched pair), L_PEG는 BCE + Dice + confidence, L_MR는 17-class CE + Dice + boundary loss(Sobel gradient의 L1). sub-loss 가중치는 "standard practice"라고만 적었다(**원문 미확인**).
- **학습 설정**: NVIDIA RTX 4090(장수 미기재), AdamW lr 2e-4, cosine + 5 epoch warm-up, 100 epoch, batch 4, mixed precision. 본문은 "end-to-end"라고 쓰지만, GitHub README는 2단계 학습(1단계 기본 30 epoch → 1단계 best에서 이어서 100 epoch까지)을 안내한다.
- **렌더링 시점 수**: 본문은 "정면, 후면, 여러 측면, 정확도와 계산량을 고려해 경험적으로 설정"이라고만 적었다. 정확한 수는 논문에서 **원문 미확인**이다. 공개 코드 기본값은 `num_views 7`이다.
- **추론 시간·메모리**: 보고하지 않음(**원문 미확인**).

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| SAM2를 동결하고 adapter만 학습하는 parameter-efficient 설계. 2D 사전학습 덕분에 희귀 클래스(사랑니)에서 +15점 | 평가가 **Teeth3DS 하나**뿐이다. 다른 스캐너나 기관, 석고 모델에 대한 일반화 실험이 없다. 후속 연구 TSegAgent가 자체 데이터로 재평가했을 때 TLA가 70.98로 크게 떨어졌다([TSegAgent 리뷰](../2026/2026_TSegAgent.md) Table 1) |
| 원 해상도 mesh를 downsampling 없이 처리한다. 렌더링 해상도만 정하면 된다 | 경계 정확도(B-IoU 70%)가 여전히 낮다. mm 단위 거리 지표(HD, ASSD)가 없다 |
| 공식 분할에서 11개 방법과 비교하고, 치아군별 IoU까지 공개 | 비교 수치의 출처(재학습 여부)를 밝히지 않았다. 본문과 표의 비교 대상 목록이 다르다 |
| 코드, 학습·추론 스크립트, 체크포인트(Google Drive) 공개 | **repo에 LICENSE가 없다.** 법적으로는 별도 허락 없이 재사용, 수정, 재배포할 권리가 없다. 체크포인트는 CC BY-NC-ND 데이터로 학습했다 |
| ablation이 명확하다. 특히 "GT 점 prompt로도 52%"라는 결과는 SAM 계열을 쓰려는 팀에게 중요한 음성 결과다 | 자기 방법의 실패 사례, 시점 수, Graph Cut 기여, 추론 시간 분석이 없다 |

**재현성**: 코드 ◐ (공개됐지만 **LICENSE 없음**, 2026-12-10 GitHub API 확인 기준 `license: null`) · 가중치 ☑ (Google Drive, SAM2.1 Hiera-L 원본과 3DTeethSAM 체크포인트. 이용 조건 명시 없음) · 데이터 ☑ (Teeth3DS, CC BY-NC-ND 4.0, 상업 이용은 별도 라이선스). 기반 모델 SAM2 코드와 가중치는 Apache-2.0이다.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **IOS 치아·잇몸 분할의 강한 기준선.** 공개 체크포인트로 우리 IOS 몇 건에 추론해 보면, 치아 번호가 붙은 치관 영역과 잇몸 경계를 바로 얻는다. CBCT–IOS 정합에서는 IOS 치관과 CBCT 치아 분할([ToothSeg](../../cbct/2025/2025_ToothSeg.md))을 **번호 단위로 대응**시켜 초기 정합(치아별 centroid 대응)과 ICP 대상 영역 제한(잇몸 제외)에 쓸 수 있다.
  - **라벨 예산 관점**: SAM2를 얼리고 adapter만 학습하는 구조라, 우리 데이터 소량(수십 건)으로 adapter만 fine-tune하는 시나리오가 3D 네트워크 전체 학습보다 현실적이다. 다만 논문은 학습 데이터 양을 줄인 실험(few-shot 곡선)을 **하지 않았다.** 몇 건이면 충분한지는 우리가 직접 재야 한다.
  - **음성 결과도 중요하다**: GT 중심점을 point prompt로 줘도 T-mIoU 52%다. "SAM2에 치아마다 점만 찍어 주면 zero-shot으로 된다"는 기대는 이 결과로 보아 접는 게 맞다. 사람이 클릭하는 반자동 라벨링 도구로 SAM2를 쓸 때도, 점 prompt보다는 box나 mask prompt, 혹은 클릭 후 수정 루프를 전제로 해야 한다.
- **주의할 점**:
  - **라이선스**: 3DTeethSAM 코드에 라이선스가 없어서 사내 제품 코드에 넣을 수 없다. 연구 내부 검증용으로만 쓰고, 제품화하려면 저자에게 허락을 받거나 논문 기술을 바탕으로 SAM2(Apache-2.0) 위에 다시 구현해야 한다. 공개 체크포인트는 Teeth3DS(CC BY-NC-ND 4.0)로 학습했으므로 상업 목적 사용은 데이터 라이선스 측면에서도 문제가 된다. Teeth3DS 상업 라이선스는 별도 문의 대상이다.
  - **경계 정밀도**: B-IoU 70%이고 mm 오차는 보고되지 않았다. 로봇 경로 계획에서 잇몸 경계(치은연)를 안전 마진의 기준선으로 쓰려면 mm 단위 오차를 우리가 직접 측정해야 한다. 2D 투영 기반이라 치간 깊은 곳이나 언더컷처럼 렌더링에서 가려지는 vertex는 Graph Cut 보간에 의존한다는 점도 경로 계획에 불리하다.
  - **도메인 갭**: Teeth3DS만으로 평가했다. 후속 연구의 재평가에서 자체 데이터(주로 석고 모델 스캔) TLA가 70.98까지 떨어졌다. 우리 스캐너와 환자군에서는 성능이 크게 다를 수 있다.
  - 렌더링 시점이 정면, 후면, 측면으로 고정돼 있어 스캔의 좌표계 정규화(치관이 위를 향하도록)가 전제다. 우리 스캐너 출력의 좌표계가 다르면 정규화 단계를 추가해야 한다.
- **SAM2 / SAM3 관점**: 3DTeethSAM은 zero-shot이 아니다. SAM2 위에 adapter를 **지도학습**한 방법이다. 같은 다시점 렌더링 아이디어를 학습 없이 SAM3 text prompt("tooth")로 바꾼 것이 [TSegAgent](../2026/2026_TSegAgent.md)다. 우리 입장에서 경로는 둘이다. (a) 라벨 일부로 3DTeethSAM식 adapter를 학습한다(SAM2, Apache-2.0이라 라이선스가 단순함). (b) TSegAgent식으로 SAM3를 zero-shot으로 써서 사전 라벨을 만들고 사람이 수정한다(SAM3는 Meta 자체 "SAM License"라 조건 검토 필요). 두 방법을 같은 우리 데이터로 비교하는 것이 가장 정직한 다음 단계다.
- **다음 액션**:
  - [ ] 공개 체크포인트로 우리 IOS 10–20건(상·하악)을 추론하고, 번호 오류·치아 병합·잇몸 누수 사례를 정리 — 담당자 미정 — 기한 미정
  - [ ] 같은 사례에서 치은연 경계의 mm 오차(예측 경계와 GT 경계 사이 표면 거리)를 측정하는 평가 스크립트 작성 — 담당자 미정 — 기한 미정
  - [ ] 저자에게 코드 라이선스 문의(연구, 상업 이용 범위) — 담당자 미정 — 기한 미정
  - [ ] 우리 데이터 10 / 30 / 100건으로 adapter만 fine-tune했을 때의 학습 곡선 측정(라벨 예산 산정용) — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../2022/2022_BenHamadou_Teeth3DS.md) | 평가 데이터셋 |
| [3DTeethSeg'22 Challenge (Ben-Hamadou et al., 2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 벤치마크와 비교 대상 ToothGroupNet(챌린지 우승팀 방법)의 출처 |
| [MeshSegNet (Lian et al., 2020)](../2020/2020_Lian_MeshSegNet.md) | 선행 연구. 본문에서 언급하지만 Table 1에는 후속작 iMeshSegNet만 있다 |
| [TSegNet (Cui et al., 2021)](../2020/2020_Cui_TSegNet.md) | 비교 대상(T-mIoU 59.81). centroid 기반 2단계 instance 분할 |
| [TSGCNet (Zhang et al., 2021)](../2021/2021_Zhang_TSGCNet.md) | 비교 대상(T-mIoU 79.79) |
| [TSegFormer (Xiong et al., 2023)](../2023/2023_Xiong_TSegFormer.md) | 관련 연구로 언급(Transformer + geometry guidance). Table 1 비교는 없음 |
| [CrossTooth (2025)](../2025/2025_CrossTooth.md) | 동시기 IOS 분할 연구. 3DTeethSAM과 직접 비교는 없고, TSegAgent가 둘을 같은 표에서 비교 |
| [BATISNet (2025)](../2025/2025_BATISNet.md) | 동시기 연구. 3D point cloud에서 Mask2Former식 query instance 분할 + 경계 손실. 3DTeethSAM의 "2D foundation model" 노선과 대조되는 "3D 지도학습" 노선 |
| [TSegAgent (2026)](../2026/2026_TSegAgent.md) | **후속, 비교 연구.** 같은 다시점 렌더링 아이디어를 학습 없는 SAM3 + VLM agent로 바꿨다. 3DTeethSAM을 재평가해 Teeth3DS mIoU 92.03, 자체 데이터 mIoU 81.42 / TLA 70.98을 보고했다 |
| [MaskMCNet (Zanjani et al., 2021)](../2021/2021_Zanjani_MaskMCNet.md) | IOS instance 분할의 초기 proposal 기반 방법 |
| [Mask3D (Schult et al., 2023)](../2023/2023_Schult_Mask3D.md) | 3DTeethSAM의 PEG·Mask Classifier와 같은 "learnable query → mask + class" 패턴을 3D point cloud에서 직접 쓰는 범용 방법 |
| [3D-U-SAM (Zhang et al., 2023)](../../cbct/2023/2023_Zhang_3D-U-SAM.md) | CBCT 쪽 SAM 적응 사례. 3D 볼륨에 SAM을 붙이는 다른 방식과 대조 |
| [ToothSeg (2025)](../../cbct/2025/2025_ToothSeg.md) | CBCT 치아 instance + FDI 번호. IOS 번호 분할과 결합하면 CBCT–IOS 치아 단위 정합이 가능 |
