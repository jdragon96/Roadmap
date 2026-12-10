# [ToothSeg] ToothSeg: Robust Tooth Instance Segmentation and Numbering in CBCT using Deep Learning and Self-Correction

> **한 줄 요약**: nnU-Net 두 개(FDI 번호용 semantic branch + border-core instance branch)를 따로 학습한 뒤, 확률 기반 self-correction(merged 치아 분할, false positive 제거, 동적계획법으로 치열 번호 순서 최적화)으로 합쳐서, 1,282건 다기관 CBCT에서 multiclass panoptic Dice 89.32(차순위 대비 +4.20)를 달성하고 코드·체크포인트를 공개했다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Niels van Nistelrooij\*, Lars Krämer\* (공동 1저자) 외 9명 (Steven Kempers, Michel Beyer, Federico Bolelli, Tong Xi, Stefaan Bergé, Max Heiland, Klaus H. Maier-Hein, Shankeeth Vinayahalingam†, Fabian Isensee†) · Radboudumc(구강악안면외과), DKFZ Helmholtz Imaging / Medical Image Computing, Charité Berlin, University Hospital Basel, University of Modena and Reggio Emilia |
| 학회/저널 · 연도 | IEEE Journal of Biomedical and Health Informatics (JBHI), DOI 10.1109/JBHI.2025.3650444 (DOI·저자 GitHub 기준 2025). 권·호·쪽: **원문 미확인** (검색 결과에 vol. 30, no. 8, 2026 표기가 있으나 출판사 페이지로 확인 못함) |
| 링크 | [Paper (DOI)](https://doi.org/10.1109/jbhi.2025.3650444) · [저자 PDF (federicobolelli.it)](https://federicobolelli.it/media/publications/pdfs/2025JBHI.pdf) · [저자 PDF (UNIMORE IRIS)](https://iris.unimo.it/retrieve/e043fae6-78bc-46da-a4c6-dd32c84641a2/2025JBHI.pdf) · arXiv: 없음(찾지 못함) · [Code](https://github.com/MIC-DKFZ/ToothSeg) (Apache-2.0) · [체크포인트 (Zenodo 14893540)](https://zenodo.org/records/14893540) · [Data: ToothFairy2](https://ditto.ing.unimore.it/toothfairy2/) |
| 태스크 | CBCT 치아 instance segmentation + FDI 번호 부여 (32개 영구치) |
| 대상 구조 | 치아(영구치 32개)만. 유치 제외. 악골·하치조관은 대상 아님 |
| 데이터 | ① 자체 데이터 1,282건(25개 이상 장비, voxel 0.12–0.4 mm 이상, FOV 240–2500 cm³ 이상, 비공개·요청 시 제공 가능), 학습 903 / 테스트 379 ② ToothFairy2 공개 데이터 480건(단일 장비), 70:30 무작위 분할 |
| 핵심 지표 | 자체 테스트셋: TP Dice 94.23 · multiclass instance F1 94.80 · multiclass panoptic Dice 89.32 (Table II). ToothFairy2: 96.60 · 93.50 · 90.32 (Table III) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#CBCT` `#tooth-instance-segmentation` `#FDI-numbering` `#nnU-Net` `#border-core` `#self-correction` `#dynamic-programming` `#ToothFairy2` `#open-source`

---

## 1. 3줄 요약

1. **문제** — 기존 CBCT 치아 분할·번호 방법은 detect-then-segment 다단계라 앞 단계 오류가 누적되고, 작은 VOI만 봐서 번호 판단에 필요한 문맥이 부족하며, 금속 아티팩트·결손치·다른 장비에서 일반화가 약하다. 33-class semantic 분할만 쓰면 치아가 여러 번호로 쪼개지거나(splitter) 두 치아가 한 번호로 합쳐진다(merger).
2. **방법** — 전체 볼륨에 대해 (a) 큰 문맥(0.3 mm, 256³)으로 번호를 맞히는 semantic branch와 (b) 고해상도(0.2 mm, 192³)로 경계를 정확히 그리는 border-core instance branch를 독립 학습하고, 두 출력을 확률적으로 대조해 서로의 오류를 고친다(self-correction).
3. **결과** — 최적화된 semantic-only 모델 대비 TP Dice 93.6% → 94.3%, multiclass instance F1 94.2% → 95.5%(초록, Table IV). 자체 데이터·ToothFairy2 모두에서 재구현한 4개 SOTA보다 높다.

## 2. 그림으로 보는 논문

> JBHI 원문은 HTML figure anchor를 쓸 수 없어 저자 공개 PDF의 페이지(`#page=N`)로 링크했다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 전체 CBCT 볼륨<br/>VOI crop 없음"] --> S["Semantic branch<br/>nnU-Net 3d_fullres<br/>0.3 mm, patch 256³, pooling 1단 추가<br/>batch 8, 좌우 mirroring 끔"]
    A --> I["Instance branch<br/>nnU-Net, 3-class border-core<br/>0.2 mm, patch 192³, border 3 voxel"]
    S --> SP["voxel별 33-class 확률<br/>배경 + FDI 32개"]
    I --> IC["core 연결요소 추출<br/>16 mm³ 미만 제거"]
    IC --> IR["region growing<br/>core를 1 voxel씩 dilation해 border 흡수"]
    IR --> M["Self-correction 1<br/>merged instance 분할<br/>후보 확률 0.1 이상, 신뢰도 0.95 이상"]
    SP --> M
    M --> FP["Self-correction 2<br/>배경 확률 0.95 이상 instance 제거"]
    FP --> AR["상악 / 하악 arch 분류"]
    AR --> DP["Self-correction 3<br/>동적계획법 번호 순서 최적화<br/>tooth cost x eta 4 + pair cost"]
    DP --> O["출력: FDI 번호가 붙은<br/>치아 instance 마스크"]
```

Pair cost는 학습셋 GT에서 "연속한 두 치아 번호 쌍의 중심점 차이(좌우·전후·상하)"를 다변량 가우시안으로 모델링한 음의 로그우도다(식 8). 번호를 독립 argmax로 붙이지 않고 치열 순서 전체를 최적화한다는 점이 핵심.

### 2.2 핵심 Figure 해설

#### Fig. 2 — ToothSeg 구조 ([원문 보기, PDF p.4](https://federicobolelli.it/media/publications/pdfs/2025JBHI.pdf#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 독립 학습한 두 branch(instance = border-core, semantic = 33-class)와 self-correction 결합 과정 | 위쪽이 instance 경로(border-core 예측 → core region growing), 아래쪽이 semantic 경로. 가운데에서 합쳐져 merged 분할·FP 제거·arch별 최적 번호 순서 결정 | "새 네트워크"가 아니라 **기본 nnU-Net 두 개 + 후처리 알고리즘**이다. 아키텍처 과적합을 피하려고 일부러 baseline nnU-Net을 썼다고 명시 |

#### Fig. 1 — ToothFairy2 스캔 예측 예시 ([원문 보기, PDF p.2](https://federicobolelli.it/media/publications/pdfs/2025JBHI.pdf#page=2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| ToothSeg가 CBCT 한 건에서 예측한 치아 instance(번호별 색) | 번호마다 다른 색. 금속 아티팩트·해부학적 변이 상황 예시 | 결과물이 "번호 붙은 개별 치아 3D 마스크"라는 것을 보여주는 대표 그림 |

#### Fig. 3 — 정성 비교: 어려운 6개 사례 ([원문 보기, PDF p.7](https://federicobolelli.it/media/publications/pdfs/2025JBHI.pdf#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 테스트 사례 (a) 사랑니, (b) 넓은 FOV, (c) 위치 이상 치아, (d) 무치악 상악, (e) 임플란트, (f) 아티팩트에서 ReluNet·CuiNet·WangNet·LiuNet·ToothSeg 예측 비교 | 왼쪽 CBCT와 GT, 오른쪽으로 방법별 예측. 초록 테두리 = 정답, 빨간 테두리·빨간 박스 = 오류 | CuiNet은 치아 누락, ReluNet·LiuNet은 splitter·merger, WangNet은 번호 오류가 많고 ToothSeg가 가장 오류가 적다(본문 IV-B) |

#### Fig. 4 — self-correction의 강점과 한계 ([원문 보기, PDF p.9](https://federicobolelli.it/media/publications/pdfs/2025JBHI.pdf#page=9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) semantic splitter를 instance가 교정, (b) 반대 경우, (c) semantic merger를 instance가 해결, (d) instance merger를 semantic 확률로 분할, (e) 번호 순서 최적화로 번호 오류 교정, (f) 두 branch가 모두 틀리면 교정 불가 | (a)–(e)는 성공 사례, (f)가 실패 사례 | 두 branch가 **동시에** 틀릴 때만 오류가 남는다. 독립 branch 두 개가 서로 보험 역할을 한다는 설계 의도가 그대로 드러난다 |

#### Fig. 5 — 상용 시스템과 비교 ([원문 보기, PDF p.9](https://federicobolelli.it/media/publications/pdfs/2025JBHI.pdf#page=9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Relu® Creator, Diagnocat AI, ToothSeg 예측 비교 | 왼쪽 CBCT·GT, 오른쪽 방법별 예측. 초록 = 정답, 빨강 = 오류 | Relu Creator는 무치악 턱에서 없는 치아를 검출했고, Diagnocat은 한 스캔에서 상악 치아를 모두 놓쳤다. 단 7건 비교라 통계적 의미는 제한적(저자 명시) |

**실패 사례**: (1) 두 branch가 동시에 실패하면 merger·splitter가 남는다(Fig. 4f). (2) 저화질·특이 해부 구조에서 두 branch 예측이 크게 다르면 치아 누락·병합 오류가 남는다. (3) 발치 부위, 기울어진 대구치, 잔근에서는 번호가 불확실하다. (4) 상용 시스템 비교 7건 중 4건이 심한 금속 아티팩트라 전체 성능이 자체 데이터보다 낮았다(87.58 / 87.99, Table VI). (5) 유치(소아)는 학습에서 제외돼 적용 불가.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

자체 테스트셋, multiclass instance panoptic Dice (Table II):

```mermaid
xychart-beta
    title "Table II 자체 테스트셋 multiclass panoptic Dice"
    x-axis ["ReluNet", "CuiNet", "WangNet", "LiuNet", "ToothSeg"]
    y-axis "multiclass panoptic Dice" 75 --> 95
    bar [85.10, 80.90, 85.12, 80.53, 89.32]
```

ToothFairy2, multiclass instance panoptic Dice (Table III):

```mermaid
xychart-beta
    title "Table III ToothFairy2 multiclass panoptic Dice"
    x-axis ["ReluNet", "CuiNet", "WangNet", "LiuNet", "ToothSeg"]
    y-axis "multiclass panoptic Dice" 75 --> 95
    bar [83.64, 83.36, 87.04, 81.69, 90.32]
```

### 3.2 핵심 수치 표

지표 정의: TP Dice = 매칭된(true positive) instance의 평균 Dice, instance F1 = 객체 단위 F1(GT-예측 매칭은 Dice 0.1 초과 greedy), panoptic Dice = TP Dice × instance F1. "multiclass"는 FDI 번호까지 맞아야 매칭으로 인정. HD95 같은 거리 지표는 보고하지 않는다.

Table II — 자체 데이터 테스트셋 (PDF 텍스트에서 행을 재구성했고, 본문의 "차순위 대비 +3.31 / +4.20"과 panoptic = TP Dice × F1 관계로 검증):

| 방법 | Inst. TP Dice | Inst. F1 | Inst. panoptic Dice | MC TP Dice | MC inst. F1 | MC panoptic Dice |
| --- | --- | --- | --- | --- | --- | --- |
| ReluNet (Shaheen et al., J Dent 2021) | 93.26 | 96.46 | 89.96 | 93.30 | 91.19 | 85.10 |
| CuiNet (Cui et al., Nat Commun 2022) | 87.42 | 98.09 | 85.75 | 87.98 | 92.02 | 80.90 |
| WangNet (Wang et al., MedIA 2023) | 91.34 | 98.58 | 90.04 | 91.62 | 92.94 | 85.12 |
| LiuNet (Liu et al., IJOS 2024) | 87.02 | 97.46 | 84.81 | 87.20 | 92.34 | 80.53 |
| **ToothSeg** | **94.11** | **99.19** | **93.35** | **94.23** | **94.80** | **89.32** |

Table III — ToothFairy2 (70:30, 방법 수정 없이 적용):

| 방법 | Inst. TP Dice | Inst. F1 | Inst. panoptic Dice | MC TP Dice | MC inst. F1 | MC panoptic Dice |
| --- | --- | --- | --- | --- | --- | --- |
| ReluNet | 93.90 | 92.75 | 87.09 | 93.89 | 89.04 | 83.64 |
| CuiNet | 91.63 | 94.97 | 87.02 | 92.23 | 90.42 | 83.36 |
| WangNet | 96.08 | 94.13 | 90.45 | 96.15 | 90.51 | 87.04 |
| LiuNet | 90.42 | 93.35 | 84.41 | 90.64 | 90.09 | 81.69 |
| **ToothSeg** | **96.49** | **95.71** | **92.35** | **96.60** | **93.50** | **90.32** |

Table V — 어려운 사례 하위집단(자체 테스트셋), ToothSeg vs 차순위 방법, multiclass panoptic Dice:

| 하위집단 (n) | ReluNet | WangNet | **ToothSeg** |
| --- | --- | --- | --- |
| Normal (40) | 90.92 | 89.78 | **94.02** |
| 사랑니 (125) | 85.75 | 85.08 | **88.84** |
| 위치 이상 치아 (41) | 86.38 | 86.08 | **89.55** |
| 임플란트·폰틱 (174) | 84.80 | 85.25 | **89.28** |
| 금속 아티팩트 (137) | 83.60 | 84.36 | **88.78** |
| 넓은 FOV (11) | 87.10 | 87.63 | **90.03** |

Table VI — 7건, 상용 시스템 비교 (instance panoptic Dice / multiclass panoptic Dice): ReluNet 85.76 / 86.13, CuiNet 85.26 / 82.94, WangNet 86.64 / 86.51, LiuNet 85.61 / 84.91, Relu® Creator 86.76 / 87.42, Diagnocat AI 84.50 / 84.29, **ToothSeg 87.58 / 87.99**. ToothSeg만 multiclass instance F1이 완벽했다고 서술.

### 3.3 Ablation — 무엇이 효과가 있었나

Table IV (자체 학습셋의 80:20 분할, 위에서 아래로 누적 적용):

| 제거·변경한 구성요소 | 성능 변화 (MC inst. F1 / MC panoptic Dice) | 해석 |
| --- | --- | --- |
| nnU-Net 기본, 좌우 mirroring 끔 | 82.96 / 76.43 | 출발점(naive semantic 분할) |
| patch 128 | 84.53 / 77.63 | 소폭 상승 |
| voxel 0.2 → 0.3 mm | 89.41 / 83.12 | **큰 상승**. 해상도보다 문맥이 번호 맞히기에 중요 |
| patch 192 | 91.67 / 85.51 | 문맥 확대 효과 지속 |
| patch 256 | 93.10 / 86.98 | 〃 |
| batch 2 → 8 | 94.23 / 88.24 | 학습 안정화. 여기까지가 "최적화된 semantic 모델" |
| instance branch 결합 | 95.26 / 89.78 | 두 branch 결합으로 추가 상승 |
| self-correction | **95.53 / 90.05** | 최종. 추론 오버헤드는 무시할 수준이라고 서술 |

좌우 mirroring을 끈 이유: 좌우 대칭 치열에서 뒤집힌 짝(예: 11 ↔ 21)을 구분할 수 없게 되어 번호 학습을 망친다. 다만 mirroring을 켠 경우의 수치는 표에 없다.

## 4. 방법 핵심

- **입력/출력**: CBCT 전체 볼륨(VOI crop 없음) → FDI 번호(32 영구치)가 붙은 voxel 단위 instance 마스크.
- **백본**: 두 branch 모두 기본 nnU-Net(3d_fullres 기반 설정 수정). 새 아키텍처 없음.
- **핵심 아이디어**:
  1. 역할 분리: 번호는 큰 문맥(0.3 mm, 256³, pooling 추가, mirroring 끔), 경계는 고해상도(0.2 mm, 192³, mirroring 켬).
  2. Instance 분할을 3-class semantic(배경·border·core)으로 재정의 → core 연결요소 + region growing. border 두께 3 voxel이 split·merge 방지에 최적.
  3. 확률적 self-correction: merged 분할, FP 제거, 치열 순서를 동적계획법으로 최적화(tooth cost와 centroid 차이 기반 pair cost, eta = 4).
- **손실 함수**: nnU-Net 기본 설정을 따른다고만 서술. 별도 손실 설계 언급은 없다(구체 손실은 **원문 미확인**).
- **학습 설정**: batch 8(semantic), nnU-Net 기본 augmentation. GPU 종류·학습 시간·추론 시간은 **원문 미확인**(GitHub README 학습 예시는 GPU 4–8장 사용).
- **수치 불일치 메모**: 본문 IV-A는 테스트셋 n = 397, Table V 캡션은 n = 379. 903 + 379 = 1,282이므로 379가 맞아 보인다.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 1,282건·25개 이상 장비·다양한 FOV의 대규모 다기관 데이터 + 공개 ToothFairy2 두 곳에서 검증 | **치아만** 분할. 상용 시스템이 제공하는 하악골·하치조관은 없음(저자 명시) |
| 코드·비교 방법 재구현·ToothFairy2 학습 체크포인트를 모두 공개(Apache-2.0) | 자체 데이터로 학습한 가중치는 비공개. 공개 체크포인트는 단일 장비 ToothFairy2(480건)로만 학습 |
| 기본 nnU-Net만 써서 재현이 쉽고 다른 구조물·척추 번호 등으로 확장하기 쉬움 | 비교 방법 4개는 원 코드가 없어 저자가 재구현. 원 논문 성능과 차이가 있을 수 있음 |
| 어려운 사례(금속·임플란트·사랑니·FOV)별 성능을 따로 보고(Table V) | 유치 제외 → 소아 적용 불가. 상용 비교는 7건뿐 |
| self-correction은 추가 학습 없이 후처리로 동작, 오버헤드가 거의 없음 | 거리 지표(HD95, mm) 없음. 0.3 mm semantic 해상도로 번호를 정하므로 경계 정밀도는 instance branch(0.2 mm)에 의존 |

**재현성**: 코드 ☑ (Apache-2.0) · 가중치 ☑ (ToothFairy2 학습분만, Zenodo) · 데이터 ◐ (ToothFairy2 공개, 자체 1,282건은 요청 시 제공 가능). ToothFairy2 데이터 자체의 이용 조건은 데이터 페이지에서 별도 확인 필요.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - 공개 체크포인트(ToothFairy2 학습)를 우리 CBCT에 바로 돌려 치아 instance + FDI 번호 결과를 받아볼 수 있다. nnU-Net 환경만 있으면 된다.
  - **라벨 예산 절감**: ToothSeg 출력을 사전 라벨(pre-annotation)로 쓰고 사람은 수정만 하면 치아 라벨 비용을 크게 줄일 수 있다. 수정된 라벨로 다시 fine-tune하는 반복(사실상 pseudo-label 기반 semi-supervised 루프)이 현실적인 경로다.
  - Border-core + region growing은 "붙어 있는 여러 개체" 분할 일반 기법이다. 인접 치아처럼 맞닿은 구조를 분리할 때 재사용할 수 있다.
  - 동적계획법 번호 순서 최적화는 "해부학적 순서 사전지식"을 후처리로 넣는 깔끔한 방법이다. 로봇 작업 대상 치아를 번호로 지정할 때 번호 오류를 줄이는 안전 장치로 의미가 있다.
- **주의할 점**:
  - **하치조관(IAN)·악골이 없다.** 우리 로봇의 안전 마진 핵심 구조는 다른 모델(ToothFairy 계열, DentalSegmentator 등)과 조합해야 하고, 두 모델 결과가 겹치는 경계(치근단–IAN 거리)의 정합 검증이 따로 필요하다.
  - 공개 가중치는 단일 장비 데이터(ToothFairy2) 학습분이다. 우리 장비(제조사·FOV·voxel size)에서는 성능 저하 가능성이 있으므로 우리 데이터로 소규모 검증부터 한다.
  - 보고 지표가 Dice·F1뿐이라 "치근 경계 오차가 몇 mm인가"는 알 수 없다. 안전 마진 설계에는 HD95·표면 거리를 우리가 직접 측정해야 한다.
  - semantic branch가 256³ 패치·0.3 mm로 메모리를 많이 쓴다. 학습은 GPU 여러 장 예시(README)이므로 추론만 먼저 하고 재학습은 자원 확인 후 결정.
  - 임플란트·폰틱·금속 아티팩트 하위집단에서 성능이 4–5점 낮아진다(Table V). 보철이 많은 환자군이 대상이면 이 하위집단 성능이 실제 체감 성능이다.
- **다음 액션**:
  - [ ] GitHub 코드 + Zenodo 체크포인트로 우리 CBCT 10–20건 추론, 치아 누락·번호 오류·금속 아티팩트 사례 정리 — 담당자 미정 — 기한 미정
  - [ ] 같은 사례에서 치아 표면 HD95(mm)를 측정해 안전 마진 기준과 비교 — 담당자 미정 — 기한 미정
  - [ ] ToothSeg 출력을 사전 라벨로 써서 1건당 라벨 수정 시간을 처음부터 그리는 경우와 비교 측정 — 담당자 미정 — 기한 미정
  - [ ] IAN·악골 모델(ToothFairy2 / DentalSegmentator)과 결합한 통합 파이프라인 설계 검토 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [ToothNet (Cui et al., CVPR 2019)](../2019/2019_Cui_ToothNet.md) | 선행 연구: CBCT 치아 instance 분할·번호의 첫 딥러닝 방법(detect-then-segment 계열) |
| [Shaheen et al. 2021 — Multi-class Tooth](../2021/2021_Shaheen_MultiClassTooth.md) | 비교 대상 "ReluNet"의 원 논문(coarse semantic → 치아별 crop 정밀 분할) |
| [Wang et al. 2021 — Multiclass Orthodontics](../2021/2021_Wang_MulticlassOrthodontics.md) | 관련 연구: CBCT 다중 클래스 분할. 비교 대상 "WangNet"과는 **다른 논문**(WangNet은 Wang et al., Medical Image Analysis 2023, 치아·근관 multi-task 분할 [15]) |
| [Cui et al. 2022 — Tooth & Alveolar Bone](../2022/2022_Cui_ToothAlveolarBone.md) | 비교 대상 "CuiNet"의 원 논문(Nature Communications 2022 [45]) |
| Liu et al. 2024, International Journal of Oral Science [48] | 비교 대상 "LiuNet"(강도 표준화 → binary → multiclass 2단계). 별도 리뷰 없음 |
| [ToothFairy2 데이터셋 (Bolelli et al., 2025)](../2025/2025_Bolelli_ToothFairy2.md) | 평가 데이터셋: 공개 체크포인트의 학습 데이터 |
| [ToothFairy2 Challenge (Bolelli et al., 2026)](../2026/2026_Bolelli_ToothFairy2Challenge.md) | 후속·비교: 같은 데이터에서 치아 + IAN 등 다구조 분할 챌린지 결과 |
| [DentalSegmentator (Dot et al., 2024)](../2024/2024_Dot_DentalSegmentator.md) | 보완 관계: 공개 nnU-Net으로 악골·하악관까지 분할. ToothSeg와 조합 후보 |
| [AACN ToothSeg (2026)](../2026/2026_AACN_ToothSeg.md) | 이름이 겹치는 2026년 연구. ToothSeg와의 관계(후속·확장 여부)는 이 리뷰에서 확인하지 않았으므로 해당 리뷰 참고 |
| [3D-U-SAM (Zhang et al., 2023)](../2023/2023_Zhang_3D-U-SAM.md) | 대조: 라벨 10개 few-shot binary 분할 vs 대규모 지도학습 instance + 번호 |
| [STS MICCAI 2023 Challenge](../2024/2024_Wang_STSChallenge.md) | 대조: 적은 라벨 + semi-supervised. 상위권 모두 nnU-Net 기반이라는 점은 공통 |
| [Zhou et al. 2025 — OralSeg, Clin Oral Investig (PMC12464119)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12464119/) | **ToothSeg와 다른 연구**(HKU·Nanjing Drum Tower, 저자·저널·방법 모두 다름, ToothSeg 미인용). 100건 단일 장비(NewTom Giano), 32개 치아 + 상·하악 + 양측 하악관을 UNETR + Swin + Mamba 모델로 분할, 코드·가중치 공개(github.com/OttoYouZhou/oralseg). 하악관까지 포함해 우리 목적에 참고할 만함 |
