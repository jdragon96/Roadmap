# [AACNet] Anatomy Aware Cascade Network: Bridging Epistemic Uncertainty and Geometric Manifold for 3D Tooth Segmentation

> **한 줄 요약**: 1단계에서 상·하악 치열의 확률 지도로 "애매한 경계 영역"을 찾고, 2단계에서 그 영역만 집중 보정하는 AGBR와 signed distance map 기반 attention(SDMAA)을 넣은 2단계 cascade로, 내부 25 스캔에서 39클래스 분할 DSC 90.17%·HD95 3.63 mm를 달성해 nnU-Net(88.44%, 5.19 mm)보다 좋았다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Bing Yu, Liu Shi(공동 1저자, 교신) 외 총 7명 · Nanchang University(정보공학대학, 제1부속병원, 제1·제2임상의학원) |
| 학회/저널 · 연도 | arXiv preprint 2601.07499v1 (2026-01-12 제출), 동료 심사 학회/저널 게재 여부 원문 미확인 |
| 링크 | [arXiv](https://arxiv.org/abs/2601.07499) · [HTML](https://arxiv.org/html/2601.07499v1) · [Code](https://github.com/shiliu0114/AACNet) (Apache-2.0) · Data: 없음(내부 데이터 비공개) |
| 태스크 | CBCT 3D 다중 클래스 semantic segmentation(39클래스), 치근-상악동/하치조관 거리 측정 응용 |
| 대상 구조 | 영구치 32개(ISO 3950 번호) + 악골, 인두, 상악동, 하치조관(IAC) — 총 39클래스(Fig. 8). 악골·상악동·IAC의 좌우/상하 세부 클래스 구성은 원문 미확인 |
| 데이터 | 내부: 자체 CBCT 125 스캔(학습 100 / 테스트 25, 환자 단위 무작위 분할), 등방성 0.20 mm, 약 651×651×451 voxel, 비공개. 외부: Cui et al. 2022 공개 데이터에서 무작위 20 케이스, 0.25 mm |
| 핵심 지표 | 내부 DSC 90.17% · HD95 3.63 mm · ASSD 1.54 mm. 외부 DSC 87.19% · HD95 2.19 mm (Table I). IAC 근접 거리 측정 평균 오차 0.28 mm (Table III) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#CBCT` `#tooth-segmentation` `#coarse-to-fine` `#uncertainty-gating` `#signed-distance-map` `#inferior-alveolar-canal` `#maxillary-sinus` `#nnU-Net` `#preprint`

---

## 1. 3줄 요약

1. **문제** — 자연 교합 상태로 찍은 CBCT에서는 위아래 치아가 맞닿는 교합면, 인접 치아 접촉부, 치근-치조골 경계의 대비가 낮아 분할 결과가 서로 붙는 "adhesion artifact"가 생긴다. 기존 네트워크는 모든 voxel을 똑같이 다루고, shape prior는 손실 함수로만 넣는다.
2. **방법** — Stage I(경량 Residual U-Net)이 상·하악 치열 확률 P_upper, P_lower를 만든다. 여기서 Gini 기반 불확실도 A = 4·P·(1−P)를 계산하고 τ = 0.95 초과 voxel만 켜는 마스크로 bottleneck 특징을 보정한다(AGBR). 또 Stage I 결과로 만든 SDM을 skip connection의 공간 가중 pooling(AWP)에 써서 채널 attention을 준다(SDMAA).
3. **결과** — 내부 25 스캔에서 DSC 90.17%, HD95 3.63 mm로 비교한 10개 방법 중 최고(nnU-Net 88.44%, 5.19 mm). 외부 20 케이스에서 HD95 2.19 mm(nnU-Net 3.22 mm). 치근-IAC 최단거리 자동 측정과 전문가 수동 측정의 평균 차이 0.28 mm.

## 2. 그림으로 보는 논문

> arXiv HTML 버전의 figure anchor로 직접 링크했다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력 CBCT<br/>0.20 mm, Z-score 정규화"] --> B["패치 128x224x224<br/>추론: sliding window 50% overlap"]
    B --> S1["Stage I: 경량 Residual U-Net<br/>상악/하악 치열 이진 위치 추정"]
    S1 --> P["P_upper, P_lower 확률 지도<br/>검증 DSC 95% 이상"]
    P --> AF["Ambiguity field<br/>A = 4 x Pfg x 1-Pfg"]
    AF --> GM["Gating mask<br/>A가 tau 0.95 초과인 voxel만 1"]
    P --> SDM["SDM shape prior<br/>Stage I 결과에서 계산"]
    P --> AD["1x1x1 conv adapter"]
    B --> CAT["Concat: 원본 + 보정된 prior"]
    AD --> CAT
    CAT --> S2["Stage II: Residual U-Net 6 레벨<br/>블록 1-3-4-6-6-6, 채널 32-320"]
    GM --> AGBR["AGBR @ bottleneck<br/>마스크 영역만 residual 보정"]
    S2 --> AGBR
    SDM --> SDMAA["SDMAA @ skip connection<br/>SDM 기반 AWP + 채널 attention"]
    S2 --> SDMAA
    AGBR --> DEC["Decoder + deep supervision 5 스케일<br/>CE + Soft Dice"]
    SDMAA --> DEC
    DEC --> OUT["39클래스 분할<br/>치아 32 + 악골, 인두, 상악동, IAC"]
    OUT --> MESH["3D mesh 재구성<br/>cKDTree 최단거리: 치근-상악동, 치근-IAC"]
```

### 2.2 핵심 Figure 해설

#### Fig. 1 — Adhesion artifact 예시 ([원문 보기](https://arxiv.org/html/2601.07499v1#S1.F1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 인접 치아 사이 접촉(inter-proximal), (b) 위아래 치열 교합면 접촉(inter-arch) | 두 경우 모두 접촉부 gray value 대비가 낮아 경계가 사라진다 | 논문이 풀려는 문제를 정의하는 그림. 이후 모든 모듈은 "접촉부 경계"를 겨냥한다 |

#### Fig. 2 — AACNet 전체 구조 ([원문 보기](https://arxiv.org/html/2601.07499v1#S2.F2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 원본 CBCT → 초록선 Stage I → (b) P_upper, P_lower → 노란선 Stage II(원본과 prior 융합, AGBR·SDMAA) → (c) 최종 분할 | 초록 경로 = 거친 위치 추정 + 불확실도 생성, 노란 경로 = 정밀 분할 | Stage I은 "정확한 분할"이 아니라 **어디가 애매한지 알려주는 지도**를 만드는 역할이다 |

#### Fig. 4 — Ambiguity field 시각화 ([원문 보기](https://arxiv.org/html/2601.07499v1#S3.F4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Stage I 예측에서 계산한 A(v) 지도 | 밝을수록 불확실도가 크다. 밝은 띠가 교합면과 인접 접촉부에 정확히 놓인다 | τ = 0.95면 예측 확률 약 0.39–0.61 구간만 선택된다. 보정이 **아주 얇은 경계 띠에만** 적용된다 |

#### Fig. 5 / Fig. 6 — AGBR, SDMAA 모듈 상세 ([Fig. 5](https://arxiv.org/html/2601.07499v1#S3.F5) · [Fig. 6](https://arxiv.org/html/2601.07499v1#S3.F6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 5: 불확실도 → 이진 마스크 → residual 보정 branch R(·)가 마스크 영역에서만 작동. Fig. 6: SDM → geometric adapter → 공간 attention M_spatial → AWP → MLP → 채널 가중치 | 둘 다 "기존 특징 + 조건부 보정" 구조. AGBR의 α는 0으로 초기화돼 학습 초반엔 항등 함수 | SDMAA는 SE 블록의 GAP를 "해부학적 경계 주변 가중 평균"으로 바꾼 것이다. 새로운 손실이 아니라 **특징 집계 방식**에 shape prior를 넣는다 |

#### Fig. 8 — 39개 클래스 정의 ([원문 보기](https://arxiv.org/html/2601.07499v1#S4.F8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 악골·인두, (b) 상악동·하치조관, (c)(d) ISO 3950 번호의 영구치 32개 | 색 = 클래스 | 치아뿐 아니라 **상악동과 하치조관이 라벨에 포함**된다. 우리 프로젝트가 필요로 하는 구조 조합과 가장 가깝다. 다만 Table I 지표가 39클래스 평균인지 치아만인지는 원문 미확인 |

#### Fig. 9 — 내부 데이터 정성 비교 ([원문 보기](https://arxiv.org/html/2601.07499v1#S4.F9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 10개 비교 방법 + (k) AACNet의 확대 비교 | 확대 영역에서 치근단과 인접 치아 경계를 본다 | 저자 서술: Attention U-Net·UNETR은 치근단 과소 분할, E2MISeg는 열린 경계, NexToU는 상하악 국소 융합, nnU-Net은 들쭉날쭉한 경계. AACNet은 경계가 분리되고 매끈함 |

#### Fig. 10 — 외부 데이터 정성 비교 ([원문 보기](https://arxiv.org/html/2601.07499v1#S4.F10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 다른 장비 프로토콜(외부셋)에서의 결과 비교 | baseline의 섬(island) 아티팩트, 치아-치조골 혼동을 확대 영역에서 확인 | 도메인이 바뀌면 텍스처 의존 모델은 섬 아티팩트가 생기고, SDM 기반 prior가 형태를 유지시킨다는 주장. HD95 차이(Table I)와 같은 방향 |

#### Fig. 11 — SDMAA 전후 특징 맵 ([원문 보기](https://arxiv.org/html/2601.07499v1#S4.F11))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Skip 1–4의 특징 활성도. 위: 보정 전, 아래: SDMAA 적용 후 | 청록/초록 = 배경 노이즈, 짙은 파랑 = 억제됨 | SDMAA가 비해부학적 영역 활성을 억제하고 치아 경계 활성을 유지함을 보여주는 해석용 그림 |

**실패 사례**: AACNet **자체의 실패 사례 그림은 원문에 없다**. Fig. 9, 10은 baseline의 실패(치근단 과소 분할, 상하악 융합, 섬 아티팩트)만 보여준다. 금속 아티팩트·결손치·매복치 같은 어려운 케이스별 성능도 보고되지 않았다. 저자가 밝힌 한계는 (1) 2단계 cascade로 계산량·추론 지연이 늘어나는 점, (2) 최종 정밀도가 Stage I의 위치 추정 품질에 의존한다는 점이다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

내부 테스트셋(25 스캔) DSC (Table I):

```mermaid
xychart-beta
    title "내부셋 DSC 방법별 비교 (%)"
    x-axis ["AttnUNet3D", "3DUX-Net", "UNETR", "SwinUNETR", "TransBTS", "E2MISeg", "NexToU", "nnFormer", "nnUNet", "PMFSNet", "AACNet"]
    y-axis "DSC (%)" 50 --> 95
    bar [83.10, 87.34, 85.55, 87.76, 84.29, 86.78, 87.99, 85.82, 88.44, 54.37, 90.17]
```

외부 테스트셋(20 케이스) HD95 — 낮을수록 좋음 (Table I):

```mermaid
xychart-beta
    title "외부셋 HD95 방법별 비교 (mm, 낮을수록 좋음)"
    x-axis ["AttnUNet3D", "3DUX-Net", "UNETR", "SwinUNETR", "TransBTS", "E2MISeg", "NexToU", "nnFormer", "nnUNet", "PMFSNet", "AACNet"]
    y-axis "HD95 (mm)" 0 --> 200
    bar [184.02, 75.13, 122.89, 45.91, 72.96, 59.86, 41.42, 99.39, 3.22, 116.08, 2.19]
```

모듈 ablation DSC (Table IV):

```mermaid
xychart-beta
    title "모듈 ablation DSC (%)"
    x-axis ["Baseline", "+AGBR", "+SDMAA", "AACNet 전체"]
    y-axis "DSC (%)" 80 --> 92
    bar [84.93, 86.35, 89.13, 90.17]
```

AGBR 임계값 τ 민감도 (Table VI):

```mermaid
xychart-beta
    title "AGBR 임계값 tau에 따른 DSC (%)"
    x-axis ["0.00", "0.50", "0.80", "0.90", "0.95", "0.99"]
    y-axis "DSC (%)" 89 --> 90.5
    line [89.25, 89.42, 89.88, 90.05, 90.17, 89.31]
```

### 3.2 핵심 수치 표

Table I(평균 ± 표준편차). 내부 = 자체 25 스캔, 외부 = Cui 2022 공개 데이터 20 케이스.

| 방법 | Dice ↑ (내부 / 외부) | HD95 (mm) ↓ (내부 / 외부) | 기타 지표 | 비고 |
| --- | --- | --- | --- | --- |
| Attention U-Net 3D | 83.10 / 50.44 | 96.20 / 184.02 | ASSD 18.63 / 60.50 | 외부에서 위치 추정 실패 |
| UNETR | 85.55 / 80.05 | 14.54 / 122.89 | ASSD 3.53 / 17.77 | |
| SwinUNETR | 87.76 / 84.45 | 6.49 / 45.91 | ASSD 2.02 / 7.47 | |
| NexToU | 87.99 / 85.49 | 9.52 / 41.42 | ASSD 2.58 / 7.53 | topology 계열 |
| E2MISeg | 86.78 / 84.13 | 10.06 / 59.86 | ASSD 2.60 / 9.22 | 경계 특화 |
| nnU-Net | 88.44 / 85.77 | 5.19 / 3.22 | ASSD 1.76 / 1.13 · SEN 87.93 / 84.46 | 가장 강한 baseline |
| PMFSNet | 54.37 / 79.85 | 126.32 / 116.08 | ASSD 50.75 / 14.91 | 경량 CBCT 모델 |
| **AACNet** | **90.17 / 87.19** | **3.63 / 2.19** | ASSD 1.54 / 1.23 · SEN 90.00 / 88.56 | 내부 SEN 최고 |

임상 응용 — 치근 최단거리 자동 측정(D_auto) vs 전문가 수동 측정(D_ref):

| 분석 | 대상 치아 | 평균 오차 ΔE | 비고 |
| --- | --- | --- | --- |
| 상악동 근접도 (Table II) | 14–18, 24–28 | 0.21 mm | 전문가 기준 치근이 상악동으로 돌출된 3개 치아(16, 17, 25; D_ref −0.46, −0.62, −0.49 mm)는 D_auto = 0.00으로 표시되고 ΔE 0.46–0.62 mm |
| **IAC 근접도 (Table III)** | 34–38, 44–48 | **0.28 mm** | 치아별 ΔE 0.09–0.58 mm. D_auto가 10개 치아 모두에서 D_ref보다 작음(더 가깝게 측정) |

원문 내 불일치·확인 필요 사항(기록용):
- 본문은 외부셋 "DSC 88.56%"와 "nnU-Net(84.46%) 대비 4.1% 향상"이라고 쓰지만, Table I의 외부 DSC는 AACNet 87.19%, nnU-Net 85.77%다. 88.56%와 84.46%는 각각 두 방법의 외부 **SEN** 값과 같다.
- 내부 HD95(3.63 mm)보다 외부 HD95(2.19 mm)가 더 낮다. 외부셋은 Cui 2022 데이터라 라벨 체계가 다를 가능성이 있는데, 외부셋을 어떤 클래스로 평가했는지(39클래스 vs 치아만), GT를 누가 만들었는지는 원문 미확인.
- 일부 baseline은 HD95 표준편차가 평균에 비해 매우 작다(예: TransBTS 내부 33.84 ± 1.71 mm). 계산 방식(케이스 평균 vs 클래스 평균)은 원문 미확인.
- 통계 검정(p-value)은 보고되지 않았다.
- Table II/III가 몇 명의 환자로 측정한 값인지(치아 번호당 1개 값) 원문 미확인.

### 3.3 Ablation — 무엇이 효과가 있었나

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| Baseline(Residual U-Net) → +AGBR | DSC 84.93 → 86.35%, HD95 6.56 → 6.24 mm, ASSD 2.32 → 2.04 mm | 불확실 영역 집중 보정 효과는 있으나 작음 (Table IV) |
| Baseline → +SDMAA | DSC 84.93 → 89.13%, HD95 6.56 → 4.24 mm (−35.3%) | **대부분의 이득은 SDMAA**에서 나옴 |
| AGBR + SDMAA (전체) | DSC 90.17%, HD95 3.63 mm, SEN 90.00% | 두 모듈이 보완적 |
| SDMAA 대신 SE / CBAM | DSC 88.86 / 88.04%, HD95 5.66 / 4.90 mm (SDMAA 89.13%, 4.24 mm) | GAP 기반 attention보다 경계 지표에서 우세 (Table V) |
| τ = 0(전 voxel 보정) vs 0.95 vs 0.99 | DSC 89.25 vs 90.17 vs 89.31% | 너무 넓게도, 너무 좁게도 보정하면 손해 (Table VI) |
| SDMAA 가이드: binary mask vs SDM / pooling: GAP vs AWP | Mask+AWP 88.52%, SDM+GAP 89.45%, SDM+AWP 90.17% | SDM과 AWP 둘 다 기여 (Table VII) |
| Stage I(cascade) 자체 제거 | 원문 미보고 | cascade의 순수 기여는 분리 측정되지 않음. Baseline이 Stage I prior를 받는지도 원문 미확인 |

## 4. 방법 핵심

- **입력/출력**: 입력 CBCT(0.20 mm), Z-score 정규화, 학습 패치 128×224×224, ±15° 회전·축 flip 증강. 추론은 같은 크기 sliding window(50% overlap) + argmax. 출력은 39클래스 semantic 마스크(치아 instance는 번호 클래스로 구분).
- **백본**: Residual U-Net(nnU-Net v2 계열 구현. 공개 코드가 `nnunetv2`, `dynamic-network-architectures` 디렉터리 기반). Stage I은 경량 설정, Stage II는 6 레벨, 블록 [1,3,4,6,6,6], 채널 [32,64,128,256,320,320].
- **핵심 아이디어**:
  1. **Coarse-to-fine 분해**: 39클래스를 한 번에 풀지 않고, Stage I에서 상·하악 치열만 이진 위치 추정 → Stage II 입력 채널로 사용.
  2. **AGBR**: Gini 불순도 형태 불확실도 A = 4·P·(1−P)를 τ = 0.95로 이진화해 bottleneck 특징에 F_out = F_in + α·(M ⊙ R(F_in)) 형태로 국소 보정.
  3. **SDMAA**: Stage I에서 얻은 SDM을 instance norm + 1×1×1 conv adapter로 공간 가중치로 바꾸고, GAP 대신 가중 평균(AWP)으로 채널 descriptor를 만들어 skip connection 특징을 재보정.
- **손실 함수**: CE + Soft Dice (λ_CE = λ_DC = 1.0), 5개 스케일 deep supervision(가중치 1/2^k).
- **학습 설정**: PyTorch, A100 80 GB 1장, SGD(momentum 0.99, weight decay 1e-4), lr 0.01 poly decay(0.9), 500 epoch, batch 2. 추론 시간·파라미터 수는 원문 미확인(저자도 cascade의 지연 증가를 한계로 언급).

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 치아 32개 + 악골 + 상악동 + **하치조관**을 한 모델로 분할. 로봇 안전 마진에 필요한 구조 조합에 가깝다 | 데이터가 **125 스캔 단일 기관**(테스트 25). 외부 검증도 20 케이스뿐 |
| 강한 baseline(nnU-Net)과 비교해 내부·외부 모두 우세. 특히 경계 지표(HD95, ASSD) | 클래스별 성적(특히 **IAC·상악동 Dice/HD95**)을 보고하지 않아 안전 구조 분할 품질을 알 수 없음 |
| 치근-상악동, 치근-IAC 최단거리를 mesh에서 자동 측정하고 전문가와 비교한 **임상 응용 검증** 포함 | 거리 측정의 표본 수 불명확. 돌출 케이스에서 D_auto가 0으로 고정돼 **침범 깊이를 측정하지 못함**(Table II) |
| ablation이 촘촘함(모듈, attention 대안, τ, 가이드·pooling) | 본문과 표의 수치 불일치(3.2 참조), 통계 검정 없음, 실패 사례·어려운 케이스(금속, 결손) 분석 없음 |
| 코드 공개(Apache-2.0, nnU-Net v2 기반) | 동료 심사 전 preprint. 공개 저장소 README가 거의 비어 있고 학습 가중치는 확인되지 않음(저장소 크기 약 259 KB) |

**재현성**: 코드 ☑ ([GitHub](https://github.com/shiliu0114/AACNet), Apache-2.0, `inference_script.py` + 수정된 `nnunetv2`) · 가중치 ☐ (저장소에서 확인되지 않음) · 데이터 ☐ (내부 125 스캔 비공개, 외부는 Cui 2022 공개분 일부지만 사용한 20 케이스 목록과 라벨 출처는 원문 미확인).

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **임상 거리 검증 프로토콜**(IV-F): "분할 → mesh 재구성 → cKDTree 최단거리 → 전문가 수동 측정과 ΔE 비교"는 로봇 안전 마진 검증 방식으로 그대로 가져올 수 있다. Dice보다 우리 목적(드릴 경로와 IAC 사이 거리)에 직접 맞는 지표다.
  - **AGBR 아이디어**: 1단계 확률 지도에서 불확실 영역을 뽑아 그 영역만 보정하는 방식은 구현이 가볍다(Gini 공식 + 마스크 + residual). 같은 불확실도 지도를 **로봇 쪽 위험 표시**(이 영역은 분할 신뢰도가 낮음)로도 쓸 수 있다.
  - 코드가 nnU-Net v2 기반이라 우리 nnU-Net 파이프라인에 모듈만 이식해 비교 실험하기 쉽다.
- **주의할 점**:
  - **IAC 분할 품질이 보고되지 않았다.** 39클래스에 IAC가 있지만 IAC만의 Dice·HD95가 없어 안전 구조로 신뢰할 근거가 부족하다. IAC는 얇고 긴 관이라 전체 평균 Dice에 거의 영향을 주지 않는다.
  - **HD95 3.63 mm(내부)**는 IAC 주변에서 흔히 거론되는 약 2 mm 안전 거리보다 크다. 평균 ΔE 0.28 mm는 좋아 보이지만, 치아별 최대 0.58 mm이고 표본 수도 불명확하다. 또 D_auto가 10개 치아 모두에서 D_ref보다 작게(더 가깝게) 측정됐다. 이 방향은 보수적이라 안전 쪽이지만 계통 편향이 있다는 뜻이므로 원인을 확인해야 한다.
  - **침범(음수 거리) 표현 불가**: 상악동 분석에서 실제 돌출(−0.46, −0.62 mm)을 0.00으로만 표시했다. 로봇은 침범 여부뿐 아니라 깊이도 필요하므로 **signed distance**로 측정해야 한다.
  - **도메인 갭**: 단일 기관 0.20 mm 데이터. 장비·FOV·제조사 정보는 원문 미확인. 우리 장비 데이터로 재검증하지 않으면 수치를 그대로 믿기 어렵다.
  - 2단계 cascade라 추론 지연이 늘어난다(수치 미보고). 수술 중 재계산이 필요한 경우 문제가 될 수 있다.
- **다음 액션**:
  - [ ] AACNet 저장소 코드 확인 후 우리 데이터로 nnU-Net baseline과 동일 조건 비교(IAC·상악동 클래스별 Dice/HD95 별도 집계) — 담당자 미정 — 기한 미정
  - [ ] 분할 mesh 기반 치근-IAC **signed** 최단거리 측정 도구 구현 및 전문가 측정과 ΔE·편향 비교(본 논문 IV-F 프로토콜 확장) — 담당자 미정 — 기한 미정
  - [ ] AGBR식 불확실도 지도를 로봇 계획 단계의 "저신뢰 영역" 표시로 쓰는 방안 검토 — 담당자 미정 — 기한 미정
  - [ ] 저자에게 외부셋 평가 클래스·GT 출처, 본문/표 수치 불일치 문의 여부 결정 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Cui et al. 2019, ToothNet](../2019/2019_Cui_ToothNet.md) | 선행 연구(본 논문 [23]으로 인용) |
| [Cui et al. 2022, Tooth & Alveolar Bone](../2022/2022_Cui_ToothAlveolarBone.md) | 선행 연구 + **외부 테스트 데이터 출처**(본 논문 [48]) |
| [Jaskari et al. 2020, Mandibular Canal](../2020/2020_Jaskari_MandibularCanal.md) | 비교 참고: IAC 전용 분할. 본 논문은 IAC 클래스별 성능을 보고하지 않음 |
| [Cipriano et al. 2022, IAN Label Propagation](../2022/2022_Cipriano_IANLabelPropagation.md) | 비교 참고: IAN 분할 |
| [Dot et al. 2024, DentalSegmentator](../2024/2024_Dot_DentalSegmentator.md) | 비교 대상 후보: nnU-Net 기반 공개 다중 구조 분할 |
| [Bolelli et al. 2025, ToothFairy2](../2025/2025_Bolelli_ToothFairy2.md) | 비교 대상 후보: 치아·악골·IAC 등 다중 구조 공개 데이터셋. 본 논문은 이 데이터로 평가하지 않음 |
| [Bolelli et al. 2026, ToothFairy2 Challenge](../2026/2026_Bolelli_ToothFairy2Challenge.md) | 동시대 벤치마크: 공개 벤치마크에서 재평가 필요 |
| [STSR Challenge 2025](../2025/2025_STSRChallenge.md) | 동시대 치아 분할 벤치마크 |
| [ToothSeg 2025](../2025/2025_ToothSeg.md) | 동시대 CBCT 치아 분할 연구 |
