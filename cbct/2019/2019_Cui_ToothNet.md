# [ToothNet] ToothNet: Automatic Tooth Instance Segmentation and Identification from Cone Beam CT Images

> **한 줄 요약**: 3D Mask R-CNN에 edge map 입력, 학습형 Similarity Matrix(NMS 대체), 치아 간 공간 관계 특징을 더해 CBCT에서 치아 instance segmentation과 번호 부여를 처음으로 딥러닝으로 완전 자동화했다(8개 테스트 스캔 기준 DSC 92.37%, 번호 정확도 96.85%).

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Zhiming Cui, Changjian Li, Wenping Wang (3명) · The University of Hong Kong |
| 학회/저널 · 연도 | CVPR 2019 (pp. 6368–6377) |
| 링크 | [Paper (CVF Open Access)](https://openaccess.thecvf.com/content_CVPR_2019/html/Cui_ToothNet_Automatic_Tooth_Instance_Segmentation_and_Identification_From_Cone_Beam_CVPR_2019_paper.html) · [PDF](https://openaccess.thecvf.com/content_CVPR_2019/papers/Cui_ToothNet_Automatic_Tooth_Instance_Segmentation_and_Identification_From_Cone_Beam_CVPR_2019_paper.pdf) · arXiv: 없음 · Code: 없음(원문에 공개 언급 없음) · Data: 없음(proprietary) |
| 태스크 | 치아 instance segmentation + 치아 번호 부여(identification, ISO 번호 체계) |
| 대상 구조 | 치아(사랑니 제외, 4분면 × 7개 = 28개 클래스). 치조골·하치조관은 대상 아님 |
| 데이터 | 자체 수집 CBCT 20개(교정 전·후 환자) · 학습 12 / 테스트 8 · 비공개 · 해상도 0.25–0.35 mm · 128³ 패치 약 1800개로 학습 |
| 핵심 지표 | DSC 92.37% · 검출 정확도(DA) 99.55% · 번호 정확도(FA) 96.85% (fullNet, Table 4) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#CBCT` `#tooth-instance-segmentation` `#tooth-identification` `#3D-Mask-R-CNN` `#edge-map` `#similarity-matrix` `#CVPR2019`

---

## 1. 3줄 요약

1. **문제** — 기존 CBCT 치아 분할은 level-set·템플릿 피팅 기반이라 수동 초기화가 필요하고, 교합 상태(위아래 치아 맞닿음)에서 경계를 못 찾으며, 비슷하게 생긴 인접 치아의 번호를 헷갈렸다.
2. **방법** — 2단계 네트워크: (1) deep supervision으로 edge map을 먼저 예측해 경계 대비를 높이고, (2) edge map + 원본을 3D RPN에 넣어 학습형 Similarity Matrix로 중복 proposal을 제거한 뒤 분할·분류·박스·번호 4개 branch를 돌린다. 번호 branch에는 주변 치아의 박스·형상 특징을 가중합한 spatial relation 특징을 추가한다.
3. **결과** — 8개 테스트 스캔에서 DSC 92.37%, DA 99.55%, FA 96.85%. 레벨셋 기반 기존 방법(Gan et al.)과 open-bite 2세트 비교 시 DSC 87.12% → 92.64%, ASSD 0.32 → 0.14 mm.

## 2. 그림으로 보는 논문

> CVF Open Access는 HTML figure anchor가 없어서 PDF의 해당 페이지(`#page=N`)로 링크했다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력 CBCT<br/>0.25–0.35 mm, 강도 0–1 정규화"] --> B["128³ 패치 crop<br/>테스트: stride 32 sliding window"]
    B --> C["Stage 1: Edge map 네트워크<br/>encoder 9 conv + decoder 3개<br/>deep supervision, MSE"]
    B --> D["원본 CBCT conv 특징"]
    C --> E["Concat 후 conv 5층"]
    D --> E
    E --> F["3D RPN<br/>anchor 1개"]
    F --> G["Similarity Matrix<br/>top-k 256 proposal 쌍 비교, NMS 대체"]
    G --> H["3D ROIAlign"]
    H --> I1["Segmentation"]
    H --> I2["Classification"]
    H --> I3["3D Box Regressor"]
    H --> I4["Identification<br/>+ Spatial Relation"]
    I1 --> J["패치 결과 병합<br/>겹치는 치아 IoU 0.2 초과 시 Pcls x Pid 최대 선택"]
    I2 --> J
    I3 --> J
    I4 --> J
    J --> K["치아별 마스크 + 번호<br/>3D Slicer로 3D 모델 재구성"]
```

### 2.2 핵심 Figure 해설

#### Fig. 2 — 2단계 네트워크 구조 ([원문 보기, PDF p.3](https://openaccess.thecvf.com/content_CVPR_2019/papers/Cui_ToothNet_Automatic_Tooth_Instance_Segmentation_and_Identification_From_Cone_Beam_CVPR_2019_paper.pdf#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 왼쪽 Stage 1(edge map 추출, Decoder1·Decoder2 등 다중 레벨 deep supervision) → 오른쪽 Stage 2(Concat → Region Proposals → Similarity Matrix → ROI → FC → 4개 출력 head) | 왼쪽에서 오른쪽으로 데이터가 흐른다. Identification head 앞의 Relation Component가 다른 proposal 특징을 끌어오는 부분이 핵심 | 구조 자체는 "3D Mask R-CNN + 3가지 추가 부품(edge map, SM, spatial relation)"이다. 추가 부품을 하나씩 켜는 ablation(Table 1, 2, 4)과 1:1로 대응된다 |

#### Fig. 3 — 치아 번호 체계와 색 코딩 ([원문 보기, PDF p.4](https://openaccess.thecvf.com/content_CVPR_2019/papers/Cui_ToothNet_Automatic_Tooth_Instance_Segmentation_and_Identification_From_Cone_Beam_CVPR_2019_paper.pdf#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| ISO 번호 체계 기준 상·하악 4분면, 분면당 7개 치아 | 이후 모든 정성 결과 그림의 색은 이 그림의 색을 따른다 | 사랑니는 샘플 부족으로 **라벨에서 제외** → 사랑니가 있는 환자는 구조적으로 번호 오류가 난다(Fig. 8c) |

#### Fig. 4 — Edge map 유무 비교 ([원문 보기, PDF p.6](https://openaccess.thecvf.com/content_CVPR_2019/papers/Cui_ToothNet_Automatic_Tooth_Instance_Segmentation_and_Identification_From_Cone_Beam_CVPR_2019_paper.pdf#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) GT, (b) bNet(edge map 없음), (c) bENet(edge map 있음)의 axial 슬라이스 확대 + 3D 재구성 | 행별로 비교: 1행 치체(body), 2행 인접 치아가 닿는 치관(crown), 3행 치조골과 대비가 낮은 치근(root) | edge map이 특히 **치근-치조골 경계**와 **맞닿은 치관**에서 경계를 살린다. 수치로는 DSC +2.25%p(Table 1) |

#### Fig. 5 — Spatial relation 유무에 따른 번호 부여 ([원문 보기, PDF p.6](https://openaccess.thecvf.com/content_CVPR_2019/papers/Cui_ToothNet_Automatic_Tooth_Instance_Segmentation_and_Identification_From_Cone_Beam_CVPR_2019_paper.pdf#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) bESNet, (b) fullNet의 번호 부여 결과. 빨간색 = 번호 오류 | 1행: 좌우 중절치 혼동. 2행: 방향이 틀어진 견치 때문에 측절치 번호가 끌려감. 빨간 박스: 작은 치아 검출 | 번호 부여는 "형태"만으로는 부족하고 "주변 치아와의 위치 관계"가 있어야 한다. 이 직관은 이후 Cui 2022의 centroid·skeleton 기반 설계로 이어진다 |

#### Fig. 6 — 기존 레벨셋 방법(Gan et al.)과 비교 ([원문 보기, PDF p.7](https://openaccess.thecvf.com/content_CVPR_2019/papers/Cui_ToothNet_Automatic_Tooth_Instance_Segmentation_and_Identification_From_Cone_Beam_CVPR_2019_paper.pdf#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) Gan et al. [11], (b) ToothNet. 1행 close bite, 2행 open bite | close bite에서 기존 방법은 위아래 치아 경계를 못 찾고, open bite에서도 치근(빨간 박스)이 거칠다 | 학습 데이터에 open bite가 없었는데도 open bite에서 동작했다고 주장. 단 정량 비교는 open bite 2세트뿐 |

#### Fig. 7 — 정성 결과 갤러리 ([원문 보기, PDF p.8](https://openaccess.thecvf.com/content_CVPR_2019/papers/Cui_ToothNet_Automatic_Tooth_Instance_Segmentation_and_Identification_From_Cone_Beam_CVPR_2019_paper.pdf#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 3개 스캔(#167/236, #38/206, #82/225)의 슬라이스 + 3D 모델 우측·정면·좌측 뷰 | 색 = 치아 번호(Fig. 3). 2번째 예시의 빨간 점선 박스 = 발치된 어금니 위치 | 결손치(발치된 치아)가 있어도 남은 치아의 번호를 올바르게 붙였다 |

#### Fig. 8 — 실패 사례와 사랑니 ([원문 보기, PDF p.8](https://openaccess.thecvf.com/content_CVPR_2019/papers/Cui_ToothNet_Automatic_Tooth_Instance_Segmentation_and_Identification_From_Cone_Beam_CVPR_2019_paper.pdf#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 임플란트 금속 아티팩트로 극단적 gray value, (b) 방향이 틀어진 치아, (c) 검출은 됐지만 번호가 틀린 사랑니(빨간색) | (a)는 분할 실패, (b)는 번호 실패, (c)는 라벨 정의상 불가피한 오류 | 실패 원인이 전부 "학습 데이터에 없던 분포"다. 20개 스캔 학습의 한계가 그대로 드러난다 |

**실패 사례**: (1) 임플란트 등 **금속 아티팩트**가 있으면 분할 실패(Fig. 8a). (2) **방향이 비정상인 치아**는 번호 부여 실패(Fig. 8b, 학습 데이터에 없던 형태). (3) **사랑니**는 라벨 정의에서 빠져 있어 검출은 되지만 번호는 항상 틀림(Fig. 8c). 금속 아티팩트는 치과 로봇이 마주칠 기존 보철·임플란트 환자에서 흔하므로 치명적인 한계다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

부품을 하나씩 추가할 때의 분할 정확도(Table 1, Table 4, 테스트 8 스캔):

```mermaid
xychart-beta
    title "ToothNet 구성요소 누적 추가에 따른 DSC (%)"
    x-axis ["bNet", "bENet (+Edge)", "bESNet (+SM)", "fullNet (+SR)"]
    y-axis "DSC (%)" 85 --> 95
    bar [89.73, 91.98, 92.07, 92.37]
```

번호 정확도(FA)가 더 크게 움직인다(Table 1, Table 4):

```mermaid
xychart-beta
    title "ToothNet 구성요소 누적 추가에 따른 번호 정확도 FA (%)"
    x-axis ["bNet", "bENet (+Edge)", "bESNet (+SM)", "fullNet (+SR)"]
    y-axis "FA (%)" 85 --> 100
    bar [90.54, 92.79, 93.24, 96.85]
```

ROI 개수에 따른 NMS vs Similarity Matrix DSC(Table 2; 막대 = SM, 선 = NMS):

```mermaid
xychart-beta
    title "ROI 개수별 DSC: SM 막대 vs NMS 선 (%)"
    x-axis ["ROI 32", "ROI 16", "ROI 12", "ROI 8"]
    y-axis "DSC (%)" 70 --> 95
    bar [92.10, 92.07, 91.77, 89.86]
    line [91.98, 91.08, 86.76, 77.07]
```

### 3.2 핵심 수치 표

| 방법 | DSC ↑ | HD95 (mm) ↓ | 기타 지표 | 비고 |
| --- | --- | --- | --- | --- |
| bNet (3D Mask R-CNN 기본) | 89.73% | 원문 미보고 | DA 96.39% · FA 90.54% | Table 1 |
| bENet (+Edge map) | 91.98% | 원문 미보고 | DA 97.75% · FA 92.79% | Table 1, ROI 32 + NMS |
| bESNet (+Similarity Matrix) | 92.07% | 원문 미보고 | DA 98.20% · FA 93.24% | Table 4, ROI 16 |
| **fullNet (+Spatial Relation)** | **92.37%** | 원문 미보고 | **DA 99.55% · FA 96.85%** | Table 4, 최종 모델 |
| Gan et al. [11] (level-set, 수동 초기화) | 87.12% | 원문 미보고 | ASSD 0.32 mm | open bite 2세트, Sec. 4.2 |
| **ToothNet** (같은 2세트) | **92.64%** | 원문 미보고 | **ASSD 0.14 mm** | Sec. 4.2 |

- 지표 정의: DA = |D∩G| 중 검출된 치아 비율, FA = 검출된 치아 중 번호가 맞는 비율(식 6). HD/HD95는 보고하지 않았다.
- Table 2 전체(DSC / DA / FA): ROI 32 — NMS 91.98/97.75/92.79, SM 92.10/98.20/93.24 · ROI 16 — NMS 91.08/95.49/90.54, SM 92.07/98.20/93.24 · ROI 12 — NMS 86.76/83.33/77.93, SM 91.77/96.85/90.99 · ROI 8 — NMS 77.07/68.92/65.32, SM 89.86/88.29/82.91.
- 참고: 후속 논문(Cui et al., Nat. Commun. 2022) 본문은 ToothNet의 성능을 "8개 테스트 스캔에서 평균 Dice 93.3%"로 인용하는데, ToothNet 원문 표에서는 93.3%를 찾을 수 없다(최종 92.37%). 인용 수치 불일치로 보인다.

### 3.3 Ablation — 무엇이 효과가 있었나

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| Edge map 추가 (bNet → bENet) | DSC 89.73 → 91.98% (+2.25%p), FA 90.54 → 92.79% | 경계 대비가 약한 치근·맞닿은 치관에서 효과(Fig. 4) |
| NMS → Similarity Matrix (ROI 12) | DSC 86.76 → 91.77%, FA 77.93 → 90.99% | ROI 수가 적을수록 SM의 이득이 커짐. ROI 12 + SM이 ROI 32 + NMS(91.98%)와 비슷 |
| NMS → SM의 자원 효과 (Table 3) | ROI 32 NMS: 9.3 GB · 34.0 h → ROI 12 SM: 5.4 GB · 23.5 h | 3D에서 GPU 메모리가 ROI 수를 제한하는 문제를 완화. 단 본문의 "44.7% training hours and 72.2% GPU memory" 표현은 표 수치(23.5/34.0, 5.4/9.3)와 비율이 맞지 않음 |
| Spatial relation 추가 (bESNet → fullNet) | DA 98.20 → 99.55%, FA 93.24 → 96.85% (+3.61%p), DSC 92.07 → 92.37% | 번호 부여에 가장 큰 영향. 분할 성능 기여는 작음 |

## 4. 방법 핵심

- **입력/출력**: 입력은 128×128×128 CBCT 패치(학습 시 스캔당 150개 무작위 crop, 치조골 능선 주변). 테스트는 stride 32 sliding window. 출력은 치아별 마스크 + 클래스 + 3D 박스 + ISO 번호.
- **백본**: 3D Mask R-CNN(Girdhar et al.의 3D RPN 구조 차용). 백본은 3D conv 5층. 치아 크기가 비슷하다는 점을 이용해 anchor를 위치당 1개로 줄임.
- **핵심 아이디어**:
  1. **Edge map 사전 예측**: GT 경계(binary)에 Gaussian(σ = 0.1)을 씌운 edge map을 3개 레벨 decoder에서 MSE로 deep supervision.
  2. **Similarity Matrix(SM)**: top-256 proposal 쌍마다 특징을 concat → FC로 "같은 치아인가"를 이진 분류. 테스트에서 S_ij > 0.5면 분류 점수 낮은 쪽 제거. IoU 기반 NMS를 특징 기반으로 대체.
  3. **Spatial Relation Component**: Relation Networks(Hu et al.)처럼 다른 proposal의 형상 특징을 박스 기하 기반 가중치로 합산해 번호 branch에 추가 입력.
- **손실 함수**: L = L_cls + L_box + L_seg + L_id(log-softmax) + λ·L_SM(λ = 0.5). Edge map 단계는 다중 레벨 MSE.
- **학습 설정**: PyTorch, GeForce 1080Ti 1장, Adam(lr 0.001 고정). Edge map 10 epoch 학습 후 고정 → 분할·번호 sub-network 10 epoch. 총 약 30시간(stage 1: 6 h, stage 2: 24 h). 추론 시간은 원문 미확인.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| CBCT 치아 instance segmentation + 번호 부여를 처음으로 딥러닝으로 end-to-end 처리(저자 주장) | 데이터가 **20 스캔(테스트 8)** 뿐이라 통계적 신뢰도가 낮고 외부 검증이 없음 |
| 3D에서 ROI 수가 GPU 메모리에 막히는 문제를 SM으로 실용적으로 해결(Table 2, 3) | 사랑니 제외, 금속 아티팩트·비정상 방향 치아에서 실패(Fig. 8) |
| ablation이 부품 단위로 깔끔하게 분리됨 | HD/HD95 미보고, 비교 대상이 레벨셋 1편(그것도 2세트)뿐 |
| 번호 부여에 "주변 치아 관계"가 필요하다는 점을 수치로 보여줌(FA +3.61%p) | 치조골·하치조관 등 주변 해부 구조는 다루지 않음. 128³ 패치 단위라 ROI 위치 선정(치조골 능선 주변 crop)에 사전 지식이 필요 |

**재현성**: 코드 ☐ (원문에 공개 언급 없음) · 가중치 ☐ · 데이터 ☐ (proprietary) — 라이선스 해당 없음. 재현하려면 3D Mask R-CNN을 직접 구현해야 한다.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**: 모델·코드·데이터는 없다. 가져갈 것은 **평가 방법**이다. 로봇이 "특정 번호의 치아"를 작업 대상으로 지정하려면 분할 Dice와 별개로 **검출률(DA)과 번호 정확도(FA)**를 따로 측정해야 한다. 우리 평가 프로토콜에 이 두 지표를 넣을 근거로 쓸 수 있다.
- **주의할 점**:
  - 2019년 기준선이다. 지금은 nnU-Net 계열 multi-class 분할(예: DentalSegmentator, ToothFairy2 계열)이 공개 가중치와 함께 있어 이 구조를 다시 구현할 이유가 거의 없다.
  - 치아만 다루므로 로봇 안전 마진에 필요한 **악골·하치조관(IAN)** 정보는 전혀 얻을 수 없다.
  - 금속 아티팩트 실패(Fig. 8a)는 임플란트·보철 환자가 많은 우리 사용 시나리오에서 바로 문제가 된다.
  - 20 스캔, 단일 기관(장비·FOV 정보도 원문 미확인) 결과라 도메인 갭을 추정할 근거가 없다.
- **다음 액션**:
  - [ ] 우리 분할 평가 지표에 치아 검출률(DA)·번호 정확도(FA)를 추가할지 결정 — 담당자 미정 — 기한 미정
  - [ ] 사랑니·결손치·금속 보철 케이스를 별도 하위셋으로 분리해 평가하는 규칙 마련(이 논문의 실패 유형 기준) — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Cui et al. 2022, Tooth & Alveolar Bone (Nat. Commun.)](../2022/2022_Cui_ToothAlveolarBone.md) | **후속 연구**(같은 1저자). ToothNet을 비교 대상으로 포함(Supplementary Table 3: 외부셋, 3172 스캔 학습 시 ToothNet 90.6% vs 제안법 92.5%) |
| [AACNet 2026](../2026/2026_AACN_ToothSeg.md) | 후속 연구. ToothNet을 Mask R-CNN 계열 선행 연구로 인용 |
| [Shaheen et al. 2021, Multi-class Tooth](../2021/2021_Shaheen_MultiClassTooth.md) | 후속 비교 대상: 치아 다중 클래스 분할 |
| [Wang et al. 2021, Multiclass Orthodontics](../2021/2021_Wang_MulticlassOrthodontics.md) | 후속 비교 대상: 교정용 다중 클래스 CBCT 분할 |
| [Dot et al. 2024, DentalSegmentator](../2024/2024_Dot_DentalSegmentator.md) | 현재 실무 대안: 공개 가중치 기반 다중 구조 분할 |
| [Wang et al. 2024, STS Challenge](../2024/2024_Wang_STSChallenge.md) | 치아 분할 벤치마크(후속) |
| [ToothSeg 2025](../2025/2025_ToothSeg.md) | 후속 CBCT 치아 분할 연구 |
