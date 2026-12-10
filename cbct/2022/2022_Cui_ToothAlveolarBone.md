# [Cui 2022 / Nat. Commun.] A fully automatic AI system for tooth and alveolar bone segmentation from cone-beam CT images

> **한 줄 요약**: ROI 검출 → 치아 skeleton 기반 instance 분할 → Haar 필터 강화 치조골 분할을 하나로 묶은 완전 자동 시스템을 15개 기관·4,938 스캔으로 검증해, 외부 12개 클리닉에서도 치아 Dice 92.5%, 치조골 Dice 93.8%를 유지하고 전문가 수작업 대비 정확도는 비슷하면서 시간은 약 96.7% 줄였다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Zhiming Cui, Yu Fang, Lanzhuju Mei, Bojun Zhang 외 총 16명(교신: Dinggang Shen 등) · ShanghaiTech University, University of Hong Kong, Shanghai United Imaging Intelligence, 상하이 제9인민병원, 충칭의대 구강병원, 항저우 제1인민병원 등 9개 기관 |
| 학회/저널 · 연도 | Nature Communications 13, 2096 (2022) · DOI 10.1038/s41467-022-29637-2 · CC BY 4.0 |
| 링크 | [Paper (Nature)](https://www.nature.com/articles/s41467-022-29637-2) · [PMC9018763](https://pmc.ncbi.nlm.nih.gov/articles/PMC9018763/) · arXiv: 없음 · Code: 원문에 Baidu Netdisk 링크 제공(학술용 한정) · Data: 50 스캔 일부 공개(Baidu Netdisk) — 링크·비밀번호는 원문 "Data/Code availability" 참조 |
| 태스크 | 치아 instance segmentation + FDI 번호 부여 + 치조골(상악/하악) 분할, 완전 자동 |
| 대상 구조 | 개별 치아(제3대구치 포함), 상악골(midface/maxillary bone), 하악골. **하치조관(IAN)은 대상 아님** |
| 데이터 | 15개 기관 4,938 스캔 / 4,215명. 내부 3개 병원 4,531 스캔(학습·검증 3,172 / 내부 테스트 1,359), 외부 12개 클리닉 407 스캔 / 404명. 원본 해상도 0.12–0.50 mm(Table 1), 0.4 mm 등방성으로 리샘플. 15개 이상 제조사(Planmeca, Vatech, Sirona, Carestream 등) |
| 핵심 지표 | 내부: 치아 Dice 94.1% · ASD 0.17 mm / 치조골 Dice 94.5% · ASD 0.33 mm. 외부: 치아 92.5% · 0.21 mm / 치조골 93.8% · 0.40 mm (Table 2). HD는 미보고 |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#CBCT` `#tooth-instance-segmentation` `#alveolar-bone` `#multi-center` `#external-validation` `#V-Net` `#skeleton` `#clinical-validation`

---

## 1. 3줄 요약

1. **문제** — 기존 딥러닝 치아 분할은 ROI를 수동으로 잡아야 했고(예: ToothNet, CGDNet), 치조골은 따로 다뤘으며, 10–30 스캔 규모 단일 기관 데이터로만 검증돼 실제 임상 장비·환자 다양성에서 통하는지 알 수 없었다.
2. **방법** — (1) V-Net으로 치아 영역 ROI 검출, (2) 치아 centroid·skeleton offset을 예측해 clustering으로 개별 치아를 나눈 뒤 multi-task V-Net(마스크 + 경계 + 치근단 + FDI 분류)으로 치아별 정밀 분할, (3) Haar wavelet으로 뼈 경계를 강조한 영상을 원본과 함께 cascaded V-Net에 넣어 상악·하악골 분할, (4) 겹치는 voxel은 확률이 높은 쪽으로 병합.
3. **결과** — 외부 407 스캔(학습에 없던 12개 클리닉)에서 치아 Dice 92.5%, 치조골 93.8%. 외부 100 스캔에서 전문가 2명(치아 91.9%, 92.1%)보다 약간 높은 92.4%, 스캔당 시간은 147–160분 → 0.23분(표 기준). AI 초안 + 전문가 수정 시 4.3–4.9분, 100건 중 12건만 수정 필요.

## 2. 그림으로 보는 논문

> Figure 링크는 Nature 원문 figure 페이지와 PMC figure 페이지를 함께 걸었다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력 CBCT<br/>원본 0.12–0.50 mm"] --> P["전처리<br/>0.4 mm 등방 리샘플<br/>강도 0–2500 clip 후 0–1 정규화"]
    P --> R["ROI 검출 V-Net<br/>치아 foreground 이진 분할, 256³ 패치, BCE"]
    R --> T1["Step 1: centroid V-Net + skeleton V-Net<br/>3D offset map + 치아 마스크"]
    T1 --> T2["Density-peak clustering<br/>개별 치아 분리 + 번호 인식"]
    T2 --> T3["Step 2: multi-task V-Net, 96³<br/>입력 3채널: centroid map, skeleton map, ROI 영상<br/>출력: 치아 마스크, 경계, 치근단, FDI 분류"]
    P --> B1["Haar wavelet 필터<br/>뼈 경계 대비 강화"]
    B1 --> B2["원본 + 필터 영상 결합<br/>cascaded V-Net, 256³ 패치"]
    B2 --> B3["3채널 출력<br/>배경, 상악골 midface, 하악골"]
    T3 --> M["병합<br/>치아와 뼈가 겹치는 voxel은 확률 큰 쪽 선택"]
    B3 --> M
    M --> O["출력: 개별 치아 마스크 + 상악골·하악골 마스크"]
```

### 2.2 핵심 Figure 해설

#### Fig. 1 — 다기관 데이터 특성과 기관별 분할 결과 ([Nature](https://www.nature.com/articles/s41467-022-29637-2/figures/1) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9018763/figure/Fig1/))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 제조사별 강도 히스토그램, (b) 내부/외부 데이터 분할 구조, (c) 4개 센터 세트의 2D·3D 분할 결과 | (a)에서 곡선이 제조사마다 크게 어긋나는 정도가 도메인 갭의 크기. (b)는 70/30 내부 분할 + 외부 407(그중 100은 전문가 비교용) | **같은 "CBCT"라도 제조사·프로토콜마다 강도 분포가 전혀 다르다**는 것을 한 장으로 보여준다. 대규모 다기관 데이터가 필요한 이유 |

#### Fig. 2 — AI 시스템 전체 구조 ([Nature](https://www.nature.com/articles/s41467-022-29637-2/figures/2) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9018763/figure/Fig2/))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 입력 CBCT → (b) morphology-guided 치아 네트워크 → (c) cascaded 뼈 네트워크 → (d) 치아·치조골 마스크 출력 | 위쪽 경로(치아)와 아래쪽 경로(뼈)가 **병렬**로 돌고 마지막에 합쳐진다. 치아 경로는 다시 "검출(skeleton) → 개별 분할" 2단계 | 치아를 박스(ToothNet)나 점이 아니라 **skeleton**으로 표현해 치근처럼 길고 휜 구조를 안정적으로 잡는다. 세부 네트워크 구조는 Supplementary Figs. 2–5 |

#### Fig. 3 — 치과적 이상 유형별 성능 ([Nature](https://www.nature.com/articles/s41467-022-29637-2/figures/3) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9018763/figure/Fig3/))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 정상 / 결손치 / 부정교합 / 금속 아티팩트 그룹별 Dice와 sensitivity | 정상 그룹을 기준선으로 놓고 각 이상 그룹이 얼마나 떨어지는지 본다 | 결손치·부정교합은 거의 차이 없고, **금속 아티팩트에서만 소폭 하락**. 초록상 어려운 케이스 평균 Dice는 치아 91.5%, 치조골 93.0% (그룹별 정확한 수치는 그림에만 있음, 원문 미확인) |

#### Fig. 4 — 이상 케이스의 정성 결과 ([Nature](https://www.nature.com/articles/s41467-022-29637-2/figures/4) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9018763/figure/Fig4/))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a, b) 금속 아티팩트, (c, d) 결손치, (e, f) 부정교합, (g, h) 정상 | 각 케이스에서 슬라이스 위 분할 경계와 3D 모델을 비교. (e)의 빨간 박스 = 매복치 | 충전물·임플란트·금속 크라운으로 경계가 번진 영상에서도 개별 치아와 뼈를 분리했다고 보여준다. 단 "잘 된 예시"를 고른 그림이다 |

#### Fig. 5 — AI vs 전문가 2명 정성 비교 ([Nature](https://www.nature.com/articles/s41467-022-29637-2/figures/5) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9018763/figure/Fig5/))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 같은 스캔에 대한 AI, Expert-1, Expert-2의 3D 재구성 | 표면 매끄러움을 비교 | 전문가는 2D 슬라이스 단위로 그려 3D 표면이 거칠고, AI는 3D로 분할해 더 매끄럽다. 로봇 경로 계획용 mesh 품질 관점에서 의미 있음 |

#### Fig. 6 — 나이에 따른 치아 부피·밀도 변화 ([Nature](https://www.nature.com/articles/s41467-022-29637-2/figures/6) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9018763/figure/Fig6/))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 연령대별 치아 종류마다 부피·강도(밀도) 곡선 (GT 라벨 기준) | x축 연령대, y축 부피/강도 | 분할 결과라기보다 데이터셋 기반 임상 관찰. 10대에 부피 급증, 50세 이후 감소. 우리 프로젝트와의 직접 관련성은 낮음 |

**실패 사례**: 논문에 명시적 실패 그림은 없다. 대신 표와 본문에서 읽히는 약점은 다음과 같다.
- **금속 아티팩트**에서 성능이 소폭 하락(Fig. 3).
- **제3대구치**가 가장 낮음(내부 91.5%, 외부 91.3%). 형태 변이가 크고 없는 환자가 많기 때문이라고 설명.
- **치근 과·과소 분할**: 외부 100 스캔 중 12건은 전문가가 수정 필요(주로 치근).
- **최악 케이스의 꼬리**: Table 2의 범위(최솟값)를 보면 내부 제3대구치 Dice 52.9%, 외부 상악골 Dice 57.9%까지 떨어지는 스캔이 있다. 평균만 보면 놓치는 부분이다.
- CBCT 해상도 한계로 **치관 표면 디테일**이 부족(저자가 구강 스캐너 융합을 향후 과제로 언급).

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

외부 테스트셋 치아 Dice, 학습 데이터 규모별 비교(Supplementary Table 3; 막대 = 3,172 스캔 학습, 선 = 100 스캔 학습):

```mermaid
xychart-beta
    title "외부셋 치아 Dice: 3172 스캔 학습 막대 vs 100 스캔 학습 선 (%)"
    x-axis ["ToothNet", "MWTNet", "CGDNet", "Proposed"]
    y-axis "Dice (%)" 80 --> 95
    bar [90.6, 90.4, 91.0, 92.5]
    line [84.9, 83.7, 85.8, 87.6]
```

치아 종류별 Dice(Table 2; 막대 = 내부 1,359 스캔, 선 = 외부 407 스캔):

```mermaid
xychart-beta
    title "치아 종류별 Dice: 내부 막대 vs 외부 선 (%)"
    x-axis ["중절치", "측절치", "견치", "제1소구치", "제2소구치", "제1대구치", "제2대구치", "제3대구치"]
    y-axis "Dice (%)" 88 --> 97
    bar [93.9, 93.7, 95.2, 95.0, 94.9, 94.6, 93.4, 91.5]
    line [92.6, 92.4, 94.2, 93.3, 92.9, 92.6, 91.7, 91.3]
```

AI vs 전문가(Table 3, 외부 100 스캔):

```mermaid
xychart-beta
    title "외부 100 스캔 치아 Dice: 전문가 vs AI (%)"
    x-axis ["Expert-1", "Expert-2", "AI system"]
    y-axis "Dice (%)" 90 --> 94
    bar [91.9, 92.1, 92.4]
```

### 3.2 핵심 수치 표

| 방법 | Dice ↑ | HD95 (mm) ↓ | 기타 지표 | 비고 |
| --- | --- | --- | --- | --- |
| ToothNet (재학습, 3,172 스캔) | 치아 90.6% | 미보고 | 뼈 분할 불가 | Supp. Table 3, 외부셋 |
| MWTNet (재학습, 3,172 스캔) | 치아 90.4% | 미보고 | 뼈 분할 불가 | Supp. Table 3, 외부셋 |
| CGDNet (재학습, 3,172 스캔) | 치아 91.0% | 미보고 | 뼈 분할 불가 | Supp. Table 3, 외부셋 |
| **Proposed — 내부 테스트(1,359)** | **치아 94.1% · 뼈 94.5%** | 미보고 | Sen 93.9 / 93.8% · ASD 0.17 / 0.33 mm | Table 2 |
| **Proposed — 외부 테스트(407)** | **치아 92.5% · 뼈 93.8%** | 미보고 | Sen 92.1 / 93.5% · ASD 0.21 / 0.40 mm | Table 2 (본문은 치아 92.54%로 표기) |
| 세부: 상악골 / 하악골 (내부) | 94.1% / 94.8% | 미보고 | ASD 0.35 / 0.29 mm | Table 2 |
| 세부: 상악골 / 하악골 (외부) | 93.0% / 94.5% | 미보고 | ASD 0.47 / 0.33 mm | Table 2 |
| Expert-1 / Expert-2 (외부 100) | 치아 91.9 / 92.1% · 뼈 92.7 / 93.0% | 미보고 | 147 / 160분 per scan | Table 3 |
| **AI (외부 100)** | **치아 92.4% · 뼈 93.3%** | 미보고 | 0.23분 per scan, AI 보조 시 전문가 4.3 / 4.9분, 수정 12/100 | Table 3, 차이 p < 0.05 |

원문 내 불일치(기록용):
- 해상도: Methods는 "0.2 to 1.0 mm", Table 1은 0.12–0.50 mm, Discussion은 "0.2–0.6 mm".
- Expert-2 시간: Table 3은 160분, 본문은 169분.
- AI 시간: Table 3은 0.23분, 본문은 "17 s".
- 본문 "4,215명(4,938 스캔)을 내부 데이터셋으로" 표현은 Table 1과 맞지 않는다. Table 1 기준 내부는 4,531 스캔 / 3,811명, 외부 407 / 404명이며 합계가 4,938 / 4,215다.

### 3.3 Ablation — 무엇이 효과가 있었나

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| Skeleton 입력 제거 (w/o S) | 치아 Dice 내부 94.1 → 91.8%, 외부 92.5 → 91.1% | skeleton이 개별 치아 형상 가이드로 가장 큰 기여 (Supp. Table 2) |
| Multi-task(경계·치근단) 제거 (w/o M) | 치아 Dice 내부 94.1 → 92.7%, ASD 0.17 → 0.23 mm. 외부 92.5 → 91.4%, ASD 0.21 → 0.29 mm | Dice보다 **ASD(표면 거리)** 개선 효과가 큼. 경계 품질이 중요한 응용이면 필수 |
| Haar 필터 제거 (w/o H) | 뼈 Dice 내부 94.5 → 91.8%, ASD 0.33 → 0.54 mm. 외부 93.8 → 90.2%, ASD 0.40 → 0.67 mm | 단순한 고전 필터 하나가 뼈 경계 ASD를 크게 줄임 |
| 학습 데이터 100 → 3,172 스캔 | 제안법 외부 치아 Dice 87.6 → 92.5% (100+ 증강은 88.3%) | 데이터 증강보다 실제 다기관 데이터 확대가 훨씬 효과적 (Supp. Table 3) |

## 4. 방법 핵심

- **입력/출력**: 전체 CBCT 볼륨 → 0.4 mm 리샘플. ROI·뼈 네트워크는 256³ 패치, 개별 치아 네트워크는 치아 centroid 중심 96³ 패치(3채널). 출력은 FDI 번호가 붙은 개별 치아 마스크 + 상악골·하악골 마스크.
- **백본**: 모든 단계가 V-Net. 치아 분류 head는 encoder 뒤 max-pooling + FC 3층.
- **핵심 아이디어**:
  1. **Hierarchical morphology-guided 치아 분할**: centroid와 skeleton을 3D offset map으로 회귀 → density-peak clustering으로 개별 치아 분리 → skeleton을 입력 채널로 준 multi-task 분할(저자들의 선행 연구를 시스템에 통합).
  2. **Filter-enhanced 뼈 분할**: Haar wavelet 변환 영상 + 원본을 cascaded V-Net에 입력.
  3. **완전 자동 + 대규모 다기관 검증**: ROI 수동 지정 없이 원본 CBCT부터 끝까지 처리, 15개 기관·4,938 스캔, 외부 12개 클리닉으로 일반화 검증, 전문가 비교와 AI 보조 시간 측정.
- **손실 함수**: ROI는 BCE. 치아 분할은 BCE, offset·경계·치근단은 L2. 뼈는 3클래스 cross-entropy.
- **학습 설정**: PyTorch, Adam(lr 0.001), batch 1, 검증 성능이 5 epoch 동안 변하지 않으면 종료, Tesla V100 1장. 추론 약 17초/스캔(본문) 또는 0.23분(Table 3). 데이터 증강 세부는 원문 미확인.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 15개 기관, 15종 이상 제조사, 4,938 스캔의 대규모 다기관 검증. 외부 407 스캔에서 성능 하락이 1–2%p 수준 | HD/HD95 미보고 → 최악 오차 거리를 알 수 없음. Table 2 최솟값(예: 외부 상악골 57.9%)을 보면 꼬리 위험이 존재 |
| 치아 + 치조골을 하나의 완전 자동 시스템으로 처리 | **하치조관(IAN), 상악동** 등 수술 안전 구조는 없음 |
| 전문가 비교 + AI 보조 워크플로 시간 측정(96.7% 단축, 수정 12/100) | 데이터 전부 중국 기관, 후향적 연구. 인종·지역 차이 미검증 |
| ablation이 표면 거리(ASD)까지 보고해 각 부품의 경계 품질 기여가 분명 | 0.4 mm 리샘플 → 미세 구조(치근단, 얇은 피질골) 해상도 손실 가능 |
| 일부 데이터(50 스캔)와 코드 공개 | 코드·데이터가 Baidu Netdisk에만 있고 **학술용 한정**. 비교 실험 결과는 Supplementary에만 있음. 수치 불일치 다수(3.2 참조) |

**재현성**: 코드 ☑ (Baidu Netdisk, "academic research only") · 가중치 ☐ (코드 패키지 포함 여부 원문 미확인) · 데이터 △ (원본 CBCT 50 스캔만 공개, 라벨 포함 여부 원문 미확인; 전체 데이터는 비공개) — 논문 자체는 CC BY 4.0.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **설계 패턴**: "ROI 검출 → 치아 instance(번호 포함) → 뼈 분할 → 확률 기반 병합" 구조는 로봇용 해부 인식 파이프라인의 기본 골격으로 그대로 참고할 수 있다. 우리가 추가할 것은 같은 병합 단계에 **하치조관 분할 branch**를 넣는 것이다.
  - **평가 설계**: 내부/외부(미학습 기관) 분리, 이상 케이스(결손·부정교합·금속) 하위 그룹 평가, 전문가 대비·AI 보조 시간 측정 방식은 우리 검증 계획의 템플릿으로 쓸 만하다.
  - **Haar 필터 + 원본 입력**: 구현이 쉽고 뼈 ASD를 크게 줄였다(외부 0.67 → 0.40 mm). 우리 악골 분할에 바로 시도해 볼 수 있다.
  - 공개된 50 스캔은 외부 테스트용으로 쓸 수 있다(AACNet 2026도 이 데이터에서 20 케이스를 외부 테스트로 사용). 라벨 포함 여부는 먼저 확인해야 한다.
- **주의할 점**:
  - **IAN이 없다.** 임플란트·발치 로봇의 핵심 안전 구조가 빠져 있으므로 이 시스템만으로는 안전 마진을 계산할 수 없다. 하치조관 전용 모델(Jaskari 2020, Cipriano 2022, ToothFairy 계열)과 조합해야 한다.
  - **평균 Dice ≠ 안전성.** 로봇에는 최악 케이스와 표면 거리 오차가 중요하다. 이 논문은 HD95를 보고하지 않았고, Dice 최솟값이 50%대인 스캔이 존재한다. 우리 평가는 반드시 HD95·최악 케이스 분포를 포함해야 한다.
  - **해상도**: 0.4 mm로 리샘플하므로 서브 mm 정밀도가 필요한 드릴링 경로 계획에는 원해상도 재분할이나 후처리 정제가 필요할 수 있다.
  - **라이선스**: 코드가 학술용 한정이라 상용 로봇 제품에 직접 넣을 수 없다. 아이디어만 참고하고 구현은 별도로 해야 한다.
  - **도메인 갭**: 중국 기관 데이터, 우리 장비(제조사·FOV·kVp)와의 차이를 Fig. 1a처럼 강도 히스토그램으로 먼저 확인해야 한다.
- **다음 액션**:
  - [ ] Baidu Netdisk 공개 데이터(50 스캔)와 코드 패키지의 실제 구성(라벨·가중치 포함 여부, 라이선스 문구) 확인 — 담당자 미정 — 기한 미정
  - [ ] 우리 CBCT 장비 데이터의 강도 히스토그램을 제조사별로 그려 도메인 갭 정도 파악(Fig. 1a 방식) — 담당자 미정 — 기한 미정
  - [ ] 분할 평가 지표에 HD95·ASD·최악 케이스 분포(최솟값, 5 percentile) 추가 — 담당자 미정 — 기한 미정
  - [ ] 악골 분할 baseline에 Haar wavelet 입력 채널 추가 실험 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Cui et al. 2019, ToothNet](../2019/2019_Cui_ToothNet.md) | **선행 연구**(같은 1저자). 본 논문 비교 대상(Supp. Table 3) |
| [Jaskari et al. 2020, Mandibular Canal](../2020/2020_Jaskari_MandibularCanal.md) | 보완 관계: 본 논문에 없는 하치조관 분할 |
| [Cipriano et al. 2022, IAN Label Propagation](../2022/2022_Cipriano_IANLabelPropagation.md) | 보완 관계: 하치조관(IAN) 분할과 라벨 확장 |
| [Shaheen et al. 2021, Multi-class Tooth](../2021/2021_Shaheen_MultiClassTooth.md) | 동시대 비교 대상: 치아 다중 클래스 분할 |
| [Wang et al. 2021, Multiclass Orthodontics](../2021/2021_Wang_MulticlassOrthodontics.md) | 동시대 비교 대상: 치아·악골 다중 클래스 분할 |
| [Dot et al. 2024, DentalSegmentator](../2024/2024_Dot_DentalSegmentator.md) | 후속 대안: 공개 가중치 기반 다중 구조 분할 |
| [Bolelli et al. 2024, ToothFairy](../2024/2024_Bolelli_ToothFairy.md) | 보완 관계: IAN 분할 벤치마크 |
| [Bolelli et al. 2025, ToothFairy2](../2025/2025_Bolelli_ToothFairy2.md) | 후속: 치아·악골·IAN 등 다중 구조 데이터셋 |
| [AACNet 2026](../2026/2026_AACN_ToothSeg.md) | 후속 연구: 본 논문을 인용하고 본 논문 공개 데이터 20 케이스를 외부 테스트로 사용 |
