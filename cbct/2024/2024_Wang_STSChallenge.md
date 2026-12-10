# [STS 2023] STS MICCAI 2023 Challenge: Grand challenge on 2D and 3D semi-supervised tooth segmentation

> **한 줄 요약**: 라벨 12개 + 비라벨 300개 CBCT로 치아를 분할하는 semi-supervised 챌린지(MICCAI 2023, 434팀 참가) 결과 보고서로, CBCT 트랙 1위가 Dice 84.42%에 그쳐 "라벨 12개 + pseudo-label"로는 아직 임상 수준에 못 미친다는 것을 보여주었고, 상위권 해법은 nnU-Net + pseudo-label + 다단계 학습으로 수렴했다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Yaqi Wang(교신) 외 26명 · Communication University of Zhejiang, Hangzhou Dianzi University, West China Hospital of Stomatology(Sichuan Univ.), Queen Mary Univ. of London, Shanghai Jiao Tong Univ. 등 (참가 상위팀 전원 공저) |
| 학회/저널 · 연도 | arXiv 프리프린트 2024 (v1: 2024-07-18, "Preprint submitted to Elsevier"). 챌린지 자체는 MICCAI 2023 ToothFairy Workshop 산하(Alibaba Tianchi 플랫폼). 저널 게재: **확인되지 않음**. 참가팀 논문은 별도 LNCS 프로시딩 "Semi-supervised Tooth Segmentation — First MICCAI Challenge, SemiToothSeg 2023"(Springer, 2025)로 출간 |
| 링크 | [arXiv abs](https://arxiv.org/abs/2407.13246) · [HTML](https://arxiv.org/html/2407.13246v1) · [평가 코드 (GitHub)](https://github.com/yefan222/MICCAI-2023-STS) · Data: [STS-Tooth (Zenodo 10597292)](https://zenodo.org/records/10597292), 데이터 논문 [Sci Data 12:117 (2025)](https://doi.org/10.1038/s41597-024-04306-9) · 참가팀 코드: 원문에 링크 없음 |
| 태스크 | Task 1: 파노라마(PXI) 치아 영역 분할, **Task 2: CBCT 치아 영역 3D 분할** (semi-supervised). 치아 vs 배경 분할로, 개별 치아 instance·FDI 번호 없음 |
| 대상 구조 | 치아(전체 영역). 악골·하치조관은 라벨 대상 아님(1위 팀은 자체적으로 상·하악을 추가 분할해 활용) |
| 데이터 | CBCT: Hangzhou Qiantang Dental Hospital + 공개 CTooth. 장비 Instrumentarium OP300, axial 640×640, slice 두께 0.25 mm, 총 두께 99.75 mm. 본선: 학습 라벨 12 + 비라벨 300, 테스트 50 (총 362). in-plane spacing은 **원문 미확인** |
| 핵심 지표 | CBCT 1위(T1): Dice 84.42±5.41 · mIoU 86.61±3.84 · 정규화 HD 0.1595±0.1104 (Table 3) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#CBCT` `#semi-supervised` `#pseudo-label` `#nnU-Net` `#challenge` `#MICCAI2023` `#tooth-segmentation` `#label-efficiency`

---

## 1. 3줄 요약

1. **문제** — 공개 3D CBCT 치아 데이터가 거의 없고, CBCT 한 건(약 400 슬라이스)에 여러 명의 치과의가 오랜 시간 라벨링해야 해서 지도학습 데이터 확보가 어렵다.
2. **방법(챌린지 설계)** — 라벨 12개 + 비라벨 300개 CBCT를 주고 semi-supervised 방법을 겨루게 함. 점수 = 0.4·Dice + 0.3·mIoU + 0.3·(1 − 정규화 HD). 본선은 Docker 제출로 재현성 확보, 상위 7팀 코드 검토.
3. **결과** — CBCT 상위 10팀 Dice 76.64–84.42%. 상위 3팀 모두 nnU-Net 기반, 상위 4팀 중 3팀이 다단계 학습, 상위 7팀 중 6팀이 semi-supervised 사용. 금속 아티팩트와 라벨 부족이 남은 숙제.

## 2. 그림으로 보는 논문

> arXiv HTML 버전의 figure anchor로 링크했다. 이 리뷰는 **CBCT 트랙(Task 2)** 위주로 정리하고 PXI 트랙은 비교용으로만 언급한다.

### 2.1 전체 파이프라인 (다시 그리기)

챌린지 운영 흐름(Fig. 1)과 CBCT 1위 팀(Li et al.)의 해법(4.2절)을 함께 다시 그렸다.

```mermaid
flowchart LR
    subgraph CH["챌린지 운영 - Fig. 1"]
        A["CBCT 수집·라벨링<br/>치과의 15명, 품질 등급 검수"] --> B["예선 2023-06-06 ~ 08-27<br/>라벨 12 + 비라벨 200, 테스트 10"]
        B --> C["본선 2023-09-04 ~ 09-15<br/>라벨 12 + 비라벨 300, 테스트 50"]
        C --> D["Docker 제출·자동 채점<br/>0.4 Dice + 0.3 mIoU + 0.3 x 1-HD"]
        D --> E["상위 7팀 코드 검토<br/>상위 3팀 시상"]
    end
    subgraph T1["CBCT 1위 해법 - Li et al."]
        F["Stage 1<br/>확장 nnU-Net으로 기본 치아 모델<br/>비라벨 pseudo-label 생성·선별"] --> G["Stage 2<br/>상악·하악 분할 서브네트워크"]
        G --> H["Stage 3<br/>악골 정보와 결합해 치아 분할"]
    end
    C -.-> F
```

### 2.2 핵심 Figure 해설

#### Fig. 1 — 챌린지 워크플로 ([원문 보기](https://arxiv.org/html/2407.13246v1#S2.F1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 준비(PXI·CBCT 수집 → 라벨링 → 분할 → 저장) → 진행(다운로드 → 학습 → 테스트 예측 → 제출) → 종료(점수 → 코드 검토 → 순위) | 왼쪽에서 오른쪽으로 3단계. 점수 가중치 0.4 / 0.3 / 0.3 표시 | 본선을 Docker 제출로 바꿔 "테스트셋에 손으로 맞추는" 부정을 막았다. 순위는 가중 합산 점수 기준이라는 점을 기억해야 표를 바르게 읽는다 |

#### Fig. 5 — 데이터 예시 ([원문 보기](https://arxiv.org/html/2407.13246v1#S4.F5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 성인 PXI, (b) 소아 PXI, (c) CTooth, (d) STS-3DTooth 예시 | (c)(d)가 CBCT 트랙 데이터 | CBCT는 공개 CTooth와 병원 수집 데이터를 섞었다. 출처가 섞인 만큼 도메인 차이가 학습 난이도에 영향을 줄 수 있다 |

#### Fig. 3 — CBCT 트랙 box plot과 통계적 유의성 지도 ([원문 보기](https://arxiv.org/html/2407.13246v1#S4.F3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 윗줄 (a)(b)(c): 상위 10팀의 Dice·mIoU·HD 분포. 아랫줄 (d)(e)(f): 팀 간 one-sided Wilcoxon signed-rank 검정(유의수준 5%) 결과 | 팀은 왼쪽부터 순위순. 유의성 지도에서 주황 = X축 팀과 Y축 팀 사이 유의한 차이, 파랑 = 차이 없음 | Dice에서 **T1과 T2는 유의한 차이 없음**, T1과 T6은 유의한 차이 있음. HD는 T6·T10을 빼면 팀 간 유의한 차이가 없다. 즉 1·2위 격차는 통계적으로 확실하지 않다 |

#### Fig. 4 — 순위 안정성 분석 ([원문 보기](https://arxiv.org/html/2407.13246v1#S4.F4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) PXI, (b) CBCT 상위 10팀의 지표별 순위(Dice, mIoU, HD, 가중 합산 "All Metrics") | 지표마다 팀 순위가 얼마나 바뀌는지 본다 | CBCT 종합 7위 팀(T7)은 Dice·mIoU 9위지만 HD 1위. **HD 순위가 가장 크게 흔들린다** → 어떤 지표를 쓰느냐에 따라 "최고 모델"이 바뀐다 |

#### Fig. 7 — CBCT 정성 결과(Qualitative) ([원문 보기](https://arxiv.org/html/2407.13246v1#S5.F7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 첫 줄 3D 렌더링, 아래 세 줄 시상·관상·축상 단면. 왼쪽부터 원본, T1, T2, T6, T10 | 빨강 = GT와 예측 일치, 파랑 = 과소분할(놓친 부분), 초록 = 과분할 | T6·T10 예측에 **본체와 떨어진 작은 조각(discrete label region)** 이 있어 HD가 나빠졌다. T6은 Dice·mIoU 3위인데 이 조각들 때문에 종합 6위로 밀렸다 |

**실패 사례**: (1) 떨어진 위양성 조각 → HD 악화(Fig. 7, T6·T10). 7위 팀(Li et al.)처럼 연결요소 분석 + 형태학 연산(침식·팽창·구멍 채우기)으로 해결 가능. (2) 금속 아티팩트가 정확도를 크게 떨어뜨린다고 저자가 한계로 명시(6.5절). 다만 아티팩트 사례만 따로 정량화한 결과는 없다. (3) 3위 팀(Wang et al.)은 3D를 2D 슬라이스로 바꿔 학습해 3D 공간 정보를 잃었을 수 있다고 지적. (4) ROI를 수동으로 잘라 학습한 팀은 잘리지 않은 입력에서 추론이 부실해질 수 있다고 지적.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

CBCT 트랙 상위 10팀 Dice (Table 3, 팀 번호 = 최종 순위):

```mermaid
xychart-beta
    title "Table 3 CBCT 트랙 상위 10팀 Dice (%)"
    x-axis ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10"]
    y-axis "Dice (%)" 70 --> 90
    bar [84.42, 83.43, 80.58, 80.70, 79.31, 81.23, 77.49, 78.65, 76.64, 78.82]
```

같은 팀의 정규화 HD (낮을수록 좋음). T6·T10만 0.2를 넘는다:

```mermaid
xychart-beta
    title "Table 3 CBCT 트랙 정규화 HD"
    x-axis ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10"]
    y-axis "normalized HD" 0 --> 0.3
    bar [0.1595, 0.1615, 0.1599, 0.1689, 0.1708, 0.2344, 0.1580, 0.1844, 0.1870, 0.2413]
```

### 3.2 핵심 수치 표

Table 3 — CBCT 트랙 상위 10팀 (mean ± SD). HD는 대회용으로 정규화된 값이라 mm 단위가 아니다.

| 팀(순위) | Dice ↑ | mIoU ↑ | 정규화 HD ↓ | 비고 |
| --- | --- | --- | --- | --- |
| **T1** | **84.42±5.41** | **86.61±3.84** | 0.1595±0.1104 | Li et al., nnU-Net 3단계(치아 → 악골 → 악골 결합 치아) |
| T2 | 83.43±4.93 | 85.83±3.49 | 0.1615±0.1121 | Wang et al., nnU-Net + 반복 pseudo-label 확장 |
| T3 | 80.58±5.02 | 83.76±3.36 | 0.1599±0.1115 | Wang et al., 2D nnU-Net + FTA 증강 + 개선 UniMatch |
| T4 | 80.70±4.95 | 83.85±3.37 | 0.1689±0.1052 | Liu et al., 3단계 Mean-Teacher + noise-resistant |
| T5 | 79.31±5.67 | 82.90±3.75 | 0.1708±0.0959 | Chen et al., nnU-Net + axial attention + 위치 보정 |
| T6 | 81.23±6.49 | 84.31±4.17 | 0.2344±0.0456 | U-Net, semi-supervised 전략 없음(Table 5) |
| T7 | 77.49±4.82 | 81.61±3.09 | **0.1580±0.1080** | V-Net 기반 Weak MC-Net, 연결요소 후처리 |
| T8 | 78.65±5.59 | 82.43±3.62 | 0.1844±0.0917 | 방법 설명 없음 |
| T9 | 76.64±6.47 | 81.11±3.96 | 0.1870±0.0933 | 방법 설명 없음 |
| T10 | 78.82±6.36 | 82.60±4.05 | 0.2413±0.0477 | 방법 설명 없음 |

비교용: PXI(2D) 트랙 1위는 Dice 93.92±4.99, 상위 10팀 모두 92% 이상. 같은 semi-supervised 조건에서 **CBCT가 약 10%p 낮다**. PXI는 라벨 약 900장(PXI 1위 팀 서술 기준), CBCT는 라벨 12볼륨이라 라벨 규모 차이가 크다. 단 2D와 3D는 과제 난이도 자체도 달라 라벨 수만의 효과로 단정할 수는 없다.

Table 2 — CBCT 데이터 구성:

| 단계 | 학습 라벨 | 학습 비라벨 | 테스트 | 합계 |
| --- | --- | --- | --- | --- |
| 예선 | 12 | 200 | 10 | 222 |
| 본선 | 12 | 300 | 50 | 362 |

참가 규모: 예선 Task 1 373팀, Task 2 61팀(합계 434). 본선 진출 44팀 + 20팀(합계 64). 본문 다른 곳에는 "상위 100팀을 본선에 선발"이라는 서술도 있어 수치가 일관되지 않는다.

### 3.3 Ablation — 무엇이 효과가 있었나

챌린지 보고서라 통제된 ablation은 없다. 대신 상위 7팀 방법 요약(Table 5)에서 공통 패턴을 읽는다.

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| 백본: nnU-Net (1, 2, 5위) vs U-Net / V-Net | 상위 3팀 중 2팀이 3D nnU-Net, 3위는 2D nnU-Net으로 pseudo-label 생성. 상위 7팀 중 4팀이 nnU-Net | 라벨이 적어도 nnU-Net의 자동 설정·증강이 강한 기준선이다 |
| 다단계 학습 (1, 3, 4위가 Two-stage) | 상위 4팀 중 3팀이 다단계 | 3D에서는 "거친 분할 → pseudo-label → 정밀 분할"류 다단계가 유리. 2D 트랙에서는 다단계 팀(7위)이 두드러지지 않았다 |
| 1위의 악골 우선 분할 | 1위 | 상·하악을 먼저 잡고 치아를 분할하면 문맥이 생긴다. 단 악골 추정이 틀리면 치아도 틀린다고 저자가 지적 |
| semi-supervised 미사용 (6위) | Dice 3위지만 HD 때문에 종합 6위 | semi-supervised 없이도 Dice는 높을 수 있다. 그러나 **fully supervised 기준선과의 직접 비교가 없어** semi-supervised의 순수 이득은 이 논문으로 정량화할 수 없다 |
| 손실 | 상위 5팀 모두 Dice + CE 가중합 | 표준 조합이 그대로 유효 |
| 후처리: 연결요소·형태학 연산 (7위) | HD 1위 | 떨어진 조각 제거만으로 경계 지표가 크게 좋아진다 |

## 4. 방법 핵심

- **입력/출력**: CBCT 볼륨(.nii.gz) → 치아 영역 3D 마스크(.nii.gz). 입력 크기는 axial 640×640, slice 0.25 mm.
- **백본**: 챌린지 보고서라 단일 모델 없음. 상위권은 nnU-Net(1, 2, 3(2D), 5위), U-Net 3D(4위), U-Net(6위), V-Net(7위).
- **핵심 아이디어(상위 해법 공통점)**:
  1. Pseudo-label 생성 + 품질 선별(불확실성, 자동·수동 필터링, 여러 체크포인트 앙상블).
  2. 다단계 학습: 라벨로 기본 모델 → 비라벨에 pseudo-label → 확장 데이터로 재학습, 필요하면 ROI crop 후 정밀 분할.
  3. 일부 팀은 consistency learning(Mean-Teacher, UniMatch, MC-Net+ 변형)과 결합.
- **평가 지표**: Dice, mIoU(배경 포함), 정규화 HD. 원문 HD 식은 좌표 차이 절댓값의 합(맨해튼 거리 형태)의 min으로 적혀 있어 일반적인 Hausdorff 정의(최댓값-최솟값)와 다르고, 정규화 방법은 원문에 구체적으로 나오지 않는다(**원문 미확인**). 순위 변동성은 bootstrap으로 평가했다고 서술.
- **학습 설정**: 팀마다 다름. 2위 팀 예: Dice + CE, 초기 학습률 0.01, 1000 epoch. GPU·추론 시간은 대부분 **원문 미확인**.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| "라벨 12 + 비라벨 300"이라는 현실적인 저라벨 조건에서 수십 팀의 해법을 한 테스트셋(50건)으로 비교 | **fully supervised 기준선이 없어** semi-supervised의 실제 이득을 알 수 없다 |
| 팀 간 Wilcoxon 검정과 순위 안정성 분석으로 "1·2위 차이는 유의하지 않음"까지 보여준다 | 치아 전체 영역 분할만. instance·번호·악골·IAN 없음 |
| Docker 제출 + 코드 검토로 결과 신뢰도를 높였다 | HD가 정규화 값이고 정의가 모호해 mm 단위 오차를 알 수 없다 |
| 데이터(STS-Tooth)가 Zenodo와 Sci Data 논문으로 공개 | 단일 장비(OP300), 중국 항저우 병원 위주 + CTooth. 테스트 50건 |
|  | 참가팀 코드 링크가 원문에 없고, 8–10위 방법 설명이 없다. 7위 팀 저자명이 4.2절 "Li", 6.4절 "Lin"으로 다르게 적혀 있고, 본선 진출 팀 수(100 vs 64)도 서술이 엇갈린다 |

**재현성**: 코드 ◐ (평가 노트북만 공개, 참가팀 코드는 원문 링크 없음) · 가중치 ☐ · 데이터 ☑ (Zenodo STS-Tooth). 라이선스 주의: 챌린지 논문은 데이터 이용 조건을 **CC BY-NC-ND**로, Zenodo 레코드는 **CC BY 4.0**으로 표기해 서로 다르다. 상업 목적(로봇 제품) 사용 전에 반드시 확인해야 한다.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **라벨 예산 현실 점검 자료**: 라벨 12개 + 비라벨 300개로 최고 Dice 84.42%다. 안전 마진에 쓰려면 이 수준으로는 부족하다. "라벨을 아주 조금만 하고 semi-supervised로 메운다"는 전략에 기대치를 낮추는 근거로 쓴다.
  - **검증된 레시피**: nnU-Net 기준선 → pseudo-label 생성 → 불확실성·앙상블로 선별 → 재학습(다단계). 이 순서를 우리 저라벨 실험의 기본 틀로 쓴다.
  - **악골 우선 분할(1위 해법)** 은 우리 목표(치아·악골·IAN)와 잘 맞는다. 악골을 먼저 잡고 그 안에서 치아·하악관을 찾으면 탐색 범위가 줄고 위양성이 준다.
  - **후처리**: 연결요소 분석으로 떨어진 조각을 지우는 것만으로 경계 지표가 크게 좋아진다. 로봇 경로 계획에서 떨어진 위양성 조각은 가짜 장애물이 되므로 반드시 넣는다.
  - STS-3D-Tooth 비라벨 데이터는 자기지도 사전학습이나 pseudo-label 풀로 쓸 수 있다(라이선스 확인 후).
- **주의할 점**:
  - 라벨이 치아 전체 영역(binary)이라 우리에게 필요한 개별 치아·IAN 라벨로는 쓸 수 없다.
  - 장비가 OP300 하나, slice 0.25 mm다. 우리 장비·FOV와 다르면 성능이 더 떨어질 수 있다.
  - 대회 지표(정규화 HD, 배경 포함 mIoU)는 임상·로봇 안전 판단에 맞지 않는다. 우리는 HD95(mm), 구조물 간 최소 거리 오차(예: 치근단–IAN 거리)를 직접 정의해야 한다.
  - 금속 아티팩트가 주요 실패 요인으로 꼽혔지만 정량 분석이 없다. 우리 데이터에서 아티팩트 사례를 따로 모아 평가해야 한다.
  - 데이터 라이선스 표기가 엇갈린다(CC BY-NC-ND vs CC BY 4.0). 제품 학습에 쓰기 전에 법무 확인.
- **다음 액션**:
  - [ ] 우리 CBCT로 "라벨 N개 fully supervised nnU-Net" vs "라벨 N개 + 비라벨 M개 pseudo-label 2단계" 비교 실험 설계(N = 10, 20, 40). 이 논문에 없는 fully supervised 기준선을 우리가 직접 만든다 — 담당자 미정 — 기한 미정
  - [ ] 평가 지표 정의서 작성: Dice + HD95(mm) + 치근단–IAN 최소 거리 오차 + 연결요소 후처리 전후 비교 — 담당자 미정 — 기한 미정
  - [ ] STS-Tooth 라이선스(Sci Data 논문·Zenodo·챌린지 논문 표기 차이) 확인 후 비라벨 풀로 쓸지 결정 — 담당자 미정 — 기한 미정
  - [ ] 후속 챌린지 STS 2024(instance 수준), STSR 2025(치아·치수 + CBCT-IOS 정합) 결과에서 라벨 효율 수치 추가 확인 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [STSR 2025 Challenge](../2025/2025_STSRChallenge.md) | 후속 챌린지: semi-supervised 치아·치수 분할 + CBCT–구강스캔 정합 |
| MICCAI STS 2024 Challenge ([arXiv 2511.22911](https://arxiv.org/abs/2511.22911)) | 후속 챌린지: instance 수준 치아 분할(PXI + CBCT). 별도 리뷰 없음 |
| [ToothNet (Cui et al., CVPR 2019)](../2019/2019_Cui_ToothNet.md) | 선행 연구: 본문 관련연구에서 CBCT 딥러닝 치아 분할의 시작으로 언급 |
| [3D-U-SAM (Zhang et al., 2023)](../2023/2023_Zhang_3D-U-SAM.md) | 같은 저라벨 문제의 다른 접근(SAM 사전학습 + few-shot), CTooth+ 사용 |
| [ToothFairy (Bolelli et al., 2024)](../2024/2024_Bolelli_ToothFairy.md) | 같은 MICCAI 2023 ToothFairy Workshop의 IAN 분할 챌린지. 우리 안전 마진 구조와 직접 관련 |
| [ToothFairy2 (Bolelli et al., 2025)](../2025/2025_Bolelli_ToothFairy2.md) | 대조: 다구조(치아·악골·IAN 등) 완전 라벨 데이터셋 |
| [Cipriano et al. 2022 — IAN Label Propagation](../2022/2022_Cipriano_IANLabelPropagation.md) | 라벨 비용 절감의 다른 접근: 희소(2D) 라벨을 조밀 라벨로 확장해 학습 데이터 증강 |
| [ToothSeg (JBHI 2025)](../2025/2025_ToothSeg.md) | 대조: 대규모 완전 라벨 + nnU-Net 2-branch로 instance + FDI 번호. 상위권이 nnU-Net이라는 공통점 |
| [DentalSegmentator (Dot et al., 2024)](../2024/2024_Dot_DentalSegmentator.md) | 실무 대안: 공개 nnU-Net 모델. pseudo-label 생성기로 쓸 수 있는 후보 |
