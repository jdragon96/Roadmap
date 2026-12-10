# 11장. 라벨이 적을 때

> **이 장의 목표**: 이 장을 다 읽으면 3D 라벨이 왜 비싼지 숫자로 설명하고, pseudo-label·mean teacher·consistency 정규화가 라벨 없는 스캔을 어떻게 쓰는지, 엔트로피로 다음에 라벨링할 스캔을 고르는 능동 학습, sparse·partial 라벨, 사전 라벨을 고치는 human-in-the-loop 루프를 설계하고 계산할 수 있습니다.
>
> **선수 장**: [5장 손실 함수와 평가 지표](05_LossAndMetrics.md), [6장 nnU-Net](06_nnUNet.md), [9장 하치조관과 가는 구조](09_IACThinStructures.md), [10장 Transformer와 foundation model](10_TransformersFoundation.md) · **소요 시간**: 약 50분 · **난이도**: ★★☆

## 0. 먼저 풀어 보기

**문제 0-1.** 전문가가 CBCT 한 건의 치아와 치조골을 처음부터 그리는 데 약 2시간 30분이 걸린다고 합시다. 100건을 라벨링하려면 하루 8시간씩 며칠이 걸릴까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

150분 × 100 = 15,000분 = 250시간 → 하루 8시간이면 **약 31일**입니다. Cui 2022에서 전문가 수작업은 스캔당 147~160분이었고, AI 초안을 고치는 방식은 4.3~4.9분이었습니다. 라벨을 "그리는" 대신 "고치는" 것이 이 장의 핵심 방향 중 하나입니다(3.1절, 연습문제 8-5).

</details>

**문제 0-2.** 정답지가 있는 문제 10개와 정답지 없는 문제 300개로 공부합니다. 정답 없는 문제를 스스로 풀어 그 답을 정답처럼 외우면 실력이 늘까요?

<details><summary>정답</summary>

**확실한 답만 골라 외우면** 대체로 늘지만, 틀린 답을 확신하며 외우면 오히려 틀린 습관이 굳습니다. 이것이 pseudo-label의 장점과 위험(confirmation bias)입니다. 그래서 확신도 기준(threshold)을 두고, 천천히 변하는 "선생님 모델"(mean teacher)의 답을 씁니다(3.2절).

</details>

## 1. 한 장으로 보기

```mermaid
flowchart TD
    L["라벨 있는 스캔 소수"] --> M0["기준 모델 학습<br/>nnU-Net"]
    U["라벨 없는 스캔 다수"] --> M0
    M0 --> SS["semi-supervised<br/>pseudo-label, mean teacher, consistency"]
    M0 --> AL["능동 학습<br/>엔트로피 높은 스캔 고르기"]
    M0 --> PL["사전 라벨<br/>DentalSegmentator 초안"]
    SP["sparse, partial 라벨<br/>panoramic 선, 일부 치아만"] --> SS
    FS["foundation prompt<br/>점, 박스, scribble"] --> PL
    AL --> H["사람이 고치기<br/>human-in-the-loop"]
    PL --> H
    H --> L
    SS --> E["같은 테스트셋에서<br/>완전 지도 기준선과 비교"]
```

라벨을 아끼는 방법은 크게 **라벨 없는 데이터 쓰기**(semi-supervised), **라벨할 데이터 잘 고르기**(능동 학습), **라벨 싸게 만들기**(sparse 라벨, 사전 라벨, prompt) 세 갈래입니다. 실제로는 셋을 한 루프로 엮습니다.

## 2. 직관

**비유: 문제집과 선배 노트.** 해설이 있는 문제 12개와 해설 없는 문제 300개가 있습니다. 혼자 공부하는 학생(student)은 매일 실력이 들쭉날쭉합니다. 그래서 지난 며칠간의 내 실력을 평균 낸 "차분한 선배"(teacher)를 따로 두고, 해설 없는 문제는 선배가 **확실하다고 한 답**만 정답처럼 씁니다. 같은 문제를 조금 바꿔 풀어도(글씨체를 바꾸거나 잡음을 넣어도) 답이 같아야 한다는 규칙도 둡니다. 그리고 선생님께 질문할 기회가 몇 번밖에 없다면, **가장 헷갈리는 문제**를 골라 묻습니다.

- **맞는 부분**: teacher가 student의 시간 평균이라는 점(EMA), 확신도로 pseudo-label을 거르는 점, 변형에 대한 일관성(consistency), 헷갈리는 것부터 묻는 능동 학습이 실제 방법과 같습니다.
- **틀리는 부분**: 선배도 결국 나 자신의 평균이라, 내가 계속 같은 방향으로 틀리면 선배도 같이 틀립니다. 또 "가장 헷갈리는 문제"가 사실은 인쇄가 번진 문제(금속 아티팩트 스캔)일 수 있어, 물어봐도 배울 것이 적을 수 있습니다.

**정확한 정의로 돌아오면**: semi-supervised 학습은 라벨 있는 데이터의 지도 손실과 라벨 없는 데이터에 대한 비지도 손실(pseudo-label 손실이나 consistency 손실)을 함께 최소화하는 학습입니다. 능동 학습(active learning)은 모델의 불확실도 같은 기준으로 다음에 사람이 라벨링할 데이터를 고르는 절차입니다.

## 3. 개념 설명

### 3.1 3D 라벨은 왜 비싼가

- **왜 필요한가**: 라벨 비용을 숫자로 알아야 어떤 방법에 투자할지 정할 수 있습니다.
- **무엇인가**: 리뷰에 나온 실제 숫자는 다음과 같습니다.

| 작업 | 시간 | 출처 |
| --- | --- | --- |
| 치아 + 치조골 수작업 분할 | 전문가 2명이 스캔당 147분, 160분 | [Cui 2022](../2022/2022_Cui_ToothAlveolarBone.md) Table 3 |
| 같은 작업을 AI 초안 수정으로 | 스캔당 4.3분, 4.9분, 100건 중 12건만 수정 필요 | 같은 표 |
| 전체 치아 수작업 (DICOM 열기부터 STL까지) | 25,353.6 ± 4,284초 (약 7시간) | [Shaheen 2021](../2021/2021_Shaheen_MultiClassTooth.md) |
| 반악 치아 수동 라벨 | 15~30분 (원 논문이 인용한 값) | [3D-U-SAM](../2023/2023_Zhang_3D-U-SAM.md) |

- **어떻게 하나**: 3D 라벨이 비싼 이유는 (1) 스캔 하나가 수백 slice이고, (2) 경계가 흐린 곳(치근, 하치조관)에서 slice마다 판단해야 하며, (3) 하치조관 dense 라벨은 관에 직교하는 단면마다 닫힌 곡선을 그려야 하기 때문입니다([9장](09_IACThinStructures.md)). 그래서 "적게 그리고 많이 쓰는" 방법이 필요합니다.

### 3.2 semi-supervised: pseudo-label, mean teacher, consistency

- **왜 필요한가**: 라벨 없는 CBCT는 병원에 많습니다. 이 데이터의 영상 분포(장비, 해부 변이)를 학습에 쓰면 적은 라벨의 한계를 줄일 수 있습니다.
- **무엇인가**:
  1. **pseudo-label**: 라벨로 학습한 모델이 라벨 없는 스캔을 예측하고, **확신도가 기준값 이상인 voxel만** 정답처럼 써서 다시 학습합니다. 확신도는 보통 `max_c p_ic`입니다. STSR 2025 1위 해법은 기준값 0.75를 썼습니다([STSR 2025 리뷰](../2025/2025_STSRChallenge.md)). ToothFairy 1위는 voxel 대신 **스캔 단위**로 걸렀습니다. 여러 체크포인트의 예측이 안정적이고 연결 성분이 2개(좌우 관)인 pseudo-label만 골랐습니다([ToothFairy 리뷰](../2024/2024_Bolelli_ToothFairy.md)).
  2. **mean teacher**([Tarvainen & Valpola, NeurIPS 2017](https://arxiv.org/abs/1703.01780)): student는 경사 하강법으로 학습하고, teacher의 가중치는 student 가중치의 **지수이동평균(EMA)** 으로만 바뀝니다. teacher는 여러 step의 student를 평균한 것이라 예측이 더 안정적이고, 이 예측을 라벨 없는 데이터의 목표로 씁니다.
  3. **consistency 정규화**: 같은 스캔에 서로 다른 변형(잡음, 밝기, 작은 회전)을 주었을 때 student와 teacher의 예측이 같도록 손실을 줍니다. 라벨이 필요 없습니다.
- **어떻게 하나**: 아래 그림처럼 한 step마다 (1) 라벨 데이터로 지도 손실, (2) 라벨 없는 데이터로 consistency 또는 pseudo-label 손실을 구해 student를 업데이트하고, (3) teacher를 EMA로 업데이트합니다. 위험은 **confirmation bias**입니다. 모델이 체계적으로 틀리는 곳(예: 하치조관의 대비 낮은 구간, 금속 아티팩트 주변)은 pseudo-label도 똑같이 틀려 오류가 굳습니다. 가는 구조는 확신도 높은 voxel이 관 중심에만 몰리고 경계가 빠지기 쉬워, 관이 점점 가늘어지는 방향으로 편향될 수 있습니다.

```mermaid
flowchart LR
    XL["라벨 있는 스캔 + 정답"] --> ST["student 모델"]
    XU["라벨 없는 스캔"] --> A1["변형 1: 약한 augmentation"]
    XU --> A2["변형 2: 강한 augmentation"]
    A1 --> TE["teacher 모델<br/>gradient 없음"]
    A2 --> ST
    ST --> LS["지도 손실<br/>Dice + CE"]
    TE --> PS["teacher 예측<br/>확신도 tau 이상만 사용"]
    PS --> LU["consistency 또는<br/>pseudo-label 손실"]
    ST --> LU
    LS --> UP["student 업데이트<br/>경사 하강법"]
    LU --> UP
    UP --> EMA["teacher 업데이트<br/>EMA, alpha 0.99 근처"]
    EMA --> TE
```

### 3.3 few-shot과 foundation prompt

- **왜 필요한가**: 라벨을 5~20개만 만들 수 있을 때, 미리 학습된 모델의 지식을 빌릴 수 있는지 확인합니다.
- **무엇인가**: 두 방향이 있습니다. (1) **사전학습 가중치 fine-tune**: DentalSegmentator처럼 치과 CBCT로 미리 학습된 nnU-Net에서 출발해 새 데이터로 조금만 더 학습합니다. (2) **foundation model 활용**: SAM 계열을 3D로 바꾸거나(3D-U-SAM), 점·박스 prompt로 마스크를 받습니다([10장](10_TransformersFoundation.md)).
- **어떻게 하나 (근거 수준 확인)**: 3D-U-SAM은 라벨 5, 10, 20개에서 치아 binary Dice 79.99, 91.04, 92.00%를 보고했습니다. 하지만 v2·v3가 철회된 프리프린트이고, nnU-Net 기준선이 없으며 테스트가 10개뿐이라 **가설로만** 씁니다. 실무에서는 같은 라벨 수로 nnU-Net을 먼저 학습해 비교 곡선을 만듭니다.

```mermaid
xychart-beta
    title "3D-U-SAM 라벨 수별 치아 Dice (Table 3, 철회된 프리프린트, 참고용)"
    x-axis ["라벨 5개", "라벨 10개", "라벨 20개"]
    y-axis "Dice (%)" 70 --> 100
    bar [79.99, 91.04, 92.00]
```

### 3.4 능동 학습: 무엇을 먼저 라벨할까

- **왜 필요한가**: 라벨 예산이 정해져 있으면 **어떤 스캔을** 라벨링하느냐가 결과를 바꿉니다. 모델이 이미 잘 맞히는 쉬운 스캔을 또 라벨링하면 얻는 것이 적습니다.
- **무엇인가**: 가장 단순한 방법은 **불확실도 샘플링(uncertainty sampling)** 입니다. voxel마다 softmax 출력의 엔트로피 `H = −Σ p log p`를 구하고, 스캔 안에서 평균(또는 상위 몇 %의 평균)을 내 점수로 씁니다. 점수가 높은 스캔부터 라벨링합니다. 확률이 0.5 근처(이진)이면 엔트로피가 최대 1 bit이고, 0이나 1에 가까우면 0에 가깝습니다.
- **어떻게 하나 (주의점)**: (1) 배경 voxel이 압도적으로 많아 평균 엔트로피가 작게 나오므로, 관심 구조 주변(예: 치아 마스크를 키운 영역)에서만 평균을 냅니다. (2) 금속 아티팩트가 심한 스캔은 항상 엔트로피가 높아 목록 위쪽을 차지합니다. 라벨러가 고치기도 어렵고 학습 효과도 작을 수 있으니, 장비·아티팩트 유형별로 고르게 뽑는 **다양성** 기준을 함께 씁니다. (3) 한 번에 한 건씩이 아니라 묶음(batch)으로 고르고, 고를 때마다 모델을 다시 학습합니다.

### 3.5 sparse 라벨과 partial 라벨

- **왜 필요한가**: 완전한 3D 라벨 대신, 이미 있거나 싸게 만들 수 있는 **불완전한 라벨**을 쓰면 비용이 크게 줍니다.
- **무엇인가**:
  - **sparse 라벨**: 일부 slice나 선만 라벨된 것. 하치조관 panoramic 선 라벨이 대표적입니다. Cipriano 2022는 sparse 347개를 Deep Expansion으로 dense 라벨처럼 확장해 사전학습했고(Dice 0.75 → 0.79), ToothFairy 1위는 sparse 전용 290개를 self-training에 썼습니다([9장](09_IACThinStructures.md)).
  - **partial 라벨**: 일부 구조만 라벨된 것. Shaheen 2021은 학습 140 스캔에서 스캔마다 무작위로 고른 일부 치아만 개별 분할해(총 400개 치아) 학습했습니다.
- **어떻게 하나**: partial 라벨에서 라벨되지 않은 voxel을 "배경"으로 두면 모델에게 "여기는 치아가 아니다"라고 잘못 가르칩니다. 라벨되지 않은 영역은 **손실 계산에서 빼는(ignore) 마스크**를 둡니다. nnU-Net은 라벨 파일에 ignore 라벨을 두는 방식을 지원합니다(확인 필요: 사용하는 nnU-Net 버전 문서에서 `ignore` 라벨 설정을 확인).

### 3.6 STS 2023 챌린지에서 배울 것

- **왜 필요한가**: "라벨 12개 + 라벨 없는 300개"라는 현실적인 조건에서 수십 팀이 같은 테스트셋으로 겨룬 결과는, semi-supervised에 대한 기대치를 정하는 좋은 기준입니다([STS 2023 리뷰](../2024/2024_Wang_STSChallenge.md)).
- **무엇인가**: CBCT 트랙 1위 Dice는 **84.42%** 였습니다. 같은 semi-supervised 조건의 파노라마(2D) 트랙 1위 93.92%보다 약 10%p 낮았습니다. 상위 3팀이 모두 nnU-Net 기반이었고, 상위 7팀 중 6팀이 semi-supervised를, 상위 4팀 중 3팀이 다단계 학습(기본 모델 → pseudo-label → 재학습)을 썼습니다. 1위는 악골을 먼저 분할하고 그 정보를 치아 분할에 썼습니다.
- **어떻게 하나 (교훈)**: (1) **라벨 12개로는 임상·로봇 수준에 못 미칩니다.** semi-supervised는 보조 수단입니다. (2) 이 챌린지에는 **완전 지도 기준선이 없어** semi-supervised의 순수 이득을 알 수 없습니다. 우리 실험에는 같은 라벨 수의 완전 지도 nnU-Net을 꼭 넣습니다. (3) 연결 성분 후처리만으로 경계 지표 순위가 크게 바뀌었습니다(7위 팀이 HD 1위). (4) 데이터 라이선스 표기가 문서마다 달라(CC BY-NC-ND vs CC BY 4.0) 제품용으로 쓰기 전에 확인이 필요합니다.

### 3.7 human-in-the-loop: DentalSegmentator 사전 라벨로 시작하기

- **왜 필요한가**: 가장 확실하게 라벨 시간을 줄이는 방법은 "모델이 그리고 사람이 고치는" 것입니다(Cui 2022: 147분 → 4.3분).
- **무엇인가**: [DentalSegmentator](../2024/2024_Dot_DentalSegmentator.md)는 상악, 하악, 상악 치아, 하악 치아, 하악관 5구조를 분할하는 공개 nnU-Net 모델(가중치 CC BY 4.0)이고 3D Slicer 확장으로 클릭 한 번에 돌아갑니다. 외부 데이터 DSC 94.2%였지만 하악관 DSC는 81.4~87.0%로 낮고, 관이 끊기는 실패가 보고되었습니다. 개별 치아 번호는 없습니다.
- **어떻게 하나**: (1) 우리 CBCT에 DentalSegmentator를 돌려 초안을 만듭니다. (2) 라벨러가 Slicer에서 틀린 곳을 고칩니다. 개별 치아와 번호는 ToothSeg 같은 모델 초안([8장](08_ToothInstanceFDI.md)), 하치조관은 끊긴 곳을 nnInteractive 같은 상호작용 도구로 잇습니다([10장](10_TransformersFoundation.md)). (3) 고친 라벨이 일정 수 쌓이면 우리 데이터로 재학습해 초안 품질을 올립니다. ToothFairy2 데이터도 nnU-Net 초안을 전문의가 고치고 20개마다 재학습하는 방식으로 만들었습니다. (4) **수정 시간**을 건마다 기록해 루프가 실제로 시간을 줄이는지 확인합니다. 주의할 점은 초안이 라벨러의 판단을 끌어당기는 **편향**입니다. 평가용 테스트셋은 초안 없이 처음부터 그리거나, 두 사람이 독립적으로 검수합니다.

## 4. 수식

**식 1. mean teacher 업데이트와 학습 손실**

$$
\theta_t \leftarrow \alpha\, \theta_t + (1 - \alpha)\, \theta_s, \qquad
\mathcal{L} = \mathcal{L}_{sup}(X_L, Y_L) + \lambda\, \mathcal{L}_{cons}\big(f_{\theta_s}(X_U'),\ f_{\theta_t}(X_U'')\big)
$$

**식 2. 확신도 기준 pseudo-label**

$$
\hat{y}_i = \arg\max_c p_{ic}, \qquad w_i = \mathbb{1}\!\left[\max_c p_{ic} \ge \tau\right]
$$

**식 3. 엔트로피와 스캔 점수**

$$
H_i = -\sum_{c=1}^{C} p_{ic} \log_2 p_{ic}, \qquad \mathrm{score}(\text{scan}) = \frac{1}{|\Omega|}\sum_{i \in \Omega} H_i
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `theta_t, theta_s` | teacher, student 모델 가중치 | 실수 |
| `alpha` | EMA 감쇠율 (클수록 teacher가 천천히 변함, 보통 0.99~0.999) | 0~1 |
| `X_L, Y_L` | 라벨 있는 입력과 정답 | - |
| `X_U', X_U''` | 같은 라벨 없는 입력에 서로 다른 변형을 준 것 | - |
| `lambda` | 비지도 손실 가중치 (학습 초반에 작게 시작하는 경우가 많음) | 0 이상 |
| `p_ic` | i번째 voxel이 클래스 c일 확률 (softmax 출력) | 0~1 |
| `C` | 클래스 수 (이진 치아 분할이면 배경 포함 2) | 개수 |
| `y_hat_i` | i번째 voxel의 pseudo-label | 클래스 번호 |
| `w_i` | pseudo-label 사용 여부 (확신도가 `tau` 이상이면 1) | 0 또는 1 |
| `tau` | 확신도 기준값 (예: 0.9, STSR 2025 1위는 0.75) | 0~1 |
| `H_i` | i번째 voxel의 엔트로피 (이진이면 최대 1 bit) | bit |
| `Omega` | 점수를 낼 voxel 집합 (스캔 전체 또는 관심 영역) | voxel 집합 |

**말로 풀면**:

- 식 1: teacher는 학습하지 않고 student 가중치를 조금씩(`1 − alpha`만큼) 따라갑니다. `alpha = 0.99`면 대략 최근 1/(1 − 0.99) = 100 step의 student를 평균한 것과 비슷합니다. 손실은 라벨 데이터의 정답 맞히기와 라벨 없는 데이터에서 teacher와 의견 맞추기의 합입니다.
- 식 2: 가장 확률이 높은 클래스를 pseudo-label로 쓰되, 그 확률이 `tau` 미만인 voxel은 손실에서 뺍니다.
- 식 3: 확률이 고르게 퍼질수록 엔트로피가 큽니다. 스캔 안 voxel들의 평균 엔트로피가 큰 스캔이 "모델이 가장 헷갈리는 스캔"입니다.

## 5. 손으로 풀어 보는 예제

**예제 5-1. EMA teacher를 세 step 업데이트하기**

가중치 하나만 있다고 단순화합니다. teacher 시작값 1.0, `alpha = 0.9`(손계산용으로 작게 잡음), student 가중치는 step 1, 2, 3에서 2.0, 2.0, 3.0입니다.

1. step 1: `0.9 × 1.0 + 0.1 × 2.0 = 0.9 + 0.2 =` **1.1**
2. step 2: `0.9 × 1.1 + 0.1 × 2.0 = 0.99 + 0.2 =` **1.19**
3. step 3: `0.9 × 1.19 + 0.1 × 3.0 = 1.071 + 0.3 =` **1.371**

student는 1.0 → 3.0으로 크게 움직였지만 teacher는 1.371까지만 따라갔습니다. student가 한 step 튀어도 teacher는 크게 흔들리지 않습니다.

**예제 5-2. 엔트로피로 다음에 라벨할 스캔 고르기, 그리고 pseudo-label 거르기**

라벨 없는 스캔 세 개에서 관심 영역 voxel 4개씩의 "치아일 확률" `p`를 얻었습니다. 이진 엔트로피는 `H(p) = −p log₂ p − (1 − p) log₂(1 − p)`이고, `H(p) = H(1 − p)`입니다.

| 스캔 | p | voxel별 H (bit) | 평균 H |
| --- | --- | --- | --- |
| A | 0.99, 0.01, 0.98, 0.02 | 0.081, 0.081, 0.141, 0.141 | **0.111** |
| B | 0.60, 0.40, 0.90, 0.10 | 0.971, 0.971, 0.469, 0.469 | **0.720** |
| C | 0.50, 0.70, 0.95, 0.05 | 1.000, 0.881, 0.286, 0.286 | **0.614** |

1. 예: `H(0.9) = −0.9 × log₂0.9 − 0.1 × log₂0.1 = 0.9 × 0.152 + 0.1 × 3.322 = 0.137 + 0.332 = 0.469`
2. 평균 엔트로피 순서: B(0.720) > C(0.614) > A(0.111) → **B를 먼저 라벨링**합니다.
3. pseudo-label (`tau = 0.9`, 확신도 = max(p, 1 − p)): A는 4개 모두 통과(라벨 1, 0, 1, 0). B와 C는 0.9/0.1, 0.95/0.05인 voxel 2개만 통과(라벨 1, 0)하고 나머지 2개는 손실에서 뺍니다.

능동 학습은 "헷갈리는 스캔은 사람에게", pseudo-label은 "확실한 voxel은 모델 스스로"로 역할을 나눕니다.

## 6. 코드로 확인

```python
import numpy as np

# (1) Mean teacher: teacher = alpha * teacher + (1 - alpha) * student
alpha, teacher = 0.9, 1.0
for step, student in enumerate([2.0, 2.0, 3.0], start=1):
    teacher = alpha * teacher + (1 - alpha) * student
    print(step, student, round(teacher, 4))
# 1 2.0 1.1
# 2 2.0 1.19
# 3 3.0 1.371

# (2) 스캔마다 voxel 4개의 "치아일 확률" p
scans = {"A": [0.99, 0.01, 0.98, 0.02],
         "B": [0.60, 0.40, 0.90, 0.10],
         "C": [0.50, 0.70, 0.95, 0.05]}
def H(p):                                   # 이진 엔트로피 (bit)
    p = np.clip(np.asarray(p), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
score = {k: H(v).mean() for k, v in scans.items()}
for k, v in scans.items():
    print(k, np.round(H(v), 3), round(score[k], 3))
# A [0.081 0.081 0.141 0.141] 0.111
# B [0.971 0.971 0.469 0.469] 0.72
# C [1.    0.881 0.286 0.286] 0.614
print("라벨 우선순위:", sorted(score, key=score.get, reverse=True))  # ['B', 'C', 'A']

# (3) pseudo-label: 확신도 max(p, 1-p) >= 0.9 인 voxel만 사용
for k, v in scans.items():
    p = np.array(v)
    keep = np.maximum(p, 1 - p) >= 0.9
    print(k, keep.astype(int), (p >= 0.5).astype(int)[keep])
# A [1 1 1 1] [1 0 1 0]
# B [0 0 1 1] [1 0]
# C [0 0 1 1] [1 0]
```

예제 5-1의 1.1 → 1.19 → 1.371, 예제 5-2의 평균 엔트로피와 순서 B > C > A, pseudo-label 선택 결과가 그대로 나옵니다.

**실제로는 이렇게**: PyTorch에서 EMA는 `for pt, ps in zip(teacher.parameters(), student.parameters()): pt.data.mul_(alpha).add_(ps.data, alpha=1 - alpha)`처럼 매 step 한 줄로 씁니다. 3D 볼륨에서는 엔트로피를 voxel마다 계산한 뒤 치아·관 주변 영역에서만 평균하고, nnU-Net의 확률 출력(`--save_probabilities`)을 그대로 씁니다.

## 7. 자주 하는 오해

- ❌ **오해**: 라벨 없는 데이터를 많이 넣으면 라벨 몇 개로도 완전 지도 수준이 된다.
  ✅ **실제**: STS 2023에서 라벨 12개 + 라벨 없는 300개의 1위 Dice는 84.42%였습니다. semi-supervised는 도움이 되지만 정밀 라벨을 대신하지 못합니다. 이득의 크기는 같은 라벨 수의 완전 지도 기준선과 비교해야 알 수 있습니다.
- ❌ **오해**: teacher는 student를 그대로 복사한 것이다.
  ✅ **실제**: teacher는 student 가중치의 지수이동평균이라 여러 step의 student를 부드럽게 섞은 것입니다. 그래서 예측이 더 안정적이고, 한 step의 잘못된 업데이트에 덜 흔들립니다.
- ❌ **오해**: 확신도 높은 pseudo-label은 맞는 라벨이다.
  ✅ **실제**: 모델이 체계적으로 틀리는 곳(금속 주변, 대비 낮은 관 구간)에서는 틀린 답에도 확신합니다. 이 오류가 다시 학습되어 굳는 것이 confirmation bias입니다. 스캔 단위 검사(연결 성분 수, 부피 범위)와 사람 검수를 섞습니다.
- ❌ **오해**: 엔트로피가 가장 높은 스캔부터 라벨하면 항상 최선이다.
  ✅ **실제**: 금속 아티팩트처럼 원래 판단이 어려운 스캔이 위를 차지해 라벨 비용만 크고 배울 것은 적을 수 있습니다. 비슷한 스캔만 뽑힐 수도 있어, 장비·아티팩트 유형별 다양성 기준을 함께 씁니다.
- ❌ **오해**: partial 라벨에서 라벨 안 된 치아는 배경으로 두면 된다.
  ✅ **실제**: 그러면 "이 치아는 치아가 아니다"라고 가르치게 됩니다. 라벨되지 않은 영역은 손실에서 빼야 합니다.

## 8. 연습문제

**문제 8-1 (★).** mean teacher에서 teacher를 student 복사본이 아니라 EMA로 만드는 이유를 두 가지 쓰세요.

<details><summary>정답과 풀이</summary>

(1) 여러 step의 student를 평균하므로 예측이 더 안정적이고 정확한 경우가 많아, 라벨 없는 데이터의 목표로 쓰기에 좋습니다. (2) 한 step의 잘못된 업데이트나 잡음에 덜 흔들려, student가 자기 자신의 실수를 바로 따라 배우는 것(confirmation bias)을 줄입니다. teacher는 gradient로 학습하지 않으므로 추가 역전파 비용도 없습니다.

</details>

**문제 8-2 (★).** 하치조관처럼 가는 구조에서 "확신도 0.9 이상 voxel만 pseudo-label로 쓰기"가 위험한 이유를 쓰세요.

<details><summary>정답과 풀이</summary>

관의 경계 voxel은 부분 부피 효과와 낮은 대비 때문에 확률이 0.5 근처라 대부분 걸러지고, 관 중심 voxel만 남습니다. 이 pseudo-label로 다시 학습하면 모델이 관을 실제보다 가늘게 그리는 쪽으로 기울고, 대비가 특히 낮은 구간은 아예 빠져 관이 끊길 수 있습니다. 로봇 안전에서는 관을 작게 그리는 것이 가장 위험한 방향입니다([9장](09_IACThinStructures.md)). 스캔 단위로 연결 성분 2개를 검사하거나(ToothFairy 1위), 경계 영역은 손실에서 빼되 관 부피가 줄지 않았는지 따로 확인합니다.

</details>

**문제 8-3 (★★).** 예제 5-1과 같은 student 값(2.0, 2.0, 3.0)과 teacher 시작값 1.0에서 `alpha = 0.99`로 세 step 업데이트한 teacher 값을 구하세요. 또 `alpha = 0.99`일 때 teacher가 "대략 최근 몇 step을 평균한 것"과 비슷한지, 한 번 들어온 student 값의 가중치가 절반 이하로 줄어드는 데 몇 step이 걸리는지 구하세요.

<details><summary>정답과 풀이</summary>

- step 1: 0.99 × 1.0 + 0.01 × 2.0 = **1.01**
- step 2: 0.99 × 1.01 + 0.02 = **1.0199**
- step 3: 0.99 × 1.0199 + 0.03 = 1.009701 + 0.03 = **1.039701**
- 대략 1/(1 − 0.99) = **100 step**
- 가중치는 step마다 0.99배가 되므로 0.99^n ≤ 0.5를 풉니다. 0.99^69 ≈ 0.4998이므로 **69 step**입니다.
- 검산: `t=1.0; for s in [2,2,3]: t=0.99*t+0.01*s` → `1.01, 1.0199, 1.039701`, `0.99**69` → `0.4998`

</details>

**문제 8-4 (★★).** 예제 5-2에 스캔 D(확률 0.8, 0.2, 0.8, 0.2)를 추가합니다. D의 평균 엔트로피를 구하고 A, B, C, D의 라벨 우선순위를 다시 정하세요. B와 D의 차이에서 무엇을 알 수 있나요?

<details><summary>정답과 풀이</summary>

- H(0.8) = −0.8 log₂0.8 − 0.2 log₂0.2 = 0.8 × 0.3219 + 0.2 × 2.3219 = 0.2575 + 0.4644 = **0.7219**. H(0.2)도 같으므로 D 평균 = **0.722**
- B는 (0.971 + 0.971 + 0.469 + 0.469) / 4 = **0.720**
- 순서: **D (0.722) > B (0.720) > C (0.614) > A (0.111)**
- D는 모든 voxel이 "적당히 확신"하고, B는 절반은 매우 헷갈리고 절반은 꽤 확신합니다. 평균은 거의 같지만 헷갈림의 모양이 다릅니다. 평균 하나로는 이를 구분하지 못하므로, 실제로는 상위 몇 %의 엔트로피 평균이나 엔트로피가 높은 voxel의 개수도 함께 봅니다.
- 검산: `H([0.8,0.2,0.8,0.2]).mean()` → `0.7219`, B → `0.7200`

</details>

**문제 8-5 (★★).** Cui 2022의 Expert-1 기준(수작업 147분, AI 초안 수정 4.3분)으로 CBCT 50건을 라벨링할 때 (가) 수작업과 (나) AI 초안 수정의 총 시간(시간 단위), (다) 줄어드는 비율을 구하세요.

<details><summary>정답과 풀이</summary>

- (가) 147 × 50 = 7,350분 = **122.5시간**
- (나) 4.3 × 50 = 215분 ≈ **3.58시간**
- (다) (147 − 4.3) / 147 ≈ **97.1%** 감소. 논문은 전체적으로 약 96.7% 단축이라고 요약했습니다(전문가 2명과 측정 방식 차이). 단, 이 수치는 학습에 쓴 기관과 비슷한 데이터에서 잘 동작하는 모델 기준입니다. 우리 장비에서는 수정 시간을 직접 재야 합니다.
- 검산: `147*50/60, 4.3*50/60, (147-4.3)/147` → `122.5 3.583 0.9707`

</details>

**문제 8-6 (★★★, 우리 프로젝트).** 우리 팀은 자사 장비로 찍은 CBCT 300건(라벨 없음)이 있고, 협력 병원 임플란트 플래닝 소프트웨어에서 하치조관 panoramic 선(sparse 라벨) 120건을 export할 수 있습니다. 라벨러는 3개월 동안 dense 3D 라벨을 약 30건 만들 수 있습니다. 치아·악골·좌우 하치조관 분할 모델을 만드는 **라벨 효율 계획**을 세우세요. (가) 첫 2주에 할 일, (나) 30건 dense 라벨을 어떤 스캔에, 어떤 용도로 쓸지, (다) semi-supervised와 sparse 라벨 활용, (라) 성공 여부를 판단할 비교 실험을 쓰세요.

<details><summary>정답과 풀이</summary>

- (가) DentalSegmentator와 ToothFairy2 Challenge 우승 모델(또는 ToothSeg)을 300건에 돌려 초안을 만들고, 스캔마다 관심 영역 평균 엔트로피, 하악관 연결 성분 수, 금속 아티팩트 여부를 표로 정리합니다. 장비·FOV·아티팩트 분포를 파악해 이후 선택의 기준으로 삼습니다.
- (나) 30건 중 **10건은 평가 전용**으로 먼저 떼어 둡니다(장비·아티팩트 유형별 층화, 초안 없이 처음부터 그리거나 두 사람 독립 검수). 나머지 20건은 엔트로피가 높으면서 유형이 다양한 스캔을 능동 학습으로 골라 **초안 수정 방식**으로 라벨링합니다. 하치조관은 끊긴 구간을 nnInteractive 같은 도구로 잇습니다.
- (다) sparse 120건은 Cipriano의 Deep Expansion처럼 dense 라벨 20건으로 확장기를 학습해 합성 dense 라벨을 만들고, 사전학습에 씁니다. 나머지 라벨 없는 스캔에는 pseudo-label을 만들되, 스캔 단위로 연결 성분 2개(좌우 관)와 관 부피 범위를 통과한 것만 씁니다(ToothFairy 1위 방식). 좌우 클래스가 있으므로 mirroring augmentation은 끕니다.
- (라) 평가 10건에서 ① 공개 모델 그대로, ② dense 20건만 완전 지도 fine-tune, ③ ② + sparse 확장 사전학습, ④ ③ + pseudo-label self-training을 비교합니다. 지표는 Dice만이 아니라 하치조관 HD95·최대 거리·연결 성분 수·clDice와 치아 번호 정확도입니다([8장](08_ToothInstanceFDI.md), [9장](09_IACThinStructures.md)). ④가 ②보다 안전 지표(특히 관 끊김과 위음성 거리)에서 나아지지 않으면 semi-supervised를 접고 라벨 예산을 늘립니다. 라벨 1건당 수정 시간도 기록해 루프 효과를 확인합니다. 외부 데이터(ToothFairy, STS-Tooth)를 쓰려면 라이선스를 먼저 확인합니다.

</details>

## 9. 정리

- ☐ 3D 라벨 비용을 리뷰의 숫자(147~160분 vs 4.3~4.9분)로 설명하고 총 라벨 시간을 계산할 수 있다
- ☐ pseudo-label, mean teacher(EMA), consistency 정규화가 라벨 없는 데이터를 쓰는 방식과 confirmation bias를 설명할 수 있다
- ☐ EMA teacher 업데이트와 voxel 엔트로피, 스캔 점수를 손으로 계산할 수 있다
- ☐ sparse 라벨, partial 라벨(ignore 마스크), 능동 학습의 다양성 기준을 설명할 수 있다
- ☐ STS 2023의 교훈과 DentalSegmentator 사전 라벨 기반 human-in-the-loop 루프를 우리 프로젝트에 맞게 설계할 수 있다

## 10. 더 알아보기

- 논문 리뷰: [STS 2023 챌린지 (2024 프리프린트)](../2024/2024_Wang_STSChallenge.md) · [STSR 2025 (2025, 프리프린트)](../2025/2025_STSRChallenge.md) · [3D-U-SAM (2023, 철회된 프리프린트)](../2023/2023_Zhang_3D-U-SAM.md) · [DentalSegmentator (2024)](../2024/2024_Dot_DentalSegmentator.md) · [Cipriano IAN 라벨 확장 (2022)](../2022/2022_Cipriano_IANLabelPropagation.md) · [ToothFairy (2024)](../2024/2024_Bolelli_ToothFairy.md) · [Cui 2022](../2022/2022_Cui_ToothAlveolarBone.md) · [ToothFairy2 (2025, CVPR)](../2025/2025_Bolelli_ToothFairy2.md)
- 방법: [Mean Teacher (Tarvainen & Valpola, NeurIPS 2017)](https://arxiv.org/abs/1703.01780) · [nnInteractive (2025, 프리프린트)](https://arxiv.org/abs/2503.08373)
- 도구: [SlicerDentalSegmentator (Apache-2.0)](https://github.com/gaudot/SlicerDentalSegmentator) · [가중치 Zenodo 10829675 (CC BY 4.0)](https://zenodo.org/records/10829675) · [STS-Tooth 데이터 (Zenodo 10597292)](https://zenodo.org/records/10597292)
- 이전 장: [10장 Transformer와 foundation model](10_TransformersFoundation.md) · 다음 장: [12장 CBCT와 IOS 융합](12_CBCT_IOS_Fusion.md) · 최신 흐름: [13장 2026 최신 동향](13_Trends2026.md) · 직접 해 보기: [14장 실습 로드맵](14_HandsOn.md)
