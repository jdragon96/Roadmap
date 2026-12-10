# [STSR 2025] MICCAI STSR 2025 Challenge: Semi-Supervised Teeth and Pulp Segmentation and CBCT-IOS Registration

> **한 줄 요약**: MICCAI 2025 STSR 챌린지 보고서다. 과제는 (1) 라벨 CBCT 30개와 비라벨 CBCT 수백 개로 치아와 치수강·근관을 준지도 분할하는 것, (2) CBCT와 IOS를 준지도 강체 정합하는 것이다. 분할 1위 U-Mamba2-SSL의 instance DSC는 0.6668, 근관 Dice는 약 0.64에 그쳤다. 정합 1위의 오차는 46.47 mm / 165.30°로, 사실상 실용 수준에 못 미친다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Yaqi Wang, Zhi Li (공동 1저자), Chengyu Wu, Jun Liu, …, Shuai Wang, Huiyu Zhou 외 총 18명 · Hangzhou Dianzi University, Hangzhou Dental Hospital Group, Queen Mary Univ. London, Shanghai Jiao Tong Univ., King's College London, DiceMed, Univ. of Leicester 등 |
| 학회/저널 · 연도 | arXiv preprint 2512.02867v1 (2025-12-02 제출) · MICCAI 2025(대전) ONDI 워크숍 공식 챌린지 보고서 · 저널 게재 여부는 원문 미확인 |
| 링크 | [arXiv](https://arxiv.org/abs/2512.02867) · [HTML](https://arxiv.org/html/2512.02867v1) · [Code (참가팀 코드, 기술 보고서)](https://github.com/ricoleehduu/STS-Challenge-2025) · [Challenge](https://songhen15.github.io/STSdevelop.github.io/miccai2025/index.html) · Data: 공개 저장소에 없음(Data Access Agreement 기반 배포. 원문 Data availability에는 "Data will be made available on request") |
| 태스크 | Task 1: CBCT 치아와 치수강·근관 준지도 3D instance segmentation(FDI) / Task 2: CBCT-IOS 준지도 강체 정합(악궁별 4×4 행렬) |
| 대상 구조 | 영구치(사랑니 포함), 치아별 치수강·근관. 턱뼈와 IAC는 **포함하지 않음** |
| 데이터 | CBCT: 라벨 30 + 비라벨 250(Table 1. 본문 3.1.1은 "약 300"), 검증 라벨 40, 테스트 비공개, voxel 0.08–0.45 mm 다중 해상도 / IOS: 라벨 60 + 비라벨 640(Table 1. Task 2 본문은 학습 라벨 30쌍, 비라벨 약 300쌍, 검증 50쌍) · CC BY-NC-ND(연구 목적 한정, 상업적 이용과 재배포 금지) |
| 핵심 지표 | Task 1 1위(zhiqin1998): Image DSC 0.9176, Instance DSC 0.6668, IA 0.5778 · 근관 Dice_Instance 0.6470 · Task 2 1위(DiceMed): Translation 46.47 mm, Rotation 165.30° |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#challenge` `#MICCAI2025` `#semi-supervised` `#pulp-canal` `#tooth-instance-segmentation` `#CBCT-IOS-registration` `#nnU-Net` `#Mamba`

> ⚠️ **리뷰어 주의(원문 품질)**: 이 preprint(v1)는 전년도 **STS 2024 보고서 문장과 표를 그대로 옮긴 부분이 많고**, 수치도 서로 맞지 않는다. 아래 리뷰는 STSR 2025 전용으로 보이는 표(Table 1, 6–10)를 우선 근거로 삼았다. 확인된 불일치는 다음과 같다.
> - 초록의 "top segmentation Dice 0.967, IA 0.738(hidden validation)"은 본문 어떤 표에도 없다.
> - 5.4.1절의 "ChohoTech Instance DSC 92.15%, baseline 30.80%", "Houwentai 2위"와 Table 4·5(2D/3D 팀 표)는 STS 2024 팀과 결과다.
> - 순위가 표마다 다르다. Table 6은 zhiqin1998, jichangkai, DiceMed 순으로 1–3위이고, Table 8–10은 zhiqin1998, DiceMed, cccc2024, jichangkai에 1, 2, 4, 6위를 매겼다.
> - 5.3절은 "DiceMed의 IA가 최고"라고 하지만, Table 6에서는 zhiqin1998(0.5778)이 DiceMed(0.5099)보다 높다.
> - "Table ??", "Fig. ??" 같은 깨진 참조가 있다. 6장 Discussion과 7장 Conclusion은 "STS 2024"를 주어로 쓰고 있다.
> - 순위 산정(지표 집계) 방식이 명시되어 있지 않다(원문 미확인).

---

## 1. 3줄 요약

1. **문제**: 치수강·근관은 가늘고 대비가 낮아 voxel 라벨링 비용이 매우 크다. CBCT-IOS 정합용 정답 변환 행렬을 만드는 것도 노동집약적이다. 기존 공개 벤치마크는 치아 instance 분할에 머물러, 내부 근관 구조와 멀티모달 정합은 다루지 않았다.
2. **방법**: 소량의 라벨 데이터와 대량의 비라벨 데이터로 준지도학습(SSL) 벤치마크 두 과제를 열고, Codabench와 Docker로 평가했다. 지표는 Dice, IoU, NSD(image/instance), IA(Instance Agreement), 정합 오차(TransErr, RotErr), 추론 시간, GPU 메모리 AUC다.
3. **결과**: 분할 1위 U-Mamba2-SSL(DAE 사전학습 → consistency → pseudo-label)의 Image DSC는 0.9176이었다. 하지만 instance DSC는 0.6668, IA는 0.5778로 치아별 식별이 여전히 약하다. 근관 Dice는 최고 0.647(instance)이다. 정합은 1위도 평균 46.47 mm / 165.30° 오차였다.

## 2. 그림으로 보는 논문

> arXiv HTML의 그림 앵커로 링크한다. 이 리뷰는 **CBCT 분할 트랙(Task 1)**에 집중하고, 정합 트랙(Task 2)은 짧게 요약한다.

### 2.1 전체 파이프라인 (다시 그리기)

**챌린지 구성 (3.1–3.4절)**

```mermaid
flowchart LR
    D1["CBCT 라벨 30 + 비라벨 250~300<br/>voxel 0.08~0.45 mm"] --> T1["Task 1: 준지도 분할<br/>치아 + 치수강·근관 · FDI instance"]
    D2["IOS 라벨 60 + 비라벨 640<br/>CBCT-IOS 쌍"] --> T2["Task 2: 준지도 강체 정합<br/>악궁별 4x4 변환"]
    T1 --> V["검증: Codabench 온라인<br/>CBCT 40 · 정합 50쌍"]
    T2 --> V
    V --> TS["테스트: Docker 제출<br/>비공개 셋 · 주최 측 실행"]
    TS --> M1["분할 지표<br/>Dice · IoU · NSD · IA"]
    TS --> M2["정합 지표<br/>TransErr mm · RotErr deg"]
    TS --> M3["효율 지표<br/>RT · AUC-GPU"]
```

**분할 1위 U-Mamba2-SSL 3단계 학습 (Fig. 5, 4.2.1절)**

```mermaid
flowchart LR
    S0["U-Mamba2<br/>U-Net bottleneck에 Mamba2 SSM"] --> S1["Stage a: DAE 자기지도 사전학습<br/>noise · downsample · mask 복원<br/>전체 데이터 사용"]
    S1 --> S2["Stage b: 지도 loss 라벨 30<br/>+ 비라벨 consistency<br/>입력·특징 공간 perturbation"]
    S2 --> S3["Stage c: b + pseudo-label<br/>confidence 0.75 이상만 사용"]
    S3 --> OUT["치아 + 근관 instance mask"]
```

### 2.2 핵심 Figure 해설

#### Fig. 1: STSR 2025 프레임워크와 임상 활용 ([원문 보기](https://arxiv.org/html/2512.02867v1#S1.F1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 왼쪽부터 멀티모달 데이터 획득(CBCT, IOS), 준지도 학습 코어(U-Mamba, PointNet++ 등 encoder-decoder), 후속 임상 활용(교정, 근관 치료, 임플란트 시뮬레이션, LLM 리포트) | 왼쪽에서 오른쪽으로 흐르는 개념도다 | IOS의 고해상도 치관과 CBCT의 치근을 합친 "digital patient"를 목표로 한다. 정량 정보는 없다 |

#### Table 1 · Fig. 3: 데이터 통계와 참가 현황 ([Table 1](https://arxiv.org/html/2512.02867v1#S1.T1) · [Fig. 3](https://arxiv.org/html/2512.02867v1#S2.F3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Table 1은 IOS(라벨 60 / 비라벨 640)와 CBCT(라벨 30, 29,240 slices / 비라벨 250, 60,000 slices, voxel 0.08–0.45 mm) 통계, Fig. 3은 참가국 지도와 일정 | 라벨과 비라벨 비율이 약 1:8이다 | Task 1에는 **78팀, 392 제출**이 있었다. Task 2는 52팀이 등록했지만 제출은 29건뿐이다. 3D 분할 테스트를 끝까지 완료한 팀은 많지 않다 |

#### Fig. 5: U-Mamba2-SSL 구조, 분할 1위 ([원문 보기](https://arxiv.org/html/2512.02867v1#S4.F5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) noise, downsample, mask로 오염시킨 입력을 복원하는 DAE 사전학습 (b) 지도 loss와 비라벨 consistency 정규화 (c) 높은 confidence의 pseudo-label 추가 | (a)에서 (c)로 갈수록 비라벨 데이터를 더 적극적으로 쓴다 | 사전학습, consistency, pseudo-label을 **순차적으로 쌓는 다단계 SSL**이 1위를 했다. pseudo-label threshold는 0.75다 |

#### Fig. 6: nnU-Net 기반 분할 모델 ([원문 보기](https://arxiv.org/html/2512.02867v1#S4.F6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 치아와 근관 분할용 nnU-Net 기반 모델 구조(캡션만 있고, 어느 팀 것인지는 명시되지 않음) | 4.1절 Ji Changkai(Efficient nnU-Net: TTA 제거, PyTorch native interpolation)와 DiceMed(2단계 pseudo-labeling)를 함께 읽는다 | DiceMed는 라벨 30개로 750 epoch 학습하고, 비라벨 300개에 pseudo-label을 만든 뒤 500 epoch 더 학습했다. 단순한 레시피로 3위(Table 6 기준)를 했다 |

#### Table 6 · Fig. 8: 분할 순위표와 안정성 ([Table 6](https://arxiv.org/html/2512.02867v1#S5.T6) · [Fig. 8](https://arxiv.org/html/2512.02867v1#S5.F8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Table 6은 순위 1–7팀의 image-level(DSC, IoU, NSD)과 instance-level(DSC, IoU, NSD, IA) 지표 mean(±std), Fig. 8은 (a) 팀별 Dice와 IoU 분포 (b) 어려운 케이스와 쉬운 케이스 비교 | image-level은 치아 전체를 하나로 본 겹침이고, instance-level은 치아·근관마다 따로 매칭한다 | **Image DSC는 0.85–0.94로 높지만 instance DSC는 최고 0.67이다.** 개별 치아·근관을 구분하고 번호를 매기는 것이 병목이다. 2위 jichangkai는 Image DSC 0.9431로 1위보다 높고 std도 작지만 instance 지표에서 밀린다 |

#### Table 8 · Table 9: 거시 구조와 근관 시스템 분리 평가 ([Table 8](https://arxiv.org/html/2512.02867v1#S5.T8) · [Table 9](https://arxiv.org/html/2512.02867v1#S5.T9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Table 8은 치아 등 거시 구조, Table 9는 근관 시스템에 대한 Dice, IoU, NSD(image/instance) | 같은 팀의 Table 8과 Table 9 값을 비교한다 | 거시 구조 Dice는 약 0.82–0.87인데 **근관 Dice는 최고 0.64–0.65**다. 근관에서는 NSD(0.93–0.94)가 높고 Dice가 낮다. 표면 위치는 대략 맞지만 가는 관의 두께와 길이는 틀린다는 뜻이다. 순위 하위 팀과 baseline은 근관 Dice가 0에 가깝다 |

#### Fig. 9 · Fig. 10: 정성 결과(Qualitative) ([Fig. 9](https://arxiv.org/html/2512.02867v1#S5.F9) · [Fig. 10](https://arxiv.org/html/2512.02867v1#S5.F10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 9는 3D CBCT 분할 결과 시각 비교(캡션만 있음), Fig. 10은 GT(a)와 상위 팀 출력(b, c), 2D 슬라이스 비교(d) | L은 분할 누락(under-segmentation, 인접 치아 병합), O는 과분할(주변 뼈로 침범), R은 인식 오류(분할은 맞지만 번호가 틀림) | 3D 형태 복원은 대체로 되지만 **instance 분리와 번호 식별**이 여전히 문제다. Fig. 10 캡션이 언급하는 팀(Houwentai)은 STS 2024 참가팀이라 2025년 결과 그림인지 불확실하다 |

**실패 사례** (5.3, 5.4, 5.5.2, 6.2절):
- **치근단(apical third) 누락**: DiceMed 보고서에 따르면 낮은 CNR과 partial volume 효과 때문에 치근 끝 1/3이 비어 마스크가 끊기고, 3D 재구성이 해부학적으로 틀어진다.
- **근관 두께와 길이 오차**: 1위 팀도 근관의 정확한 두께와 길이를 예측하지 못했다.
- **LFOV(제한 시야) 스캔의 FP**: 표준이 아닌 작은 FOV 스캔에서 오검출이 생긴다.
- **인접 치아 혼동**: 3D에서 가장 어려운 케이스(0024)는 작은 치근단과 인접 치아 간 오식별 때문에 어려웠다(Fig. 12).
- 데이터셋에는 부정교합, 결손치, 근관 치료 흔적, 금속 보철, 교정 브래킷, 임플란트, 각종 X선 아티팩트가 포함되어 있다고 기술한다. 다만 이 조건별 성능 분해는 없다. Table 10 "Special Condition"은 std가 모두 0.0000이라 단일 케이스로 추정된다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

**(a) Table 6: 팀별 Image DSC(막대)와 Instance DSC(선) (%)**

```mermaid
xychart-beta
    title "STSR 2025 Task 1 - Image DSC (bar) vs Instance DSC (line), Table 6"
    x-axis ["1 zhiqin1998", "2 jichangkai", "3 DiceMed", "4 cccc2024", "5 minh_dang", "6 GUETIICI", "7 junqiangmler"]
    y-axis "DSC (%)" 0 --> 100
    bar [91.76, 94.31, 84.78, 45.21, 81.05, 86.60, 36.86]
    line [66.68, 62.68, 60.19, 30.52, 14.64, 0.43, 8.99]
```

**(b) Table 9: 근관 시스템 Dice_Instance (%)**

```mermaid
xychart-beta
    title "Root canal system - Dice_Instance, Table 9"
    x-axis ["zhiqin1998", "DiceMed", "cccc2024", "jichangkai", "minh_dang", "GUETIICI", "junqiangmler", "baseline"]
    y-axis "Dice (%)" 0 --> 70
    bar [64.70, 62.30, 62.02, 59.27, 0.17, 0.13, 0.00, 7.61]
```

### 3.2 핵심 수치 표

**Table 6: Task 1 분할 순위표 (mean, ±std는 생략)**

| 순위 · 팀 | Image DSC ↑ | Image IoU ↑ | Image NSD ↑ | Inst. DSC ↑ | Inst. IoU ↑ | Inst. NSD ↑ | IA ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1 · zhiqin1998** (U-Mamba2-SSL) | 0.9176 | 0.8822 | 0.9487 | **0.6668** | **0.5513** | **0.8838** | **0.5778** |
| 2 · jichangkai (Efficient nnU-Net) | **0.9431** | **0.8929** | **0.9934** | 0.6268 | 0.4994 | 0.8786 | 0.4748 |
| 3 · DiceMed (nnU-Net + pseudo-label) | 0.8478 | 0.7862 | 0.8530 | 0.6019 | 0.4815 | 0.8110 | 0.5099 |
| 4 · cccc2024 | 0.4521 | 0.4344 | 0.4704 | 0.3052 | 0.2477 | 0.4156 | 0.2509 |
| 5 · minh_dang | 0.8105 | 0.6902 | 0.8666 | 0.1464 | 0.1135 | 0.1964 | 0.1131 |
| 6 · GUETIICI | 0.8660 | 0.7779 | 0.9352 | 0.0043 | 0.0022 | 0.0232 | 0.0000 |
| 7 · junqiangmler | 0.3686 | 0.3419 | 0.3981 | 0.0899 | 0.0766 | 0.1075 | 0.0875 |

**Table 8 · 9: 거시 구조와 근관 시스템 (Dice_Instance / NSD_Instance)**. 순위 표기는 원문 그대로다.

| 순위 · 팀 | 거시 구조 Dice_Inst. | 거시 구조 NSD_Inst. | 근관 Dice_Inst. | 근관 NSD_Inst. |
| --- | --- | --- | --- | --- |
| 1 · zhiqin1998 | **0.8701** | 0.9719 | **0.6470** | **0.9430** |
| 2 · DiceMed | 0.8217 | 0.9244 | 0.6230 | 0.9376 |
| 4 · cccc2024 | 0.8693 | **0.9797** | 0.6202 | 0.9428 |
| 6 · jichangkai | 0.8431 | 0.9726 | 0.5927 | 0.9338 |
| 8 · minh_dang | 0.6793 | 0.8284 | 0.0017 | 0.0290 |
| 9 · GUETIICI | 0.0164 | 0.0450 | 0.0013 | 0.0216 |
| 11 · junqiangmler | 0.7787 | 0.9512 | 0.0000 | 0.0000 |
| 12 · baseline | 0.8025 | 0.9773 | 0.0761 | 0.1502 |

Table 8의 Dice_Image 값과 Dice_Instance 값은 모든 팀에서 똑같이 적혀 있다. 원문 표기 그대로 옮겼다.

**Table 7: Task 2 정합 (참고)**

| 순위 · 팀 | Mean Translation Error (mm) ↓ | Mean Rotation Error (°) ↓ |
| --- | --- | --- |
| 1 · DiceMed (PointNetLK 스타일 + 2단계 pseudo-label) | 46.47 (±200.40) | 165.30 (±83.87) |
| 2 · jichangkai (공식 baseline 확장) | 161.08 (±12986.90) | 164.57 (±106.48) |
| baseline | 217.82 (±13594.51) | 156.98 (±142.37) |

### 3.3 Ablation: 무엇이 효과가 있었나

챌린지 보고서라서 통제된 ablation은 없다. 팀 간 비교에서 읽을 수 있는 점은 다음과 같다.

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| 다단계 SSL(DAE 사전학습 → consistency → pseudo-label, U-Mamba2) vs 단순 pseudo-label(nnU-Net, DiceMed) | Instance DSC 0.6668 vs 0.6019, IA 0.5778 vs 0.5099 (Table 6) | 저자들은 체계적인 다단계 SSL이 비라벨 데이터에서 더 견고한 특징을 배운 것을 1위의 원인으로 본다. 아키텍처와 SSL 방식이 함께 다르므로 단독 효과는 분리할 수 없다 |
| 효율 중심 nnU-Net(TTA 제거, jichangkai) | Image DSC 0.9431로 최고, std 0.0183으로 가장 안정적. Instance DSC는 0.6268 | 전체 치아 영역 분할은 표준 nnU-Net만으로도 충분히 높다. 차이는 instance와 번호 구분에서 난다 |
| 거시 구조 vs 근관 | 상위 4팀의 거시 구조 Dice_Inst. 0.82–0.87 vs 근관 0.59–0.65 (Table 8, 9) | 가늘고 대비가 낮은 근관은 SSL로도 Dice 0.65를 넘지 못했다 |
| SSL 미사용 baseline (Table 9) | 근관 Dice_Inst. 0.0761 | 공식 baseline(nnU-Net, 라벨 30개)은 근관을 거의 분할하지 못한다. 5.4.1절의 "SSL로 +61%p" 수치는 STS 2024 값이라 STSR 2025 근거로 쓰지 않는다 |

## 4. 방법 핵심

- **입력/출력**: Task 1은 다중 해상도 CBCT(표준화 재구성과 리샘플링 후)를 넣고 치아·근관 instance mask(FDI ID)를 얻는다. Task 2는 CBCT와 IOS 메시를 넣고 상·하악 각각의 4×4 강체 변환을 얻는다. 추론 시간 상한은 케이스당 Tmax로, 예시로 60 s가 제시되어 있다.
- **백본**: nnU-Net(Ji Changkai, DiceMed), U-Mamba2(U-Net bottleneck에 Mamba2, Zhi Qin), TCM-UNet(CMambaBlock과 Tri-Axis Attention Module, Chen Liangyu)이 쓰였다. Task 2는 PointNet++와 SVD(baseline, Fig. 7), PointNetLK 스타일 반복 정합을 썼다.
- **핵심 아이디어(1위 U-Mamba2-SSL)**:
  1. Mamba2 SSM을 U-Net bottleneck에 넣어 전역 공간 관계를 모델링한다.
  2. 전체 데이터에 DAE 자기지도 사전학습을 한다.
  3. 입력·특징 공간 perturbation consistency를 거쳐 confidence 0.75 이상 pseudo-label로 학습한다.
- **손실 함수**: 대부분 Dice + CE 조합이다. TCM-UNet은 Dice + CE에 deep supervision을 더했다. Fig. 11은 Dice + CE 복합 손실이 가장 흔하다고 정리하는데, 2D와 3D 트랙 기준이라 STS 2024 집계일 가능성이 있다. 1위 팀의 정확한 loss 구성은 원문 미확인이다.
- **평가 지표**: Dice, mIoU, NSD(허용오차 τ, 예시 2 mm)를 image/instance 단위로 계산한다. IA는 IoU 0.5 이상으로 맞힌 카테고리 수를 GT와 예측 카테고리 합집합 수로 나눈 값이다. 정합은 TransErr(‖t_pred − t_gt‖₂)와 RotErr(trace 기반 상대 회전각)로 평가하고, 보조로 NCC, MI, NMI를 정의했다. 효율은 RT와 AUC-GPU(메모리-시간 곡선 면적)로 본다.
- **학습 설정**: DiceMed는 라벨 30개로 750 epoch 학습 후 pseudo-label을 더해 500 epoch를 추가로 학습했다. 나머지 팀의 GPU, epoch 등 STSR 2025 전용 학습 설정은 원문 미확인이다. Table 4·5의 학습 설정 표는 STS 2024 팀 기준이다.

**Task 2 요약 (정합 트랙)**: 정답은 알고리즘으로 거칠게 정합한 결과를 임상의와 엔지니어가 3D 환경에서 수동 미세조정해 만들었다(악궁별 4×4 행렬). 상위 팀은 가벼운 point-cloud 인코더(Conv1D-BN-ReLU와 global pooling)를 썼다. 그 뒤에 PointNetLK식 6-DoF 증분 갱신이나 미분 가능한 SVD 헤드를 붙이고, 라벨 쌍으로 학습한 다음 pseudo-label을 필터링해 fine-tune했다. 손실은 descriptor matching, 변환 회귀(L2), Chamfer distance 조합이다. 그러나 **1위도 평균 46.47 mm / 165.30°**이고 baseline(217.82 mm / 156.98°)과 회전 오차 차이가 거의 없다. 평균 회전 오차가 165°라는 것은 대부분의 케이스에서 방향 자체가 뒤집혔다는 뜻으로 보인다(리뷰어 해석). 그런데 원문 5.6.5절은 "consistent performance across arch regions"라고 서술해 표와 서술이 맞지 않는다.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 치아 안의 **치수강·근관**을 instance 단위로 라벨링한 드문 공개 벤치마크다 | 보고서 품질이 낮다. STS 2024 문장과 표가 섞여 있고, 순위와 수치가 표마다 다르며, 깨진 참조가 있고, 순위 산정 방식이 없다. **인용 전에 원 표를 직접 확인해야 한다** |
| image-level과 instance-level 지표를 분리했다. 영역은 맞지만 치아·근관 식별은 틀리는 현상을 정량화했다 | 라벨 데이터가 30개로 작다. 다중 해상도·다중 기관이라고 하지만 장비, 제조사, 기관별 내역이 없다 |
| 상위 팀 코드와 기술 보고서를 GitHub에 공개했다 | 데이터 라이선스가 **CC BY-NC-ND**다. 상업적 이용과 2차 배포가 금지된다. 리포지토리에는 데이터가 없고 LICENSE 파일도 없다 |
| 추론 시간과 GPU 메모리 AUC 같은 배포 지향 효율 지표를 도입했다 | 정합 트랙 결과(수십~수백 mm, 약 165°)는 사실상 실패 수준인데, 본문은 이를 긍정적으로 서술한다 |
| 인간-기계 협업 라벨링 시간 연구(6.3절, Fig. 13): CBCT 볼륨당 라벨링 시간이 3.5–4.9시간에서 5.7–8.2분으로 줄었다 | 6.3절 연구는 X선(소아·성인)을 포함하고 "STS 2024" 맥락에서 서술되어 있어, STSR 2025 모델로 수행했는지 불확실하다 |

**재현성**: 코드 ☑ ([ricoleehduu/STS-Challenge-2025](https://github.com/ricoleehduu/STS-Challenge-2025). Task 1의 1–3위와 Task 2의 1–2위 코드 zip, 기술 보고서, 참가팀 Docker. LICENSE 파일 없음, 저작권 표기는 Hangzhou Dianzi University) · 가중치 ☐ (코드 zip에 포함되는지는 원문 미확인) · 데이터 ☐/△ (Data Access Agreement와 등록 기반 배포, CC BY-NC-ND. 원문 Data availability는 "available on request". 초록은 "GitHub에 공개"라고 하지만 리포지토리에는 데이터가 없다)

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**
  - **방법론 참고**: 라벨이 적은 우리 상황(자체 장비 CBCT를 소량만 라벨링하고 비라벨은 많은 경우)에 "DAE 사전학습 → consistency → 고신뢰 pseudo-label(threshold 0.75)" 다단계 SSL 레시피(U-Mamba2-SSL)와 DiceMed의 단순 2단계 pseudo-label nnU-Net을 참고할 수 있다. ToothFairy2 공개 데이터로 IAC와 턱뼈를 학습하고, 자체 비라벨 CBCT로 도메인 적응을 할 때 적용할 후보다.
  - **평가 지표**: image-level과 instance-level Dice를 분리하는 방식, IA(IoU 0.5 이상 매칭 비율), 효율 지표(RT, AUC-GPU)는 로봇 탑재 추론 모델 평가 체계에 그대로 차용할 수 있다.
  - **라벨링 비용 근거**: 좋은 초기 예측을 수정하는 방식이 CBCT 볼륨당 수 시간에서 수 분으로 시간을 줄였다는 6.3절 결과는 반자동 라벨링 도입 근거로 쓸 수 있다. 다만 STS 2024 혼입 가능성이 있다.
- **주의할 점**
  - **데이터 라이선스**: CC BY-NC-ND이므로 **제품 모델 학습에는 사용할 수 없다.** 연구와 내부 비교용으로만 쓸 수 있고, 데이터를 가공하거나 재배포할 수 없다.
  - **대상 구조 불일치**: 턱뼈와 IAC가 없다. 우리 핵심 요구(IAC 안전 마진, 턱뼈)에는 직접 기여하지 않는다. 근관 치료 로봇이 아니면 우선순위가 낮다.
  - **정합 트랙 결과는 쓸 수 없다**: CBCT-IOS 정합이 필요하면 이 챌린지 방법 대신 고전적 ICP나 세그멘테이션 기반 정합을 따로 검토해야 한다. 2.2절에 인용된 선행 임상 연구는 RMS 0.19 mm 수준을 보고했다.
  - **수치 인용 주의**: 초록의 Dice 0.967과 IA 0.738, 본문의 92.15%는 STSR 2025 표에서 확인되지 않는다. 내부 문서에는 Table 6·9 값만 인용한다.
- **다음 액션**
  - [ ] U-Mamba2-SSL과 DiceMed 코드를 받아 ToothFairy2(라벨) + 자체 비라벨 CBCT 조합에서 SSL 효과를 실험으로 검증 (담당: 미정, 기한: 미정)
  - [ ] instance-level Dice와 IA를 사내 평가 스크립트에 추가 (담당: 미정, 기한: 미정)
  - [ ] CBCT-IOS 정합이 로드맵에 있으면 별도 문헌 조사(ICP 계열, 세그멘테이션 기반) 진행 (담당: 미정, 기한: 미정)
  - [ ] 이 preprint의 개정판(v2)이나 저널 게재본이 나오면 수치 불일치 재확인 (담당: 미정, 기한: 미정)

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [STS Challenge (Wang et al., 2024)](../2024/2024_Wang_STSChallenge.md) | 선행 연구. 같은 주최 측의 이전 준지도 치아 분할 챌린지. 이 보고서에 해당 회차 내용이 대량으로 섞여 있다 |
| [ToothFairy2 데이터셋 (Bolelli et al., CVPR 2025)](./2025_Bolelli_ToothFairy2.md) | 비교 대상. Table 2에서 비교한 공개 CBCT 데이터셋(42클래스, IAC와 턱뼈 포함, CC BY-NC-SA) |
| [ToothFairy2 Challenge (Bolelli et al., MedIA 2026)](../2026/2026_Bolelli_ToothFairy2Challenge.md) | 비교 대상. 완전 지도 다구조 분할 챌린지. 상위권이 모두 nnU-Net이라는 결론이 이 챌린지와 비슷하다 |
| [ToothFairy Challenge (Bolelli et al., IEEE TMI 2024)](../2024/2024_Bolelli_ToothFairy.md) | 비교 대상. 참고문헌 [13]. IAC 분할 챌린지 |
| [Tooth & Alveolar Bone Segmentation (Cui et al., Nat. Commun. 2022)](../2022/2022_Cui_ToothAlveolarBone.md) | 선행 연구. 완전 지도 CBCT 치아·치조골 분할 |
| [Multiclass Orthodontics Segmentation (Wang et al., 2021)](../2021/2021_Wang_MulticlassOrthodontics.md) | 관련 연구. 교정 목적 CBCT 다중 클래스 분할(관계 세부는 해당 리뷰 참조) |
| [3D-U-SAM (Lin et al., 2023)](../2023/2023_Zhang_3D-U-SAM.md) | 관련 연구. SAM 기반 치아 분할. 본문은 SAM 통합을 주요 경향으로 언급한다 |
| [ToothSeg (2025)](./2025_ToothSeg.md) | 관련 연구. CBCT 치아 분할(관계 세부는 해당 리뷰 참조) |
| [AACN ToothSeg (2026)](../2026/2026_AACN_ToothSeg.md) | 관련 연구. CBCT 치아 분할(관계 세부는 해당 리뷰 참조) |
