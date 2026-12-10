# [3D-U-SAM] 3D-U-SAM Network For Few-shot Tooth Segmentation in CBCT Images

> **한 줄 요약**: SAM의 2D 사전학습 conv 가중치를 3D conv로 "근사"해 재사용하고(학습 파라미터 104.06M → 15.21M), U-Net식으로 encoder 중간 특징을 합쳐 디코딩해서, 라벨 10개만으로 CBCT 치아(binary) 분할 Dice 91.04%를 보고한 few-shot 프리프린트. 다만 v2·v3가 철회(withdrawn)되었고 실험 근거가 약하다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | **Yifu Zhang** 외 3명 (Zuozhu Liu, Yang Feng, Renjing Xu) · HKUST(Guangzhou), Zhejiang University–UIUC Institute, Angelalign Inc. |
| 학회/저널 · 연도 | arXiv 프리프린트 2023 (v1: 2023-09-20). **v2(2024-02-17)·v3(2024-02-28)은 저자가 철회**("The paper needs to be updated"). ICASSP 2024 등 정식 게재: **확인되지 않음** (IEEE 4쪽 학회 포맷이지만 게재 기록을 찾지 못함) |
| 링크 | [arXiv abs](https://arxiv.org/abs/2309.11015) · [PDF v1](https://arxiv.org/pdf/2309.11015v1) · Code: 없음 · Data: CTooth+ (공개 데이터셋, 원 논문 Cui et al. 2022) |
| 태스크 | CBCT 치아 3D semantic segmentation (치아 vs 배경, binary). 개별 치아 instance·번호 부여 없음 |
| 대상 구조 | 치아만. 치조골·하치조관(IAN)·악골은 대상 아님 |
| 데이터 | CTooth+ 기반. 원문 표기: "5504 annotated CBCT images of 22 patients and 25876 unlabeled images of 146 patients"(images = 슬라이스로 보임). 학습 10 / 검증 10 / 테스트 10 "annotated data". **볼륨 단위·voxel spacing 원문 미확인** (22명 환자로 30개 분할이 어떻게 나왔는지 설명 없음) |
| 핵심 지표 | F1(Dice) 91.04% · IoU 86.72% · F2 93.05% · F0.5 89.73% (학습 10개, Table 2). HD 등 거리 지표 없음 |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

> 파일명은 팀 규칙상 `2023_Zhang_3D-U-SAM.md`로 두었지만, **실제 1저자는 Yifu Zhang**이다.

**키워드**: `#CBCT` `#tooth-segmentation` `#few-shot` `#SAM` `#foundation-model` `#2D-to-3D-adapter` `#withdrawn-preprint`

---

## 1. 3줄 요약

1. **문제** — 3D 치아 라벨은 비싸서(반악 하나 수동 라벨에 15–30분, 원문 인용) 데이터가 적다. SAM은 일반화 능력이 좋지만 2D 자연 영상용이라 3D CBCT에 바로 못 쓰고, 구조를 바꾸면 사전학습 가중치를 버려야 한다.
2. **방법** — (1) SAM image encoder의 d×d 2D conv 커널을 d번 복제해 d×d×d로 만든 고정 텐서 f′와 새로 학습하는 3D 커널 g를 합성(F3D = f′ ∗ g)해 3D conv를 근사, (2) encoder 각 층 출력을 원해상도로 upsample 후 **합(summation)** 으로 융합하는 U-Net식 skip 연결 + 경량 3D 디코더.
3. **결과** — 라벨 10개 학습 시 F1(Dice) 91.04%로 3D-UNet 82.60%, STSNet 88.12% 대비 우위(Table 2). 라벨 5개면 79.99%로 급락, 20개면 92.00%(Table 3).

## 2. 그림으로 보는 논문

> arXiv HTML(ar5iv) 버전이 렌더링되지 않아(내용 없음) PDF v1 페이지로 링크했다. 논문 전체에 Figure는 **2개뿐**이고, 정성 결과·실패 사례 그림은 없다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 3D CBCT 볼륨<br/>슬라이스 분할 없이 3D 그대로"] --> B["SAM image encoder - ViT<br/>2D conv를 3D로 근사"]
    B --> B1["F3D = f′ ∗ g<br/>f′: 2D 사전학습 커널 복제, 고정<br/>g: d×d×d 랜덤 초기화, 학습"]
    B --> C["encoder 중간 출력 N개<br/>원해상도로 upsample"]
    C --> D["Fusion layer G1<br/>N개 특징을 합산 후 W1 적용"]
    D --> E["경량 3D 디코더 G2 ... GN<br/>모든 2D conv를 3D conv로 교체"]
    E --> F["출력: 3D 치아 마스크<br/>binary"]
```

학습 파라미터는 원래 104.06M에서 15.21M으로 줄었다고 보고한다(원문 2.3절). Prompt(point·box) 입력을 실제 학습·추론에 썼는지는 **원문 미확인**이다(본문은 SAM의 hint encoder를 설명만 한다).

### 2.2 핵심 Figure 해설

#### Fig. 1 — The Overall Work ([원문 보기, PDF p.2](https://arxiv.org/pdf/2309.11015v1#page=2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 3D-U-SAM 전체 구조: image encoder → encoder 중간 출력 추출 → 정보 융합 디코더 → 3D 마스크 | 왼쪽 입력 볼륨에서 오른쪽 마스크로 흐른다. encoder 블록에서 아래로 내려오는 화살표가 U-Net식 skip(합산 융합) 경로 | SAM 구조를 크게 바꾸지 않고 "encoder 재사용 + 디코더 교체"로 3D화했다는 것이 핵심. 위 Mermaid가 이 그림을 다시 그린 것 |

#### Fig. 2 — 2D to 3D Adapter ([원문 보기, PDF p.2](https://arxiv.org/pdf/2309.11015v1#page=2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 2D 사전학습 커널 f(1×d×d)를 d번 복제해 f′(d×d×d)를 만들고, 학습 커널 g와 3D 합성해 F3D를 얻는 과정 | f는 학습 중 고정, g만 업데이트된다. 커널 크기 d는 "필요에 따라 선택" | 2D 가중치를 3D로 "inflate"하는 아이디어(I3D류)와 비슷하다. 사전학습 지식을 보존하면서 학습 파라미터를 줄이는 PEFT 성격의 설계 |

#### 정성 결과(Qualitative) Figure — 없음

논문에 분할 결과 시각화 그림이 **없다**. 따라서 경계 품질, 인접 치아 붙음, 금속 아티팩트 영향 등을 눈으로 확인할 수 없다.

**실패 사례**: 원문에 실패 사례 그림·분석이 없다. 표에서 읽을 수 있는 유일한 실패 신호는 "라벨 5개일 때 F1 79.99%로 급락"(Table 3)과 "F0.5가 STSNet보다 낮음 → precision이 상대적으로 약하고 과분할 경향"(Table 2) 정도다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

비교 실험 (Table 2, 학습 라벨 10개, 테스트 10개):

```mermaid
xychart-beta
    title "Table 2 비교 실험 F1 Dice (%)"
    x-axis ["3D-Unet", "TSMDL", "STSNet", "3D-U-SAM"]
    y-axis "F1 Dice (%)" 70 --> 100
    bar [82.60, 85.57, 88.12, 91.04]
```

학습 샘플 수에 따른 변화 (Table 3):

```mermaid
xychart-beta
    title "Table 3 학습 샘플 수별 F1 Dice (%)"
    x-axis ["5 samples", "10 samples", "20 samples"]
    y-axis "F1 Dice (%)" 70 --> 100
    bar [79.99, 91.04, 92.00]
```

### 3.2 핵심 수치 표

Table 2 (Compare Experiment Results). PDF 텍스트 레이아웃이 깨져 있어 F0.5 열은 본문 서술("F0.5는 1위보다 1.28% 낮다", "STSNet에 약간 뒤진다")로 교차검증해 배치했다.

| 방법 | F1(Dice) ↑ | IoU ↑ | F2 ↑ | F0.5 ↑ | 비고 |
| --- | --- | --- | --- | --- | --- |
| 3D-Unet (Qamar et al., FGCS 2020) | 82.60% | 76.45% | 80.89% | 79.43% | 영아 뇌 분할용 3D U-Net 변형 |
| TSMDL (Wu et al., TMI 2022) | 85.57% | 73.11% | 71.95% | 88.40% | 원래 **구강스캔(mesh)** 치아 분할 방법 |
| STSNet (Liu et al., TMI 2022) | 88.12% | 83.84% | 80.27% | **91.01%** | 원래 **구강스캔(mesh)** 자기지도 방법 |
| **3D-U-SAM** | **91.04%** | **86.72%** | **93.05%** | 89.73% | F2가 2위 대비 +12.16%p → recall 편향 |

HD95·ASSD 같은 거리 지표는 **보고되지 않았다**.

Table 3 (Sample Size Experiment Results):

| 학습 샘플 수 | F1(Dice) | IoU | F2 | F0.5 |
| --- | --- | --- | --- | --- |
| 5 | 79.99% | 78.64% | 80.03% | 81.10% |
| 10 | 91.04% | 86.72% | 93.05% | 89.73% |
| 20 | 92.00% | 88.09% | 92.96% | 91.45% |

### 3.3 Ablation — 무엇이 효과가 있었나

Table 1 (Ablation Experiment Results):

| 제거·변경한 구성요소 | 성능 변화 (F1 / IoU / F2 / F0.5) | 해석 |
| --- | --- | --- |
| 전체 모델 3DUS | 91.04 / 86.72 / 93.05 / 89.73 | 기준 |
| 3DUS*: 컨볼루션 근사 제거, 슬라이스 단위 처리 | 74.89 / 79.54 / 82.19 / 73.24 (F1 −16.15%p) | 슬라이스 간 관계를 잃으면 가장 크게 떨어진다 → 3D화가 핵심 기여 |
| 3DUS**: 정보 융합(skip) 제거 | 81.51 / 84.95 / 78.29 / 88.56 (F1 −9.53%p) | skip 융합도 중요하지만 3D화보다는 영향이 작다 |

주의: 3DUS*와 3DUS**에서 **IoU가 F1(Dice)보다 높게** 보고된다. 같은 binary 마스크라면 사례별로 IoU ≤ Dice가 항상 성립하므로, IoU가 배경 포함 mIoU이거나 평균 방식이 다를 가능성이 있다. 정의는 **원문 미확인**.

## 4. 방법 핵심

- **입력/출력**: 3D CBCT 볼륨 → 3D binary 치아 마스크. 입력 크기·패치 크기·리샘플링은 **원문 미확인**.
- **백본**: SAM(ViT image encoder) + 3D conv로 바꾼 경량 디코더.
- **핵심 아이디어**:
  1. 2D→3D 컨볼루션 근사: 사전학습 2D 커널을 복제해 고정하고 학습 가능한 3D 커널 g와 합성. 학습 파라미터 104.06M → 15.21M.
  2. 정보 융합 디코더: encoder의 N개 중간 출력을 upsample해 합산하고, 디코더 첫 conv를 fusion layer로 사용.
  3. 슬라이스 분할-병합 방식을 쓰지 않고 3D를 직접 처리.
- **손실 함수**: **원문 미확인** (언급 없음).
- **학습 설정**: RTX 3090 1장, i9-12900K, 메모리 32GB, Python 3.9, PyTorch 1.10.2, seed 0, 배치가 작아 Group Normalization 사용. Epoch·optimizer·augmentation·추론 시간은 **원문 미확인**.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 2D foundation model 가중치를 3D CBCT에 재사용하는 단순한 방법을 제시(학습 파라미터 약 1/7) | **v2·v3가 철회**된 프리프린트이고 정식 게재가 확인되지 않음. 동료 심사를 거친 결과가 아님 |
| RTX 3090 1장으로 학습 가능하다고 명시 | 테스트 10개, 단일 시드(0), 분산·신뢰구간 없음. 5/10/20 샘플 실험도 1회씩 |
| "라벨 5 / 10 / 20개" 샘플 수 실험을 포함해 few-shot 곡선을 제시 | 비교 대상 3개 중 2개(TSMDL, STSNet)는 **구강스캔 mesh용 방법**인데 CBCT 볼륨에 어떻게 적용했는지 설명 없음. nnU-Net 같은 강한 3D 기준선 없음 |
|  | IoU > Dice로 보이는 수치 불일치, 22명 환자 데이터에서 10/10/10 분할 근거 불명확, voxel spacing·입력 크기·loss 미기재 |
|  | binary 치아 분할만. 개별 치아·FDI 번호·악골·IAN 없음. 정성 결과·실패 분석·거리 지표(HD) 없음 |

**재현성**: 코드 ☐ · 가중치 ☐ · 데이터 ☑(CTooth+ 공개, 단 정확한 분할 목록 미공개). 라이선스 해당 없음.

참고: 같은 1저자(Yifu Zhang)의 후속으로 보이는 "SAM-3D-MSF: Parameter-Efficient Adaptation of Segment Anything Model for 3D Tooth CBCT Segmentation"(Zhang, Shen, Li, PAKDD 2026, LNCS, DOI 10.1007/978-981-92-1462-4_42)이 Crossref에 있다. 3D-U-SAM의 개정판인지는 **원문 미확인**(본문 미열람).

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - 코드·가중치가 없어서 모델 자체는 바로 쓸 수 없다.
  - 아이디어 차원에서 "2D foundation 가중치를 고정하고 3D 보정 커널만 학습"하는 방식은 라벨이 적을 때의 후보로 기록해 둘 만하다. 학습 파라미터가 적어 RTX 3090급 1장으로 실험할 수 있다는 점은 우리 GPU 예산과 맞는다.
  - Table 3의 "라벨 5개는 부족, 10–20개에서 포화"라는 곡선은 우리 라벨링 예산 계획의 **가설**로만 쓴다(검증된 결론 아님).
- **주의할 점**:
  - 치아 binary 분할만 다룬다. 로봇 안전 마진에 필요한 **하치조관(IAN)·악골·개별 치아 번호**는 전혀 다루지 않는다. IAN처럼 얇고 긴 구조에 이 방법이 통하는지는 근거가 없다.
  - 거리 지표(HD95, 표면 거리 mm)가 없어 "몇 mm 오차인지" 알 수 없다. 로봇 경로·안전 마진 판단에는 Dice만으로는 부족하다.
  - 철회된 프리프린트이므로 수치를 내부 보고·의사결정 근거로 인용하지 않는다.
  - 데이터가 CTooth+ 단일 출처라 우리 장비(제조사·FOV·해상도)로의 일반화는 알 수 없다.
- **다음 액션**:
  - [ ] few-shot 기준선 먼저 확보: 우리 CBCT 라벨 5 / 10 / 20개로 nnU-Net 3d_fullres를 학습해 Dice·HD95 곡선을 만든다 (3D-U-SAM보다 강한 비교 기준) — 담당자 미정 — 기한 미정
  - [ ] SAM 계열 3D 적응 방법은 코드·가중치가 공개된 것만 후보로 올리고, 위 nnU-Net 곡선과 같은 분할로 비교 — 담당자 미정 — 기한 미정
  - [ ] SAM-3D-MSF(PAKDD 2026) 원문을 확보해 3D-U-SAM 개정판인지, 코드가 공개됐는지 확인 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [ToothNet (Cui et al., CVPR 2019)](../2019/2019_Cui_ToothNet.md) | 선행 연구: CBCT 치아 instance 분할·번호 부여의 첫 딥러닝 방법 |
| [Cui et al. 2022 — Tooth & Alveolar Bone](../2022/2022_Cui_ToothAlveolarBone.md) | 비교 대상: 대규모 데이터로 치아+치조골을 완전 지도학습으로 분할 |
| [STS MICCAI 2023 Challenge (Wang et al.)](../2024/2024_Wang_STSChallenge.md) | 같은 문제의 다른 접근: 라벨 적은 상황을 semi-supervised로 해결, 같은 CTooth 계열 데이터 포함 |
| [ToothSeg (JBHI 2025)](../2025/2025_ToothSeg.md) | 후속 비교 대상: nnU-Net 기반 instance 분할 + FDI 번호, 대규모 데이터 |
| [DentalSegmentator (Dot et al., 2024)](../2024/2024_Dot_DentalSegmentator.md) | 실무 대안: 공개 nnU-Net 모델로 치아·악골·하악관까지 분할 |
| [ToothFairy (Bolelli et al., 2024)](../2024/2024_Bolelli_ToothFairy.md) | 관련 데이터셋: IAN 분할 챌린지. 우리 안전 마진 구조와 직접 관련 |
| [Cipriano et al. 2022 — IAN Label Propagation](../2022/2022_Cipriano_IANLabelPropagation.md) | 라벨 비용 절감의 다른 접근(희소 라벨 → 조밀 라벨 확장), IAN 대상 |
