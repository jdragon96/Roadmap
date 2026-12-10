# [Jaskari 2020] Deep Learning Method for Mandibular Canal Segmentation in Dental Cone Beam Computed Tomography Volumes

> **한 줄 요약**: control point를 이어 3 mm 지름 튜브로 만든 **거친(coarse) 라벨** 637개 CBCT로 3D U-Net류 FCN을 학습해, voxel 단위 정밀 라벨 15개 볼륨에서 하악관(mandibular canal)을 mean curve distance 0.56 mm·ASSD 0.45 mm로 분할했다. 기존 통계 형상 모델(SSM) 방식보다 0.3 mm 이상 정확했다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Joel Jaskari, Jaakko Sahlsten 외 총 10명 · Aalto University(핀란드), Tampere University Hospital 영상의학센터, Planmeca Oy, Alan Turing Institute |
| 학회/저널 · 연도 | Scientific Reports 10, 5842 (2020), 2020-04-03 게재, DOI 10.1038/s41598-020-62321-3 |
| 링크 | [Paper (Nature)](https://www.nature.com/articles/s41598-020-62321-3) · [PMC7125134](https://pmc.ncbi.nlm.nih.gov/articles/PMC7125134/) · arXiv: 없음 · Code: 없음(원문: 일부가 독점 코드라 공개 불가) · Data: 없음(핀란드 법과 GDPR로 공개 불가) |
| 태스크 | 하악관(= 하치조관, IAC) binary 3D segmentation |
| 대상 구조 | 하악관 좌/우 (치아·치조골은 대상 아님) |
| 데이터 | TAYS(Tampere University Hospital) 자체 데이터 · 594명 637 스캔 · 비공개 · Planmeca ProMax 3D 계열 3종 + Soredex Scanora 3Dx · 원본 voxel 0.1–0.6 mm(492개가 0.2 mm, 141개가 0.4 mm) → 0.4 mm isotropic으로 리샘플 · 학습 457 / 검증 52 / 테스트 128(coarse 라벨) + voxel 라벨 테스트 15 |
| 핵심 지표 | voxel 라벨 15개 기준 DSC 0.57(좌)/0.58(우) · MCD 0.61/0.50 mm · ASSD 0.45/0.45 mm · RHD(95% Hausdorff) 1.40/1.38 mm (Table 1) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#CBCT` `#mandibular-canal` `#IAN` `#coarse-label` `#3D-U-Net` `#label-noise` `#ScientificReports2020`

---

## 1. 3줄 요약

1. **문제**: 기존 하악관 분할은 SSM, 경로 추적, fast marching 같은 고전 기법이 주류였다. 이 방식들은 하악골 라벨을 따로 만들어야 했고 오차가 1 mm 안팎으로 컸다. 반면 voxel 단위 3D 라벨은 너무 비싸서 대규모 딥러닝 학습용으로 확보하기 어려웠다.
2. **방법**: 임상에서 쓰는 수준의 거친 라벨을 그대로 학습에 쓴다. 전문가 2명이 Romexis에서 찍은 control point를 spline으로 잇고 지름 3.0 mm 튜브로 부풀린 라벨이다. 이 라벨로 32³ 패치 기반 3D FCN(U-Net 유사, residual 블록)을 soft Dice loss로 학습한다. 출력에서 가장 큰 연결 성분 2개만 남겨 좌우 관으로 쓴다.
3. **결과**: voxel 라벨 테스트 15개에서 평균 MCD 0.56 mm, ASSD 0.45 mm(초록 기준)를 얻었다. 같은 지표로 Abdolali et al.(SSM)의 MCD 0.92/0.82 mm, Kainmueller et al.의 1.2/1.0 mm보다 정확했다. 거친 라벨 자체의 DSC가 0.39/0.49인데 모델은 0.57/0.58을 냈다. 라벨 노이즈보다 나은 출력이 나온 셈이다.

## 2. 그림으로 보는 논문

> PMC 판의 figure 페이지(`/figure/FigN/`)로 링크했다. Nature 판도 같은 번호(`/figures/N`)로 볼 수 있다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력 CBCT<br/>0.1–0.6 mm, 4개 장비"] --> B["전처리<br/>0.4 mm isotropic 선형 리샘플<br/>HU clip -1000~3095 후 0~1 정규화"]
    L["거친 라벨 생성<br/>전문가 control point → spline<br/>→ 지름 3.0 mm 튜브"] --> C
    B --> C["패치 샘플링<br/>32³ 패치, stride 22<br/>관 voxel 없는 패치 제외"]
    C --> D["3D FCN, U-Net 유사<br/>stride-2 conv 다운샘플<br/>transposed conv 업샘플<br/>블록 내부 residual, long skip concat"]
    D --> E["Sigmoid 확률 맵"]
    E --> F["후처리<br/>connected component 분석<br/>가장 큰 2개 성분만 유지"]
    F --> G["좌/우 하악관 마스크"]
```

### 2.2 핵심 Figure 해설

읽는 순서: 네트워크 구조(Fig. 4) → 정성 결과(Fig. 3) → 관을 따라 본 오차(Fig. 1) → Clear/Unclear 분포(Fig. 2). 논문 번호는 Results가 먼저 나오는 Sci. Rep. 형식이라 Fig. 4가 구조도다.

#### Fig. 4: 네트워크 구조도 ([원문 보기](https://pmc.ncbi.nlm.nih.gov/articles/PMC7125134/figure/Fig4/))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 3D FCN의 contracting/expanding 경로 | 블록 높이는 공간 크기, 깊이는 feature map 수이고 짙은 회색 블록은 concatenation이다. 모든 conv는 3×3×3 + BN + ReLU이고 마지막만 1×1×1 + sigmoid다 | max pooling 대신 stride-2 conv를 쓰고 블록 내부에 residual을 둔 U-Net 변형이다. 구조 자체에는 새로운 점이 거의 없다. 논문의 기여는 **거친 라벨 대규모 학습**과 **정밀 평가**에 있다. 층별 채널 수는 그림 안 숫자로만 표기돼 있어 텍스트로는 원문 미확인 |

#### Fig. 3: 정성 결과, 예측 vs 거친 라벨 ([원문 보기](https://pmc.ncbi.nlm.nih.gov/articles/PMC7125134/figure/Fig3/))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 한 스캔에서 모델 예측, 보간된 control point 라벨, 두 마스크의 겹침을 sagittal/coronal/axial 단면과 하안면 MIP로 보여준다 | 예측과 라벨이 겹친 부분과 어긋난 부분을 색으로 구분해 본다 | 3 mm 고정 지름 튜브 라벨과 달리, 예측은 실제 관 굵기와 굴곡을 따라가려는 모양이다. 저자들이 "라벨보다 나은 출력"이라고 주장하는 시각적 근거다 |

#### Fig. 1: 관을 따라 본 curve distance ([원문 보기](https://pmc.ncbi.nlm.nih.gov/articles/PMC7125134/figure/Fig1/)), 이 논문의 핵심 그래프

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 하악공(mandibular foramen)에서 이공(mental foramen)까지 100개 지점의 curve distance 평균, 중앙값, ±SD 밴드. (A) 좌측, (B) 우측 | x축이 관의 위치(양 끝이 두 foramen), y축이 mm 오차다. 밴드가 넓으면 케이스마다 오차가 크게 다르다는 뜻이다 | 관의 중간 구간에서는 오차가 약 **0.5 mm로 안정적**이다(저자: 관 길이의 약 90%). **양 끝 foramen 근처에서 오차가 급증하고 요동친다.** 저자들은 하악공 쪽은 치아가 없어 임플란트에 덜 중요하다고 했지만, 이공 쪽은 소구치 임플란트 위치와 겹친다 |

#### Fig. 2: Clear / Unclear / Primary 세트 boxplot ([원문 보기](https://pmc.ncbi.nlm.nih.gov/articles/PMC7125134/figure/Fig2/))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 거친 라벨 테스트 128개를 전문가가 Clear(좌 86, 우 86)와 Unclear(좌 42, 우 38)로 나눈 세트, 그리고 voxel 라벨 15개 세트의 지표별 Tukey boxplot | 주황선은 중앙값, 초록 삼각형은 평균이다. x축 라벨에 outlier 비율이 붙어 있다 | Unclear 세트에서 DSC, precision, recall이 Clear보다 약 0.10–0.15 낮고 분산도 크다. 거리 지표의 평균은 일부 크게 실패한 관 때문에 부풀었다. 중앙값 차이는 작다. "대부분 괜찮지만 가끔 크게 틀린다"는 꼬리 위험이 있다는 뜻이다 |

**실패 사례**
- **foramen 근처**: 두 끝점 부근에서 오차가 크고 불안정하다(Fig. 1). 원문 표현은 "prediction accuracy decreases rapidly".
- **Unclear 케이스**: 골다공증 8, 병변 3, 어려운 해부 4, 어려운 골구조 49, 양측 시상분할 골절단술 후 9, 금속 아티팩트 4, 움직임 아티팩트 11개 관이 포함된다. 저자들은 "few of the more difficult cases"에서 성능이 나빴다고 썼다(세부는 Supplementary Table S1).
- **후처리 없는 raw 출력**: false positive가 다량 나온다. 저자들은 관 근처에서만 패치를 뽑는 샘플링 탓으로 본다. 후속 연구인 Cipriano 2022가 이 문제를 weighted grid sampling으로 해결했다.
- **0.4 mm 스캔**: Table 1에서 좌측 DSC가 가장 낮은 세 스캔(#12, #14, #15, DSC 0.46–0.47)은 모두 0.4 mm 스캔이다. 저자들이 따로 분석하지는 않았고, 표를 읽은 리뷰어의 관찰이다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Table 2의 mean curve distance(MCD, mm, 낮을수록 좋음)를 선행 연구와 비교했다. 단, 세 방법은 서로 **다른 데이터셋**에서 측정됐다.

```mermaid
xychart-beta
    title "Mean curve distance by method (mm, lower is better)"
    x-axis ["Kainmueller L", "Kainmueller R", "Abdolali L", "Abdolali R", "Jaskari L", "Jaskari R"]
    y-axis "MCD (mm)" 0 --> 1.4
    bar [1.2, 1.0, 0.92, 0.82, 0.61, 0.50]
```

아래는 voxel 정밀 라벨 대비 DSC다(Discussion 수치). 거친 라벨로 학습한 모델이 그 라벨 자체보다 정밀 라벨에 더 가깝다.

```mermaid
xychart-beta
    title "DSC vs voxel-level GT: coarse label vs model"
    x-axis ["Coarse label L", "Coarse label R", "Model L", "Model R"]
    y-axis "DSC" 0 --> 0.7
    bar [0.39, 0.49, 0.57, 0.58]
```

### 3.2 핵심 수치 표

voxel 라벨 15개 볼륨 기준(Table 1 평균±SD, Table 2 비교):

| 방법 | Dice ↑ | HD95 (mm) ↓ | 기타 지표 | 비고 |
| --- | --- | --- | --- | --- |
| Kainmueller et al. (SSM + Dijkstra) | 원문 미기재 | 원문 미기재 | MCD 1.2±0.9 / 1.0±0.6 mm (좌/우) | 다른 데이터셋 |
| Abdolali et al. (조건부 SSM + fast marching) | 원문 미기재 | 원문 미기재 | MCD 0.92±0.15 / 0.82±0.25, ASSD 0.79±0.22 / 0.84±0.18 mm | 다른 데이터셋 |
| 거친 라벨 자체 (3 mm 튜브) | 0.39 / 0.49 | 원문 미기재 | - | 라벨 노이즈 수준의 참고값 |
| **Proposed (Jaskari)** | **0.57±0.08 / 0.58±0.09** | **RHD 1.40±0.63 / 1.38±0.47** | MCD 0.61±0.16 / 0.50±0.19, ASSD 0.45±0.12 / 0.45±0.11 mm | 15개 중 12개 0.2 mm, 3개 0.4 mm |

> DSC 0.57이 낮아 보이는 이유: 관은 지름 수 mm의 가는 튜브라서, 표면이 1 voxel(0.4 mm)만 어긋나도 Dice가 크게 깎인다. 이 논문은 그래서 거리 지표(MCD, ASSD, RHD)를 주 지표로 쓴다. 후속 ToothFairy 계열은 Dice와 HD95를 쓰므로 수치를 직접 비교하면 안 된다.

### 3.3 Ablation: 무엇이 효과가 있었나

정식 ablation 실험은 **없다**. 대신 아래 분석으로 설계 근거를 댄다.

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| 후처리(가장 큰 2개 성분 유지) 제거 | 수치는 원문 미보고. "large quantities of false positives" | 관 근처 패치만 학습한 결과 배경 패치를 처음 보고 오탐한다. 후처리는 사실상 필수 구성요소다 |
| 테스트 세트 난이도: Clear → Unclear | DSC, precision, recall 약 0.10–0.15 하락 | 병변, 수술 이력, 아티팩트가 있는 관에서 견고성이 떨어진다 |
| 라벨 품질: 거친 라벨 vs 모델 출력 | DSC 0.39/0.49 → 0.57/0.58 | 대량의 노이즈 라벨에서도 평균적인 관 형상을 학습할 수 있다. 다만 상한은 라벨 품질에 묶인다(후속 Cipriano 2022가 dense 라벨로 Dice 0.75 이상을 보임) |

## 4. 방법 핵심

- **입력/출력**: 0.4 mm로 리샘플한 볼륨을 32³ 패치로 잘라 넣는다(stride 22). 출력은 sigmoid 확률 맵이다. 추론 시 패치 합성 방식은 원문에 상세 기술이 없다(원문 미확인).
- **백본**: U-Net 유사 3D FCN. stride-2 conv와 transposed conv, 블록 내부 residual, long skip concat, BN + ReLU로 구성된다.
- **핵심 아이디어**:
  1. 임상 워크플로에서 이미 생산되는 **control point 기반 거친 라벨**을 대규모(457 학습 스캔)로 그대로 학습에 쓴다.
  2. 평가는 별도로 만든 **voxel 단위 정밀 라벨 15개**(Mimics inPrint 3.0)와 Clear/Unclear로 나눈 128개 세트로 이원화했다.
  3. 관을 따라 오차를 재는 위치별 MCD 분석(Fig. 1)을 넣었다.
- **손실 함수**: soft Dice loss(클래스 불균형 대응).
- **학습 설정**: Adam(lr 1e-4, β1 0.9, β2 0.999), batch 24, 400 epoch. augmentation은 모든 축 random flip뿐이다. GPU와 학습·추론 시간은 원문 미기재.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 637 스캔, 4개 장비라는 당시 기준 대규모 다장비 데이터로 학습했다 | 데이터와 코드가 모두 비공개라 재현할 수 없다(후속 연구들이 이 점을 반복해서 지적한다) |
| 위치별 오차 분석(Fig. 1)으로 "어디서 틀리는가"를 보여 준다. 안전 마진 설계에 바로 쓸 수 있는 형식이다 | 정밀 라벨 테스트가 15개뿐이고, 그중 이상 소견 없는 "관이 잘 보이는" 스캔만 골랐다. 어려운 케이스의 정밀 평가가 없다 |
| 거친 라벨로도 라벨보다 나은 출력을 낸다는 실증으로, 저비용 라벨 전략의 근거가 된다 | 3 mm 고정 지름 튜브 라벨이라 관 굵기 변화를 학습할 수 없다. Dice 상한이 낮다 |
| 거리 기반 지표 3종(MCD, ASSD, RHD)을 함께 보고한다 | 정식 ablation이 없고, 후처리 의존적이다(end-to-end가 아님) |
| | 관찰자 간 변동(inter-observer)을 보고하지 않아 모델 오차가 사람 수준인지 판단할 수 없다 |

**재현성**: 코드 ☐(일부 독점, 미공개) · 가중치 ☐ · 데이터 ☐(TAYS 소유, 핀란드 법·GDPR로 비공개). 논문 자체는 CC BY 4.0. 저자들은 Methods만으로 재현 가능하다고 했지만, Cipriano 2022가 직접 재구현해 자기 데이터에서 Dice 0.56(본 논문 0.57)을 재현했다.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**
  - **평가 방법**: 관 중심선을 따라 100개 지점에서 오차를 재는 위치별 curve distance(Fig. 1)는 로봇 안전 마진 검증에 그대로 가져올 만하다. 평균 Dice 하나로는 "이공 근처에서 2 mm 틀리는" 위험이 보이지 않는다. 드릴 경로와 가까운 구간의 오차 분포를 따로 보고해야 한다.
  - **라벨 전략**: 우리가 정밀 3D 라벨을 많이 만들 수 없다면, 임상 소프트웨어에서 나오는 control point와 panoramic 기반 관 라벨을 대량으로 모아 1차 학습에 쓰는 것이 유효하다는 근거가 된다. 정밀 라벨은 평가용 소수로 따로 확보한다.
  - 모델, 데이터, 코드는 쓸 수 있는 것이 **없다**(모두 비공개).
- **주의할 점**
  - 정밀 평가가 관이 잘 보이는 정상 15 케이스뿐이다. 우리 로봇이 다룰 임플란트 환자(결손치, 골흡수, 기존 보철물이나 금속 아티팩트)는 오히려 Unclear 세트에 가깝다. 이 논문의 0.5 mm 수치를 우리 환자군에 기대하면 안 된다.
  - foramen 근처 오차 급증은 임상적으로 중요하다. 이공(mental foramen) 부근은 소구치 부위 임플란트 식립 위치와 겹치므로, 이 구간을 별도 안전 영역으로 다뤄야 한다(예: 모델 출력에 추가 마진을 붙이거나 술자 확인을 필수로).
  - 학습 데이터가 Planmeca와 Soredex 장비, 0.4 mm 리샘플 기준이다. 우리 장비(제조사, FOV, voxel 크기)와의 도메인 갭은 따로 검증해야 한다.
  - Dice 0.57 같은 수치를 ToothFairy 계열 Dice(0.75–0.8)와 나란히 비교하면 안 된다. 라벨 정의(3 mm 튜브 vs 실제 관 경계)와 테스트 세트가 다르다.
- **다음 액션**
  - [ ] 우리 IAC 평가 스크립트에 "중심선 위치별 curve distance + foramen 구간 분리 보고"를 추가한다 (Jaskari Fig. 1 방식) · 담당: TBD · 기한: TBD
  - [ ] 사내 CBCT 중 임상 소프트웨어 관 라벨(control point, spline)이 남아 있는 케이스 수를 조사해 거친 라벨 대량 학습이 가능한지 판단한다 · 담당: TBD · 기한: TBD
  - [ ] 정밀 voxel 라벨 평가 세트를 만들 때 Clear/Unclear(아티팩트, 결손치, 골흡수)를 명시적으로 나눠 구성한다 · 담당: TBD · 기한: TBD

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Cipriano 2022: IAN Deep Label Propagation](../2022/2022_Cipriano_IANLabelPropagation.md) | 후속·비교 대상. 본 논문을 재구현(Dice 0.56)해 baseline으로 삼고, "Circle Expansion" 라벨의 한계를 dense 라벨과 deep label expansion으로 극복했다(Dice 0.79) |
| [Bolelli 2024/2025: ToothFairy Challenge](../2024/2024_Bolelli_ToothFairy.md) | 후속 벤치마크. 공개 데이터와 외부 기관 테스트 세트로 IAC 분할을 표준화했다. Table I에서 본 논문 데이터(457/52/128)를 비공개 데이터셋으로 정리한다 |
| [Bolelli 2025: ToothFairy2](../2025/2025_Bolelli_ToothFairy2.md) | IAC를 포함한 다구조(치아, 상·하악골 등) 분할로 확장된 후속 데이터셋 |
| [Cui 2022: Tooth & Alveolar Bone](../2022/2022_Cui_ToothAlveolarBone.md) | 같은 CBCT 해부 인식 축의 치아·치조골 분할. 하악관과 결합하면 안전 영역을 정의할 수 있다 |
| [Dot 2024: DentalSegmentator](../2024/2024_Dot_DentalSegmentator.md) | nnU-Net 기반 다구조 CBCT 분할. IAC 포함 여부와 성능을 비교할 대상 |
