# [Shaheen 2021] A novel deep learning system for multi-class tooth segmentation and classification on cone beam computed tomography. A validation study

> **한 줄 요약**: 3D U-Net 3개를 직렬로 연결한 coarse-to-fine 파이프라인(전체 치아 검출 → 32개 치아 번호별 분할 → 치아별 고해상도 재분할)으로 CBCT에서 치아 분할과 FDI 번호 부여를 한 번에 자동화했다. 11개 테스트 스캔(332개 치아) 기준 DSC 0.90, 95% HD 0.56 mm, 번호 정확도 96.6%를 얻었고, 처리 시간은 전문가보다 1800배 이상 빨랐다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Eman Shaheen 외 6명 · KU Leuven OMFS IMPATH Research Group / University Hospitals Leuven, Relu BV(벨기에 스타트업), Univ. of Brasília, Sattam Bin Abdulaziz Univ., Karolinska Institutet |
| 학회/저널 · 연도 | Journal of Dentistry 115 (2021) 103865 · 2021-10-26 온라인 게재 |
| 링크 | [Paper (DOI)](https://doi.org/10.1016/j.jdent.2021.103865) · [PDF (저자 그룹 홈페이지 게시본)](https://omfsimpath.be/onewebmedia/Shaheen_A%20novel%20deep%20learning%20system%20for%20multi-class%20tooth%20segmentation%20and%20classification%20on%20cone%20beam%20computed%20tomography.%20A%20validation%20study.pdf) · [PubMed 34710545](https://pubmed.ncbi.nlm.nih.gov/34710545/) · arXiv: 없음 · Code: 없음 · Data: 없음 · 서비스: [Virtual Patient Creator (Relu, 상용 클라우드, 가입 필요)](https://creator.relu.eu/) |
| 태스크 | 치아 multi-class(32개 번호) semantic segmentation = 사실상 치아 instance segmentation + 번호 부여(classification) |
| 대상 구조 | 치아 32개 클래스 + 배경. 치조골·상하악골·하치조관(IAN)은 대상 아님 |
| 데이터 | 자체 병원 DB CBCT 186개 · 학습 140(치아 400개) / 검증 35(치아 100개) / 테스트 11(치아 332개) · 비공개 · 장비 2종: 3D Accuitomo 170(90 kV, voxel 0.25 mm 등방) · NewTom VGi evo(110 kV, voxel 0.2 mm 등방), FOV 여러 종류 |
| 핵심 지표 | 분할: IoU 0.82±0.05 · DSC 0.90±0.03 · Precision 0.98±0.02 · Recall 0.83±0.05 · 95% HD 0.56±0.38 mm (Table 1) / 번호: Accuracy 96.6% · Recall 98.5% · Precision 97.9% / 시간 13.7±1.2 s vs 전문가 25,353.6±4284 s |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#CBCT` `#tooth-segmentation` `#tooth-numbering` `#3D-U-Net` `#coarse-to-fine` `#KU-Leuven` `#Relu` `#Journal-of-Dentistry`

---

## 1. 3줄 요약

1. **문제** — 기존 CBCT 치아 분할은 반자동이거나 한 번에 치아 하나씩만 분할했고, 학습 데이터도 장비 하나·스캔 20~30개 수준이었으며, 처리 시간을 보고하지 않는 경우가 많았다. 임상의 기준의 "성공"(치아 전체를 정확히 분할, 올바른 번호 부여, 빠른 처리)을 모두 만족하는 시스템이 없었다.
2. **방법** — 전체 CBCT를 한 번에 넣기에는 너무 크므로 3D U-Net 3단계로 나눈다. (1) 96×128×128로 줄인 영상에서 모든 치아를 1개 클래스로 찾고, (2) 치열 영역만 잘라 0.7 mm로 리샘플한 뒤 33 클래스(치아 32개 + 배경)로 분할해 번호를 붙이며, (3) 치아마다 bounding box를 원해상도로 잘라 binary로 다시 분할한다. 박스가 겹치는 voxel은 sigmoid confidence가 높은 쪽 라벨을 준다.
3. **결과** — 테스트 11 스캔·332개 치아에서 DSC 0.90, 95% HD 0.56 mm, 번호 정확도 96.6%. 스캔 1개 전체 치아를 13.7초에 처리했다(전문가 약 7시간).

## 2. 그림으로 보는 논문

> ScienceDirect 본문은 봇 차단으로 열리지 않아, 저자 그룹(OMFS IMPATH) 홈페이지에 게시된 출판본 PDF를 읽었다. Figure 링크는 이 PDF의 페이지(`#page=N`)로 걸었다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력 CBCT<br/>Accuitomo 170: 0.25 mm<br/>NewTom VGi evo: 0.2 mm"] --> B["Step 1: 96x128x128로 다운샘플<br/>3D U-Net, 전체 치아 1개 클래스<br/>BCE loss"]
    B --> C["Binary 마스크로 치열 영역 crop<br/>0.7 mm 등방 리샘플"]
    C --> D["Step 2: 3D U-Net<br/>33 클래스 = 치아 32 + 배경<br/>CE loss, 여기서 번호 결정"]
    D --> E["치아별 bounding box<br/>ROI proposal"]
    E --> F["Step 3: 치아별 원해상도 crop<br/>3D U-Net binary 분할<br/>BCE loss"]
    F --> G["Binarization<br/>최대 연결요소 선택"]
    G --> H["Global label map에 삽입<br/>박스 겹침은 sigmoid confidence로 결정"]
    H --> I["치아별 마스크 + 번호<br/>STL export"]
```

### 2.2 핵심 Figure 해설

#### Fig. 1 — Step 2·3 파이프라인 ([원문 보기, PDF p.3](https://omfsimpath.be/onewebmedia/Shaheen_A%20novel%20deep%20learning%20system%20for%20multi-class%20tooth%20segmentation%20and%20classification%20on%20cone%20beam%20computed%20tomography.%20A%20validation%20study.pdf#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| axial slice 기준으로 Down sampling → Rough segmentation(치아마다 다른 색) → ROI proposal(치아별 빨간 박스) → Cropping → Fine segmentation → Binarization → Largest connected component selection → 원 영상에 다시 삽입 | 위 줄은 왼쪽에서 오른쪽, 오른쪽 열은 위에서 아래, 아래 줄은 오른쪽에서 왼쪽으로 진행하는 U자 흐름. 빨간 테두리 스택은 "치아 개수만큼 반복"을 뜻한다 | 번호(클래스)는 저해상도 Step 2에서 정해지고, 경계 정밀도는 Step 3 치아별 crop에서 나온다. 번호 정확도와 경계 정확도를 다른 네트워크가 맡는 분업 구조다. Step 1(전체 다운샘플 binary)은 Fig. 1에 그려져 있지 않고 본문 2.2절에만 설명된다 |

#### Fig. 2 — 번호 부여 평가 방식 ([원문 보기, PDF p.4](https://omfsimpath.be/onewebmedia/Shaheen_A%20novel%20deep%20learning%20system%20for%20multi-class%20tooth%20segmentation%20and%20classification%20on%20cone%20beam%20computed%20tomography.%20A%20validation%20study.pdf#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 치아 클래스별로 GT의 존재 여부(Present / Not present)와 AI 분할 여부(Segmented / Not segmented)를 교차해 TP·FN·FP·TN을 정하는 결정 트리 | GT에 있고 AI도 분할했어도 IoU가 50%를 넘어야 TP, 아니면 FN. GT에 없는데 AI가 분할하면 FP | 번호 정확도 96.6%는 "IoU > 50%로 맞는 번호 자리에 분할된 치아" 기준이다. 경계 품질이 아니라 검출+번호 성능을 보는 지표다 |

#### Fig. 3 — 정성 결과(Qualitative) ([원문 보기, PDF p.5](https://omfsimpath.be/onewebmedia/Shaheen_A%20novel%20deep%20learning%20system%20for%20multi-class%20tooth%20segmentation%20and%20classification%20on%20cone%20beam%20computed%20tomography.%20A%20validation%20study.pdf#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 검증 세트 예시 1건: a. GT(빨강), b. AI 분할(회색), c. 두 결과 겹침 | c에서 빨강과 회색이 어긋나는 곳이 오차 | 테스트 세트가 아니라 **검증 세트** 예시라는 점에 주의. 전체 치열 수준에서는 GT와 거의 겹친다 |

#### Fig. 4 — 치아 그룹별 IoU 박스플롯 ([원문 보기, PDF p.6](https://omfsimpath.be/onewebmedia/Shaheen_A%20novel%20deep%20learning%20system%20for%20multi-class%20tooth%20segmentation%20and%20classification%20on%20cone%20beam%20computed%20tomography.%20A%20validation%20study.pdf#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 절치·견치·소구치·대구치별 IoU 분포 | y축은 IoU(0.2~1.0). 상자는 사분위, 별표와 삼각형은 이상치 | 중앙값은 0.8대로 비슷하지만, 소구치에 IoU 0.26·0.35 근처의 큰 이상치가 2개 있다. 평균만 보면 숨는 "치아 하나가 크게 틀리는" 사례가 있다는 뜻이다 |

**실패 사례** — Fig. 5 ([원문 보기, PDF p.6](https://omfsimpath.be/onewebmedia/Shaheen_A%20novel%20deep%20learning%20system%20for%20multi-class%20tooth%20segmentation%20and%20classification%20on%20cone%20beam%20computed%20tomography.%20A%20validation%20study.pdf#page=6)): 수정이 조금 필요한 사례 4개를 AI(회색)와 GT(빨강) 겹침으로 보여준다. (a) 과분할(overestimation), (b) 과소분할(underestimation), (c)(d) 뿌리 형태 변형(deformed root). 원인 분석은 원문에 없다. 다만 Table 1의 Precision 0.98 대비 Recall 0.83은 전반적으로 **덜 칠하는(과소분할) 경향**을 뜻하고, 주로 치근 경계에서 생긴다고 보는 게 자연스럽다(리뷰어 해석). 금속 아티팩트(임플란트·브라켓), 움직임 아티팩트, 부분 무치악 스캔은 처음부터 데이터에서 **제외**되었으므로 이 조건의 실패는 평가되지 않았다.

## 3. 그래프·표로 보는 결과

> 이 논문에는 다른 방법과의 정량 비교 실험이 없다(Discussion에서 지표가 달라 직접 비교가 어렵다고 언급). 그래서 Table 1(전체 분할 지표)과 Table 2(치아 그룹별 IoU)를 다시 그렸다.

### 3.1 주요 결과 차트 (다시 그리기)

```mermaid
xychart-beta
    title "Table 1 - 분할 지표 (테스트 11 스캔, 332 치아)"
    x-axis ["IoU", "Precision", "Recall", "DSC"]
    y-axis "Score" 0.7 --> 1.0
    bar [0.82, 0.98, 0.83, 0.90]
```

```mermaid
xychart-beta
    title "Table 2 - 치아 그룹별 평균 IoU"
    x-axis ["Incisor n=87", "Canine n=43", "Premolar n=86", "Molar n=116"]
    y-axis "Mean IoU" 0.75 --> 0.85
    bar [0.80, 0.83, 0.81, 0.82]
```

### 3.2 핵심 수치 표

| 방법 | Dice ↑ | HD95 (mm) ↓ | 기타 지표 | 비고 |
| --- | --- | --- | --- | --- |
| 전문가 수동 분할 | (GT) | (GT) | 시간 25,353.6±4284 s (약 7±1.2 h) | DICOM 열기부터 STL 생성까지 |
| **Proposed (3단계 3D U-Net)** | 0.90±0.03 | 0.56±0.38 | IoU 0.82±0.05 · Precision 0.98±0.02 · Recall 0.83±0.05 · 시간 13.7±1.2 s | Table 1, 테스트 11 스캔 / 332 치아 |
| **Proposed — 번호 부여** | – | – | Accuracy 96.6% · Recall 98.5% · Precision 97.9% | 33 클래스(32 치아 + 배경), IoU > 50% 기준 |

치아 그룹별 IoU (Table 2, Kruskal-Wallis + Bonferroni):

| 그룹 | 치아 수 | Mean IoU ± SD | 유의차 |
| --- | --- | --- | --- |
| Incisor | 87 | 0.80±0.05 | 다른 모든 그룹보다 유의하게 낮음 (vs Canine p=0.003, vs Premolar p=0.019, vs Molar p=0.003) |
| Canine | 43 | 0.83±0.05 | 최고 |
| Premolar | 86 | 0.81±0.09 | Canine·Molar와 차이 없음 |
| Molar | 116 | 0.82±0.04 | Canine·Premolar와 차이 없음 |

### 3.3 Ablation — 무엇이 효과가 있었나

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| (원문에 ablation 실험 없음) | – | 3단계 구조, 박스 겹침 처리, 최대 연결요소 선택 각각의 기여도는 검증되지 않았다 |

## 4. 방법 핵심

- **입력/출력**: 입력은 전체 CBCT 볼륨(FOV는 전체 두개부터 하악 치열 일부까지 다양). Step 1은 고정 크기 96×128×128, Step 2는 치열 crop을 0.7 mm 등방으로 리샘플, Step 3은 치아별 bounding box를 원해상도로 crop. 출력은 치아 32개 번호별 label map(→ STL export).
- **백본**: 세 단계 모두 같은 구조의 3D U-Net. encoder 4블록 + decoder 3블록, 블록마다 conv 2개 + ReLU + group normalization(group당 feature map 8개). 첫 encoder 출력 64채널, encoder마다 2배. 3×3×3 conv(stride 1, dilation 1), 2×2×2 max pooling.
- **핵심 아이디어**:
  1. 큰 볼륨 문제를 해상도별 3단계로 쪼갬. 저해상도에서 위치와 번호를 정하고, 고해상도 crop에서 경계를 다듬는다.
  2. Step 1의 binary 치아 검출로 FOV 다양성(전두부 ~ 부분 치열)을 흡수한다.
  3. 치아별 axis-aligned 박스가 겹치는 문제를 voxel 단위 sigmoid confidence 비교로 해결한다.
- **손실 함수**: Step 1·3은 Binary Cross Entropy, Step 2는 Cross Entropy.
- **학습 설정**: Adam, 초기 학습률 1e-4에서 단계적으로 1e-7까지 감소. Augmentation은 random rotation, scaling, elastic deformation, cropping. 학습 GT는 스캔당 무작위로 고른 일부 치아만 개별 분할했다(학습 140 스캔에 치아 400개, 32 클래스 모두 포함). 테스트 GT만 스캔당 모든 치아를 분할했다. GPU·epoch 수는 원문에 없다. 추론 13.7±1.2 s/스캔(DICOM 업로드 제외).
- **GT 생성**: 저자 그룹이 앞서 검증한 AI 도구(Lahoud et al. 2021, J Endod)로 치아별 crop 후 3D 윤곽을 자동 제안받고, 전문가 1명이 수동 보정한 뒤 다른 전문가 1명이 확인했다.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 분할과 FDI 번호 부여를 한 시스템에서 끝내고, 전체 치열을 13.7초에 처리한다. 처리 시간을 명시적으로 측정했다 | 테스트 세트가 11 스캔(332 치아)으로 매우 작다. 외부 기관·장비 테스트가 없다 |
| 장비 2종(Accuitomo 170, NewTom VGi evo), 여러 FOV·voxel 크기를 섞어 학습했다 | 금속 아티팩트(임플란트·브라켓), 움직임 아티팩트, **부분 무치악**을 제외했다. 실제 임플란트·수술 환자군과 정반대다 |
| IoU·DSC·Precision·Recall·HD95·시간을 모두 보고하고, 치아 그룹별 통계 검정까지 했다 | Recall 0.83으로 과소분할 경향. DSC 0.90은 같은 해 Wang et al.(치아 전체 1클래스 DSC 0.945, 30 스캔 교차검증)이나 Cui et al. 2022가 보고한 외부 DSC 93.8%(DentalSegmentator 논문에서 인용한 값)보다 낮다. 데이터셋과 태스크가 달라 직접 비교는 어렵다 |
| 네트워크 구조·loss·optimizer가 재구현 가능한 수준으로 적혀 있다 | 코드·가중치·데이터가 모두 비공개다. 모델은 상용 클라우드(Virtual Patient Creator)로만 쓸 수 있다. 공저자 3명이 Relu 소속이지만 이해상충은 "없음"으로 신고했다 |
| — | GT를 저자 그룹의 기존 AI 도구로 만든 뒤 보정했으므로, 같은 계열 모델에 유리한 편향이 있을 수 있다. ablation과 baseline 비교가 없다 |

**재현성**: 코드 ☐ · 가중치 ☐ · 데이터 ☐ — 모두 비공개. 모델은 Relu의 상용 클라우드 플랫폼 Virtual Patient Creator(가입 필요)로만 쓸 수 있다. 라이선스 정보 없음. 논문 본문(Elsevier)도 구독 기반이고, 저자 그룹 홈페이지에 PDF가 게시되어 있다.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - 모델·데이터·코드는 가져다 쓸 수 없다. 남는 것은 **설계 패턴**이다. "저해상도 전체 검출 → 관심 영역 crop → 객체별 고해상도 crop 재분할 → confidence 기반 병합"은 로봇 수술 계획에서 필요한 구조물(치아 개별, 수술 부위 치조골)에 그대로 적용할 수 있다. 특히 **추론 시간을 줄이면서 경계 해상도를 지키는** 방법이라 실시간에 가까운 처리가 필요할 때 참고할 만하다.
  - 평가 프로토콜: Fig. 2의 "IoU > 50%면 TP" 번호 평가와 그룹별(절치·견치·소구치·대구치) 통계 검정은 우리 내부 벤치마크 리포트 형식으로 바로 쓸 수 있다.
  - 상용 대안 확인: Relu Virtual Patient Creator는 임상 데이터 비교용 외부 baseline이 될 수 있다. 단, 클라우드 업로드라 환자 데이터 반출·규제 검토가 먼저 필요하다.
- **주의할 점**:
  - **과소분할 경향(Recall 0.83)은 로봇 안전에 직접 영향을 준다.** 치근을 실제보다 작게 분할하면 드릴 경로와 인접 치근 사이의 안전거리를 과대평가하게 된다. 우리 시스템에서는 Recall(또는 FN 거리 분포)을 Dice보다 우선하는 지표로 봐야 한다.
  - HD95 0.56 mm는 평균일 뿐이다(SD 0.38). Fig. 4처럼 IoU 0.3대로 틀리는 치아가 섞여 있다. 안전 판단은 평균이 아니라 최악의 경우(최대 HD, 치아별 하위 분위) 기준이어야 한다.
  - 임플란트·브라켓·부분 무치악 제외 → 치과 로봇의 주 대상(결손 부위 임플란트 식립)과 도메인이 다르다. voxel 0.2~0.25 mm, 장비 2종으로 한정된 점도 같다.
  - 치조골·하치조관은 대상이 아니므로 이 논문만으로는 안전 마진 계산이 불가능하다. 뼈·신경관 모델([DentalSegmentator](../2024/2024_Dot_DentalSegmentator.md) 등)과 결합해야 한다.
- **다음 액션**:
  - [ ] 우리 CBCT 평가 리포트에 치아별 Recall·HD95·최대 HD와 그룹별 분포(박스플롯)를 표준 항목으로 넣기 — 담당 미정 — 기한 미정
  - [ ] 3단계 coarse-to-fine 구조를 nnU-Net cascade나 공개 instance 모델과 비교하는 실험 설계 시 이 논문 수치(DSC 0.90, HD95 0.56 mm)를 참고선으로 기록 — 담당 미정 — 기한 미정
  - [ ] Relu Virtual Patient Creator 사용 조건(데이터 반출, 라이선스, 상업 이용) 확인 여부 결정 — 담당 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Cui et al. 2019, ToothNet](../2019/2019_Cui_ToothNet.md) | 선행 연구 — 3D Mask R-CNN 기반 치아 instance 분할 + 번호. 본 논문은 Discussion에서 "특수 소프트웨어와 고사양 하드웨어가 필요하다"고 비교 |
| [Wang et al. 2021, Multiclass CBCT for Orthodontics](./2021_Wang_MulticlassOrthodontics.md) | 동시기 비교 대상 — 같은 해 jaw/teeth 3-class 분할(30 스캔). 본 논문이 "multiclass CBCT 분할의 예비 연구"로 인용 |
| [Cui et al. 2022, Tooth & Alveolar Bone (Nat Commun)](../2022/2022_Cui_ToothAlveolarBone.md) | 후속 연구 — 대규모 다기관 데이터로 치아 instance + 치조골을 확장 |
| [Dot et al. 2024, DentalSegmentator](../2024/2024_Dot_DentalSegmentator.md) | 후속·보완 — 뼈·하악관까지 포함하는 공개 모델이지만 치아 번호 부여는 하지 않음. 본 논문을 개별 치아 라벨링 사례로 인용 |
| [Bolelli et al. 2025, ToothFairy2](../2025/2025_Bolelli_ToothFairy2.md) | 후속 — 공개 CBCT 데이터셋/벤치마크. 본 논문의 비공개 데이터 한계를 비교할 때 참고 |
| [ToothSeg 2025](../2025/2025_ToothSeg.md) | 후속 — 치아 분할 후속 연구. 번호 부여 성능 비교 시 참고 |
