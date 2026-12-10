# [DentalSegmentator] DentalSegmentator: Robust open source deep learning-based CT and CBCT image segmentation

> **한 줄 요약**: nnU-Net을 수정 없이 470개 CT/CBCT로 학습해 상악·하악·상악 치아·하악 치아·하악관 5개 구조를 자동 분할하는 공개 모델과 3D Slicer 확장을 내놓았다. 7개 기관, 6개 CBCT 기종으로 구성된 테스트 256개 스캔에서 전체 DSC 92.2%(내부) / 94.2%(외부), NSD 98.2% / 98.4%를 기록했다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Gauthier Dot 외 11명 · Arts et Métiers Institute of Technology(Institut de Biomécanique Humaine Georges Charpak), Université Paris Cité, AP-HP Pitié-Salpêtrière, Materialise France, Nice 대학병원, King George's Medical University(인도), Poznan 의대(폴란드) 등 |
| 학회/저널 · 연도 | Journal of Dentistry 147 (2024) 105130 (2024-06-13 온라인) · 프리프린트 medRxiv 2024-03-18 (v1 제목: "DentalSegmentator: robust deep learning-based CBCT image segmentation") |
| 링크 | [Paper (DOI, 출판본 CC BY)](https://doi.org/10.1016/j.jdent.2024.105130) · [medRxiv v1](https://www.medrxiv.org/content/10.1101/2024.03.18.24304458v1) · [PubMed 38878813](https://pubmed.ncbi.nlm.nih.gov/38878813/) · [Code: SlicerDentalSegmentator (Apache-2.0)](https://github.com/gaudot/SlicerDentalSegmentator) · [Weights: Zenodo 10829675 (CC BY 4.0)](https://zenodo.org/records/10829675) · Data: 없음(비공개) |
| 태스크 | 5-class 3D semantic segmentation (CT와 CBCT 겸용) |
| 대상 구조 | 상악/상부 두개골(maxilla & upper skull), 하악(mandible), 상악 치아 전체, 하악 치아 전체, 양측 하악관(mandibular canal = IAN canal). 개별 치아 번호는 없음 |
| 데이터 | 내부: 프랑스 악교정 수술 환자 603명(CT 453 + CBCT 150) → 학습/검증 470(CT 374 + CBCT 96), 내부 테스트 133(CT 79 + CBCT 54). 외부 테스트: 인도 민간 5개 기관 CBCT 123개. 모두 비공개. 내부는 전체 두부 FOV, median voxel 0.43×0.43×0.31 mm. 외부는 국소~전체 FOV, median voxel 0.16 mm |
| 핵심 지표 | 내부(n=133) DSC 92.2±6.3% · NSD 98.2±2.2% / 외부(n=123) DSC 94.2±7.4% · NSD 98.4±3.6% (NSD tolerance 1 mm). 하악관 DSC 81.4%(내부) / 87.0%(외부) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#CBCT` `#CT` `#nnU-Net` `#open-source` `#3D-Slicer` `#mandibular-canal` `#external-validation` `#pretrained-model`

---

## 1. 3줄 요약

1. **문제** — CBCT 분할 DL 연구는 많지만 대부분 교차검증이나 50개 미만 hold-out으로 평가해 일반화가 의심스럽다(Polizzi 2023 체계적 리뷰). 공개된 사전학습 모델은 Slicer Automated Dental Tools(Gillot 2022) 하나뿐인데, 이 모델은 치아를 턱뼈와 분리하지 못한다.
2. **방법** — 새 아키텍처를 만들지 않고 nnU-Net v2.2.1 3D full-res를 기본 설정 그대로 470개 CT/CBCT(인증된 Materialise 분할 GT)로 학습했다. 대신 평가를 크게 키웠다. 금속 아티팩트가 91%인 내부 테스트 133개와 5개 기종·다양한 FOV의 외부 CBCT 123개를 썼다.
3. **결과** — 외부 테스트 전체 DSC 94.2%, NSD 98.4%. 모델 가중치와 3D Slicer 확장을 공개해 클릭 한 번으로 쓸 수 있게 했다. 노트북 GPU에서 178±100초가 걸렸다.

## 2. 그림으로 보는 논문

> 출판본(ScienceDirect)은 CC BY 오픈액세스로 표시되어 있지만 봇 차단으로 본문을 열지 못했다. 그래서 **medRxiv v1 프리프린트(2024-03-18)**의 Figure·Table 번호와 수치를 기준으로 정리했다. 출판본 초록의 수치(92.2/98.2, 94.2/98.4)는 v1과 같다. 출판본의 Figure 번호와 구성은 **원문 미확인**이다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    subgraph TRAIN["학습"]
        T1["내부 데이터 470 스캔<br/>CT 374 + CBCT 96<br/>GE CT750HD, Carestream CS 9600"] --> T2["GT: Materialise 인증 절차<br/>반자동 분할 + 수동 보정<br/>시니어 slice 단위 검증"]
        T2 --> T3["nnU-Net v2.2.1 자동 설정<br/>3D full-res U-Net<br/>하이퍼파라미터 수정 없음"]
        T3 --> T4["Titan RTX 24GB<br/>학습 약 24시간"]
    end
    subgraph INFER["추론과 배포"]
        I1["입력 CT 또는 CBCT<br/>전체 또는 국소 FOV"] --> I2["DentalSegmentator 모델<br/>Zenodo 공개 가중치"]
        I2 --> I3["5-class 마스크<br/>maxilla/upper skull, mandible<br/>upper teeth, lower teeth, canal"]
        I3 --> I4["3D Slicer 확장<br/>slice 단위 확인·수동 보정<br/>3D 모델 export"]
    end
    T4 --> I2
```

### 2.2 핵심 Figure 해설

#### Table 1 — 데이터 구성 ([원문 보기, medRxiv v1 PDF p.5](https://www.medrxiv.org/content/10.1101/2024.03.18.24304458v1.full.pdf#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 학습/검증, 내부 테스트, 외부 테스트의 스캔 수, median voxel 크기, 기종별 스캔 수, 금속 아티팩트 비율 | 열 3개가 데이터 분할이다. 금속 항목은 교정 장치와 수복물이 겹칠 수 있어 합이 100%를 넘는다 | 학습 데이터 대부분이 **CT + Carestream CS 9600 하나**다. 외부 테스트 기종 5개(CS 9300 29, Vatech Smart Plus 25, Dentium Rainbow 27, Planmeca Promax 3D 12, Sirona Orthophos XG 3D 30)는 학습에 없다. 금속 아티팩트는 내부 테스트 91%(금속 없음 9.0%), 외부 42%(금속 없음 57.7%) |

#### Fig. 1 — 내부·외부 테스트의 구조별 DSC/NSD 분포 ([원문 보기, medRxiv v1 PDF p.8](https://www.medrxiv.org/content/10.1101/2024.03.18.24304458v1.full.pdf#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 왼쪽 내부(n=133), 오른쪽 외부(n=123). 5개 구조별로 DSC(남색 점)와 NSD(청록 점)의 박스플롯과 개별 점. 아래 표에 평균±SD | y축 50~100%. 점 하나가 스캔 하나다. 박스 아래로 흩어진 점이 실패 스캔이다 | 뼈·치아는 DSC 93~97%로 안정적이다. **하악관만 확연히 낮고 흩어져 있다**(DSC 내부 81.4±6.2, 외부 87.0±12.9, 외부 최저 50%대). 같은 하악관의 NSD는 97.7~98.0%로 높다. 굵기 수 mm의 가는 관에서는 DSC가 작은 어긋남에도 크게 떨어지고, 1 mm tolerance NSD는 이를 너그럽게 본다는 뜻이다 |

#### Fig. 2 — 정성 결과(Qualitative) ([원문 보기, medRxiv v1 PDF p.8](https://www.medrxiv.org/content/10.1101/2024.03.18.24304458v1.full.pdf#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 테스트 6명의 3D 표면 모델: (A) Class III 악교정 수술 전, (B) 무치악, (C) 좌측 과두 비대, (D) 상악 구치부 결손, (E) 매복치가 있는 상악, (F) 매복 사랑니가 있는 하악 | 노란색 = 상악/두개, 보라색(반투명) = 하악, 주황·밝은 색 = 상·하악 치아, 붉은 관 = 하악관 | 무치악, 결손, 매복치, 골격 변형, 국소 FOV에서도 5개 구조가 모두 나온다. 하악관이 반투명 하악 안에 연속된 관으로 그려진 것이 로봇 안전 영역에 필요한 바로 그 출력 형태다 |

#### Fig. 4 — 3D Slicer 확장 화면 ([원문 보기, medRxiv v1 PDF p.10](https://www.medrxiv.org/content/10.1101/2024.03.18.24304458v1.full.pdf#page=10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| DentalSegmentator 3D Slicer 모듈 UI 스크린샷 | 입력 볼륨 선택 → Apply → 결과를 slice/3D로 확인 | GPU 4 GB 이상 권장. 노트북(i7-13850HX, RTX 2000 8GB)에서 10개 스캔 평균 178±100초. 연구실 워크스테이션(Titan RTX)에서는 1~2분/스캔 |

**실패 사례** — Fig. 3 ([원문 보기, medRxiv v1 PDF p.9](https://www.medrxiv.org/content/10.1101/2024.03.18.24304458v1.full.pdf#page=9)): 실패는 대부분 **얇은 뼈의 과소분할**과 **하악관 일부 누락**이었다. (A) 하악 하연과 하악관의 과소분할, (B) 상악동 전벽의 과소분할(구멍), (C) 구개의 과소분할, (D) **하악관 불연속**(관 중간이 끊김). 저자들은 내부 테스트가 외부보다 성적이 낮은 원인을 금속 아티팩트 비율 차이(91% vs 42%)로 추정했다. 기종별로 보면 외부에서 Carestream CS 9300이 Sirona Orthophos XG 3D보다 유의하게 좋았고, 내부에서는 기종 간 차이가 없었다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

```mermaid
xychart-beta
    title "구조별 평균 DSC (%) - 내부 n=133 vs 외부 n=123"
    x-axis ["Maxilla int", "Maxilla ext", "Mandible int", "Mandible ext", "UpperTeeth int", "UpperTeeth ext", "LowerTeeth int", "LowerTeeth ext", "Canal int", "Canal ext"]
    y-axis "DSC (%)" 75 --> 100
    bar [94.6, 93.0, 94.5, 96.2, 95.3, 96.7, 95.3, 97.3, 81.4, 87.0]
```

### 3.2 핵심 수치 표

medRxiv v1 Fig. 1 하단 표의 평균±SD(%)다.

| 구조 | DSC 내부 ↑ | DSC 외부 ↑ | NSD 내부 ↑ (1 mm) | NSD 외부 ↑ (1 mm) |
| --- | --- | --- | --- | --- |
| Maxilla / Upper skull | 94.6±2.7 | 93.0±3.8 | 97.1±2.9 | 97.2±2.8 |
| Mandible | 94.5±1.6 | 96.2±4.0 | 98.3±1.1 | 98.6±3.5 |
| Upper teeth | 95.3±1.6 | 96.7±3.5 | 98.9±1.0 | 98.8±3.3 |
| Lower teeth | 95.3±1.6 | 97.3±1.9 | 98.7±1.0 | 99.4±1.9 |
| Mandibular canal | 81.4±6.2 | 87.0±12.9 | 98.0±3.2 | 97.7±5.4 |
| **전체 평균** | **92.2±6.3** | **94.2±7.4** | **98.2±2.2** | **98.4±3.6** |

다른 방법과 같은 데이터로 비교한 실험은 없다. 저자들이 Discussion에서 든 참고 수치:

| 방법 | Dice ↑ | HD95 (mm) ↓ | 기타 지표 | 비고 |
| --- | --- | --- | --- | --- |
| 기존 연구 23편 (Polizzi 2023 리뷰) | 90±3% ~ 97.9±1.5% | – | – | 치아 분할, 대부분 교차검증 또는 50개 미만 테스트 |
| Cui et al. 2022 (Nat Commun) | 93.8% | – | – | 외부 테스트 n=407, 모델 비공개 |
| **DentalSegmentator** | 94.2±7.4% (외부) | 보고 안 함 | NSD 98.4±3.6% | 외부 n=123, 모델 공개 |

### 3.3 Ablation — 무엇이 효과가 있었나

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| (아키텍처 ablation 없음 — nnU-Net 기본 설정 그대로) | – | 기여는 방법론이 아니라 데이터 규모, 외부 검증, 공개 배포에 있다 |
| 테스트 세트: 내부 → 외부 | 전체 DSC 92.2 → 94.2%, NSD 98.2 → 98.4% (외부가 통계적으로 우수) | 기종이 바뀌어도 성능이 떨어지지 않았다. 저자들은 금속 아티팩트 비율 차이(91% vs 42%)로 설명한다 |
| 기종별 (외부) | CS 9300 > Sirona Orthophos XG 3D (유의). 기종별 구체 수치는 v1 본문에 없음 | 기종 간 차이가 존재하므로 우리 장비로 별도 검증이 필요하다 |

## 4. 방법 핵심

- **입력/출력**: 3D CT 또는 CBCT 볼륨(DICOM/NIfTI) → 5-class label map. 패치 크기 등 세부 설정은 nnU-Net 자동 설정에 맡겼고 원문(v1)에 따로 적혀 있지 않다.
- **백본**: nnU-Net v2.2.1 `3d_fullres` U-Net. 전처리, 네트워크, augmentation 모두 기본값.
- **핵심 아이디어**:
  1. CT와 CBCT를 섞어 한 모델로 학습해 모달리티 간 일반화를 노린다.
  2. GT 품질: 내부 데이터는 실제 수술 가이드·플레이트 제작에 쓰인 **Materialise 인증 분할**(반자동 → 수동 보정 → 시니어 검증 반복). 외부 데이터는 기존 모델(Dot 2022) 예측 → 치과의사 5명 보정 → 5년 이상 경력 전문가 최종 검증의 3단계.
  3. Metrics Reloaded 권고에 따라 볼륨 지표(DSC)와 표면 지표(NSD, 1 mm tolerance)를 함께 쓴다. NSD가 임상 수정 시간과 더 잘 상관한다는 근거를 든다.
- **손실 함수**: nnU-Net 기본값(원문에 별도 언급 없음. nnU-Net 기본은 Dice + CE).
- **학습 설정**: AMD Ryzen 9 3900X, 128 GB RAM, Nvidia Titan RTX 24 GB에서 약 24시간. 추론은 워크스테이션에서 1~2분/스캔, 노트북 RTX 2000 8GB에서 Slicer 기준 178±100초. fold 수와 epoch는 v1 본문에 따로 없다(nnU-Net 기본 절차를 따랐다고만 기재).
- **통계**: Shapiro-Wilk → Kruskal-Wallis → Dunn post-hoc, p<0.05.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| **가중치와 GUI 도구가 모두 공개**되어 있고, 라이선스가 상업적으로도 쓸 수 있는 수준(가중치 CC BY 4.0, 확장 Apache-2.0)이다 | 학습·테스트 데이터는 비공개다. 같은 데이터로 다른 방법과 비교한 결과가 없다 |
| 테스트 256개(CT 79 + CBCT 177), 7개 기관, 외부 기종 5종, 금속 아티팩트 다수. 임상 현실에 가까운 평가다 | 학습 CBCT가 사실상 Carestream CS 9600 한 기종(96개)이다. 테스트된 CBCT 기종도 6종뿐이다(저자 스스로 한계로 명시) |
| 하악관까지 포함한 5개 구조를 한 번에 분할한다. 무치악·매복치·골격 변형 사례에서도 작동한다 | **하악관 DSC 81~87%, 외부 SD 12.9**. 불연속과 누락 실패가 보고됐다. HD95·최대 거리 같은 최악 오차 지표가 없다 |
| GT가 실제 수술용 인증 분할이라 품질이 높다 | 치아는 상·하악 덩어리로만 나온다(개별 치아·번호 없음). 상악 클래스에 두개골 상부가 섞여 있다 |
| NSD(1 mm)로 임상 수정 부담에 가까운 지표를 보고한다 | 1 mm tolerance NSD는 서브밀리미터 안전 판단에는 너그럽다. 하악관 NSD 98%가 "1 mm 이내면 맞음"이라는 뜻이지 "오차 0"이 아니다. 공저자 2명이 Materialise와 이해관계가 있다(신고됨) |

**재현성**: 코드 ☑(3D Slicer 확장 [SlicerDentalSegmentator](https://github.com/gaudot/SlicerDentalSegmentator), Apache-2.0. 학습은 공개 프레임워크 nnU-Net, Apache-2.0) · 가중치 ☑([Zenodo 10829675](https://zenodo.org/records/10829675), `Dataset112_DentalSegmentator_v100.zip` 약 230 MB, **CC BY 4.0**, nnU-Net v2 CLI로 바로 사용 가능) · 데이터 ☐(비공개). 논문은 출판본 CC BY(OpenAlex 메타데이터 기준), medRxiv 프리프린트 CC BY-NC-ND 4.0.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **이 리뷰 묶음에서 가장 바로 쓸 수 있는 baseline이다.** 가중치가 CC BY 4.0이라 출처를 표기하면 상업적 이용과 파인튜닝이 허용된다. 확장(Apache-2.0)과 nnU-Net(Apache-2.0)도 허용적 라이선스다. 다만 이 판단은 라이선스 텍스트 기준이다. 학습 데이터 출처(환자 데이터)에서 오는 추가 제약이나 의료기기 인허가 문제는 별개이므로 법무·RA 확인이 필요하다.
  - 우리 CBCT에 바로 돌려서 **치아(상·하) / 상악 / 하악 / 하악관** 초기 마스크를 얻는다. 이것을 (1) 우리 라벨링의 pre-annotation으로 써서 라벨링 시간을 줄이고, (2) 우리 데이터로 nnU-Net 파인튜닝할 때 시작점으로 쓸 수 있다. 저자들도 nnU-Net이라 추가 데이터로 쉽게 파인튜닝할 수 있다고 명시했다.
  - 평가 방식(DSC + NSD 1 mm, 내부/외부 분리, 기종별 Kruskal-Wallis)은 우리 검증 프로토콜의 기본형으로 쓸 수 있다.
- **주의할 점**:
  - **하악관은 baseline 그대로 안전 판단에 쓰면 안 된다.** DSC 81~87%, 외부 SD 12.9%, 불연속(Fig. 3D)이 보고됐다. 로봇의 신경 안전 마진(임상에서 흔히 쓰는 하악관과의 수 mm 안전거리. 이 수치는 일반 임상 관행이고 이 논문의 내용은 아니다)을 계산하려면 관의 연속성 검사, 중심선 기반 후처리, 불확실성 추정, 전용 IAN 모델([Jaskari 2020](../2020/2020_Jaskari_MandibularCanal.md), [Cipriano 2022](../2022/2022_Cipriano_IANLabelPropagation.md), [ToothFairy](../2024/2024_Bolelli_ToothFairy.md))과의 앙상블·교차검증이 필요하다.
  - 개별 치아가 없다. 식립 위치의 인접 치근 회피에는 개별 치아 instance 모델([Cui 2022](../2022/2022_Cui_ToothAlveolarBone.md), [ToothFairy2](../2025/2025_Bolelli_ToothFairy2.md) 계열)을 결합해야 한다. 치조골도 "mandible/maxilla"로 묶여 있어 피질골·해면골 구분은 없다.
  - 도메인 갭: 학습 CBCT는 Carestream CS 9600 하나와 대량의 CT다. 우리 장비(제조사, FOV, voxel 0.1~0.3 mm)에서 성능은 반드시 따로 측정해야 한다. 외부 테스트에서도 기종 간 유의차가 있었다.
  - 지표: NSD 1 mm tolerance는 로봇 정밀도 요구보다 느슨하다. 우리 검증에서는 tolerance 0.5 mm NSD, HD95, 최대 거리, 하악관 중심선 오차를 추가해야 한다.
  - 추론 시간 1~3분/스캔이므로 수술 전 계획 단계용이다. 수술 중 실시간 용도는 아니다.
- **다음 액션**:
  - [ ] Zenodo 가중치 + nnU-Net v2로 사내 CBCT 샘플 추론 파이프라인 구축(CLI, Slicer 둘 다) 및 라이선스 표기 문구 정리 — 담당 미정 — 기한 미정
  - [ ] 사내 라벨 일부(하악관 포함)로 DSC / NSD(1 mm, 0.5 mm) / HD95 / 하악관 연속성(연결 요소 수)을 측정해 도메인 갭 정량화 — 담당 미정 — 기한 미정
  - [ ] 결과가 부족하면 사내 데이터로 nnU-Net 파인튜닝. 하악관은 ToothFairy 계열 전용 모델과 비교 — 담당 미정 — 기한 미정
  - [ ] 법무·RA: CC BY 4.0 가중치를 상용 의료기기 소프트웨어에 포함할 때의 조건(표기, 학습 데이터 출처 이슈, 인허가 영향) 확인 — 담당 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Shaheen et al. 2021, Multi-class Tooth](../2021/2021_Shaheen_MultiClassTooth.md) | 선행 — 개별 치아 분할 + 번호. 본 논문이 "개별 치아 라벨링은 하지 않았다"는 한계를 말하며 인용 |
| [Wang et al. 2021, Multiclass CBCT for Orthodontics](../2021/2021_Wang_MulticlassOrthodontics.md) | 선행 — jaw/teeth 3-class 분할. 수동 분할 2~5시간 근거로 인용 |
| [Cui et al. 2022, Tooth & Alveolar Bone](../2022/2022_Cui_ToothAlveolarBone.md) | 비교 대상 — 외부 n=407에서 DSC 93.8%, 모델 비공개. 본 논문의 가장 가까운 비교 수치 |
| [Jaskari et al. 2020, Mandibular Canal](../2020/2020_Jaskari_MandibularCanal.md) | 보완 — 하악관 전용 분할. 본 모델의 약점(하악관) 보완용 |
| [Cipriano et al. 2022, IAN Label Propagation](../2022/2022_Cipriano_IANLabelPropagation.md) | 보완 — IAN 3D 라벨 확장·데이터셋 |
| [Bolelli et al. 2024, ToothFairy](../2024/2024_Bolelli_ToothFairy.md) | 보완 — IAN 분할 챌린지. 하악관 성능 비교 기준 |
| [Bolelli et al. 2025, ToothFairy2](../2025/2025_Bolelli_ToothFairy2.md) | 후속·비교 — 다구조 공개 CBCT 데이터셋. 본 모델 재평가와 파인튜닝 데이터 후보 |
| [Lin et al. 2023, 3D-U-SAM](../2023/2023_Zhang_3D-U-SAM.md) | 대안 — 저자들이 언급한 foundation model(MedSAM) 계열 방향 |
