# [Xu-TVCG] 3D Tooth Segmentation and Labeling Using Deep Convolutional Neural Networks

> **한 줄 요약**: dental mesh의 각 face에서 손으로 설계한 기하 특징을 뽑아 2D CNN 두 단계(치아–치은 분리 → 치아 간 분리)로 face 라벨을 예측하고, graph cut 라벨 최적화와 개선된 fuzzy clustering 경계 보정을 붙여 면적 기준 정확도 99.06%를 보고한, IOS/덴탈 모델 치아 분할에 딥러닝을 처음 본격 적용한 초기 대표 연구.

> ⚠️ **원문 접근 제한**: 이 논문은 IEEE 유료 논문이고 공개 사본(arXiv·저자 PDF·PMC)을 찾지 못했다. 이 리뷰는 **IEEE Xplore 공개 정보(초록, 그림 캡션 13개, 각주, 저자 정보)** 와 **인용 논문의 2차 서술**만으로 작성했다. 본문 표·수식·학습 설정은 대부분 **원문 미확인**이다. 2차 출처에서 온 내용은 매번 "(2차 출처)"로 표시했다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Xiaojie Xu, Chang Liu, Youyi Zheng (교신) · University of Chinese Academy of Sciences / ShanghaiTech University SIST (Xu, Liu — IEEE 저자 소개 기준), State Key Lab of CAD&CG, Zhejiang University (Zheng) |
| 학회/저널 · 연도 | IEEE Transactions on Visualization and Computer Graphics (TVCG), vol. 25, no. 7, pp. 2336–2348, 2019년 7월호. **온라인 공개(Date of Publication) 2018-05-22** (IEEE Xplore, PubMed ArticleDate). DOI 10.1109/TVCG.2018.2839685 |
| 링크 | [Paper (IEEE Xplore)](https://ieeexplore.ieee.org/document/8362667) · [Figures (캡션 공개)](https://ieeexplore.ieee.org/document/8362667/figures) · [PubMed 29994311](https://pubmed.ncbi.nlm.nih.gov/29994311/) · arXiv: 없음 · Code: 없음(공식 코드 찾지 못함) · Data: 없음(비공개) |
| 태스크 | 3D dental mesh의 face 단위 semantic labeling = 치아–치은 분리 + 치아 종류별 라벨(치아 번호 부여) |
| 대상 구조 | 치아(crown) 개별 라벨, 치은(gingiva). 치근·골 없음(표면 모델) |
| 데이터 | 자체 수집 dental mesh(인상 기반 모델로 추정, 스캐너 종류 원문 미확인). 규모: **1,200개, 학습 1,000 / 검증 50 / 테스트 150 (2차 출처: Healthcare 2022 리뷰 PMC9690084, 원문 미확인)**. 공개 안 됨 |
| 핵심 지표 | 면적 기준 라벨 정확도 **99.06%** (초록). 상악 0.99 / 하악 0.987 (2차 출처, 원문 미확인) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#IOS` `#dental-mesh` `#tooth-segmentation` `#tooth-labeling` `#hand-crafted-features` `#2D-CNN` `#graph-cut` `#fuzzy-clustering` `#mesh-simplification` `#TVCG`

---

## 1. 3줄 요약

1. **문제** — 곡률·contour 기반의 기존 기하학적 치아 분할은 결손치·썩은 치아·특징 없는 영역·밀집 치아·부착물(attachment) 같은 복잡한 외형에서 결과가 나쁘고, 치아마다 번호(라벨)를 붙이는 기능은 거의 없었다(초록).
2. **방법** — 분할을 "mesh face 분류"로 바꿔, face마다 기하 특징 벡터를 만들어 CNN에 넣고, 2단계 계층 CNN(치아–치은 → 치아 간)으로 라벨을 예측한 뒤 graph cut 라벨 최적화, 원본 mesh로 back-projection, 개선된 fuzzy clustering으로 경계를 다듬는다. 특징 추출 비용을 줄이려고 경계를 보존하는 mesh 단순화(boundary-aware simplification)를 새로 제안했다.
3. **결과** — 면적 기준 정확도 99.06%로 기존 기하학적 방법보다 높고, 기포·교정 부착물 같은 이물에도 강건하다고 보고(초록). 비교 방법별 수치는 원문 미확인.

## 2. 그림으로 보는 논문

> IEEE 본문은 열람하지 못했다. 아래 "무엇을 보여주나"는 IEEE Xplore에 공개된 **그림 캡션 원문**을 근거로 했고, "어떻게 읽나·핵심 포인트"는 캡션과 초록에서 추론한 범위로만 적었다. 그림은 IEEE Figures 탭에서 볼 수 있다(로그인 없이 캡션·썸네일 공개).

### 2.1 전체 파이프라인 (다시 그리기)

Fig. 1 캡션("raw teeth model → 단순화 → 특징 추출 → 2-level 계층 네트워크 → label optimization → back-projection")과 Fig. 2–6 캡션을 합쳐 다시 그렸다.

```mermaid
flowchart LR
    A["입력: 원본 dental mesh<br/>(raw teeth model)"] --> B["Boundary-aware 단순화<br/>sharp point·음의 곡률 + 치아 확률장<br/>(Fig. 2, Fig. 7)"]
    B --> C["face별 기하 특징 추출<br/>(Kalogerakis 2010 코드 사용, 각주 1)<br/>600차원 → 20x30 이미지 (2차 출처)"]
    C --> D["CNN 1단계: 치아–치은 labeling"]
    D --> E["Label optimization (graph cut)<br/>+ BFS로 경계 주변 영역 확장<br/>(Fig. 2d, Fig. 3b)"]
    E --> F["CNN 2단계: 치아 간 labeling<br/>8개 라벨 (Fig. 3c)"]
    F --> G["Label optimization<br/>+ 붙은 치아(sticky teeth) PCA 분리<br/>(Fig. 3d, Fig. 4)"]
    G --> H["원본 mesh로 back-projection<br/>ANN 최근접 매핑 (Fig. 5b)"]
    H --> I["경계 보정: 개선된 fuzzy clustering<br/>(Fig. 6, Fig. 8, Fig. 13)"]
    I --> O["출력: face별 치은 / 치아 라벨"]
```

- 각주 1은 "Source code can be found at people.cs.umass.edu/~kalo/papers/LabelMeshes/"로, Kalogerakis et al. (2010) "Learning 3D Mesh Segmentation and Labeling"의 특징 추출 코드를 쓴 것으로 보인다. 인용 논문은 특징 구성을 곡률, PCA 특징, shape context, shape diameter function, spin image, 좌표로 서술한다(2차 출처, 원문 미확인).
- "8개 라벨"(Fig. 3c)은 한쪽 사분면의 치아 종류(중절치~제3대구치)로 보이며 좌우 구분 방식은 원문 미확인.
- 각주 2: 원본 mesh 매핑에 ANN 라이브러리(Mount & Arya)를 사용.

### 2.2 핵심 Figure 해설

#### Fig. 1 — 전체 파이프라인 ([원문 보기, IEEE Figures](https://ieeexplore.ieee.org/document/8362667/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| raw 모델 → 단순화 → 특징 추출 → 2-level 계층 네트워크 → label optimization → back-projection으로 최종 분할 | 왼쪽에서 오른쪽 순서. 학습·추론 모두 **단순화된 mesh**에서 하고 마지막에 원본으로 되돌린다 | end-to-end 네트워크가 아니라 **전처리–CNN–그래프 최적화–후처리의 다단계 파이프라인**. 이후 MeshSegNet·TSegNet이 "end-to-end"를 내세운 이유가 이 구조다 |

#### Fig. 2 — Boundary-aware 단순화와 3개 영역 ([원문 보기](https://ieeexplore.ieee.org/document/8362667/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) sharp point(빨강)·음의 곡률점(초록) (b) 치아에 속할 확률장 (c) 단순화 결과 (d) graph cut으로 치아/치은을 나눈 뒤 BFS로 경계 주변을 넓혀 얻은 3개 영역(치은 회색, 치아 파랑, 경계 근처 초록) | (b)는 밝을수록 치아 확률이 높다. (d)의 초록 띠가 정밀하게 다뤄야 할 경계 영역 | 경계 근처 face는 남기고 나머지만 줄여, 특징 추출 비용을 낮추면서 치아–치은 경계 정보는 보존한다 |

#### Fig. 3 — 2단계 CNN 예측과 라벨 최적화 ([원문 보기](https://ieeexplore.ieee.org/document/8362667/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 치아–치은 CNN 예측 (b) 라벨 최적화 후 (c) 8개 라벨 치아 간 CNN 예측 (d) 라벨 최적화 후 | (a)→(b), (c)→(d)는 graph cut 전후 비교 | CNN 단독 예측은 face 단위라 얼룩(노이즈)이 생기고, 그래프 최적화가 이를 연결된 영역으로 정리한다. 이 "CNN + graph cut" 조합은 MeshSegNet까지 이어진다 |

#### Fig. 4 — 붙은 치아 분리 ([원문 보기](https://ieeexplore.ieee.org/document/8362667/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 붙은 치아(sticky teeth) (b) PCA 분석 (c) 분리된 치아 | 같은 라벨로 붙은 두 치아를 주축(PCA) 방향으로 나눈다 | 인접 치아가 하나로 합쳐지는 문제를 학습이 아닌 **기하 규칙**으로 해결. 밀집 치열의 merger 문제는 이후 instance 방법(TSegNet 등)이 학습으로 푼다 |

#### Fig. 5·6·8 — 원본 mesh 복원과 경계 보정 ([원문 보기](https://ieeexplore.ieee.org/document/8362667/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 5: 단순화 mesh 결과 → ANN 매핑 후(경계 거칢) → 라벨 최적화·경계 평활화 후. Fig. 6: 기존 fuzzy clustering and cuts([10])를 그대로 쓰면 평평한 경계에서 CNN 예측을 지키지 못하고, 개선판은 CNN 예측을 존중함. Fig. 8: 개선된 fuzzy refinement 전후 | 각 열이 처리 단계 | 단순화 mesh에서 예측한 라벨을 원본 해상도로 옮기면 경계가 계단처럼 거칠어지므로 **경계 전용 후처리**가 필수. 원본 해상도 경계 품질이 최종 품질을 좌우한다 |

#### Fig. 7·9·10 — 단순화 방식·학습 데이터 양의 영향 ([원문 보기](https://ieeexplore.ieee.org/document/8362667/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 7: 균일 단순화 vs boundary-aware 단순화의 치아–치은 예측과 최종 결과. Fig. 9: 단순화 비율 0.1에서 학습 데이터를 늘릴 때의 성능. Fig. 10: 학습 데이터 200개(점선)·1,000개(실선)에서 단순화 비율을 늘릴 때 치아–치은(파랑)·치아 간(빨강)·최종(갈색) 성능 | Fig. 9·10은 꺾은선 그래프. 정확한 수치는 **원문 미확인** | 학습 데이터 양과 단순화 비율을 따로 분석한 것이 이 논문의 실험 설계 특징. 그래프 수치를 확인하지 못해 "몇 개면 충분한가"는 이 리뷰에서 답할 수 없다 |

#### Fig. 11 — 정성 결과 ([원문 보기](https://ieeexplore.ieee.org/document/8362667/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 치아–치은 분류 (b) 치아 간 분류 (c) 최종 결과 (d) 다른 각도 (e) Ground truth | (c)·(d)와 (e) 비교 | 최종 결과가 GT와 거의 같다는 대표 예시. 어떤 사례가 어려운 사례인지는 캡션만으로 판단 불가 |

#### Fig. 12·13 — 네트워크 구조 / 경계 경로 탐색 ([원문 보기](https://ieeexplore.ieee.org/document/8362667/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 12: (a) 사용한 신경망 구조 (b) GR-DNN 구조. Fig. 13: 좁은 고리(ring) 영역에서 cut을 만들어 띠(strap)로 펼치고 최단 경로로 경계를 찾는 과정 | Fig. 12(b)는 비교·실험한 다른 구조로 보이나 역할은 원문 미확인. Fig. 13은 경계 보정 알고리즘의 기하 단계 | 초록의 "다양한 네트워크 구조를 실험한 끝에 2-level 계층 CNN에 도달"과 연결되는 그림. 층 구성·커널 크기는 원문 미확인 |

**실패 사례**: 캡션에는 별도 실패 사례 그림이 없다. 초록은 결손치·썩은 치아·밀집 치아·부착물·기포에 강건하다고 주장하지만, 실패 사례 분석과 하위집단별 수치는 **원문 미확인**. 구조상 약점은 추론할 수 있다: (1) 고정된 8개 치아 종류 라벨이라 결손치·과잉치가 있으면 번호가 밀릴 수 있다(TSegNet 논문이 이 계열 방법이 "결손치에 약하다"고 지적, TSegNet Sec. 2.1·4.3). (2) 붙은 치아 분리가 PCA 규칙 기반이라 심한 회전·밀집에 취약할 수 있다(추론).

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

원문 표를 열람하지 못해 방법 간 비교 차트를 그릴 수 없다. 확인 가능한 수치만 그렸다(첫 막대 = 초록, 나머지 두 막대 = 2차 출처).

```mermaid
xychart-beta
    title "Xu 2019 보고 정확도 (%) - 초록 및 2차 출처"
    x-axis ["전체 (초록, 면적 기준)", "상악 (2차 출처)", "하악 (2차 출처)"]
    y-axis "Accuracy (%)" 95 --> 100
    bar [99.06, 99.0, 98.7]
```

### 3.2 핵심 수치 표

| 방법 | 지표 | 값 | 출처 | 비고 |
| --- | --- | --- | --- | --- |
| **Xu et al. (2-level CNN + 최적화)** | 면적 기준 accuracy | **99.06%** | 초록 | 자체 데이터. 비교한 기하학적 방법보다 높다고 서술 |
| Xu et al. | accuracy 상악 / 하악 | 0.99 / 0.987 | 2차 출처 (PMC9690084 Table) | 원문 표 번호·정의 미확인 |
| 비교 방법(기하학적 방법 등) | — | 원문 미확인 | — | 비교 대상 목록도 원문 미확인 |
| 처리 시간 | 특징 추출 | 최소 5분, 600개 사전 정의 특징 | 2차 출처 (Hao et al., "Toward Clinically Applicable 3-Dimensional Tooth Segmentation via Deep Learning", J Dent Res, DOI 10.1177/00220345211040459의 서술) | 원문 미확인 |

지표 메모: "measured by area"는 face 수가 아니라 **면적 가중 정확도**라는 뜻이다. 치은 면적이 크므로 이 지표는 배경(치은)이 쉽게 맞을수록 높게 나온다. 이후 IOS 논문들이 치아별 DSC·mIoU를 쓰는 것과 직접 비교할 수 없다.

### 3.3 Ablation — 무엇이 효과가 있었나

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| 균일 단순화 → boundary-aware 단순화 (Fig. 7) | 정성적으로 경계 예측 개선. 수치 원문 미확인 | 경계 face를 남겨야 CNN이 경계를 학습할 수 있다 |
| 학습 데이터 양 (Fig. 9, 단순화 비율 0.1) | 원문 미확인 | 데이터 양에 따른 수렴 경향 분석 |
| 단순화 비율 (Fig. 10, 학습 200 / 1,000개) | 원문 미확인 | 속도–정확도 trade-off 분석 |
| fuzzy refinement 전후 (Fig. 8) | 정성적으로 경계 개선. 수치 원문 미확인 | 원본 해상도 경계 보정 효과 |
| 다른 네트워크 구조 (Fig. 12, GR-DNN) | 원문 미확인 | 초록: 여러 구조 실험 끝에 2-level 계층 CNN 선택 |

## 4. 방법 핵심

- **입력/출력**: 입력은 dental mesh(단순화 후). face마다 기하 특징 벡터 → CNN. 출력은 face별 확률 벡터(각 원소 = 해당 부위에 속할 확률, 초록) → 최종 face 라벨.
- **백본**: 일반 2D CNN. 특징 벡터를 이미지처럼 재배열해 입력(2차 출처: 600차원을 20×30으로). 층 구성 원문 미확인.
- **핵심 아이디어**:
  1. 치아 분할을 **face 분류 문제**로 정의하고 2-level 계층(치아–치은 → 치아 간)으로 나눔.
  2. **Boundary-aware 단순화**: 경계 근처 face를 보존하면서 mesh를 줄여 특징 추출 비용을 크게 줄임.
  3. **후처리 3종**: graph cut 라벨 최적화, PCA 기반 붙은 치아 분리, 개선된 fuzzy clustering 경계 보정.
- **손실 함수**: 원문 미확인(일반 분류 손실로 추정되나 확인 안 됨).
- **학습 설정**: GPU·epoch·augmentation·추론 시간 모두 원문 미확인.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 덴탈 mesh 치아 분할 + 번호 부여에 CNN을 쓴 초기 대표 연구. 이후 MeshSegNet·TSegNet·TSGCNet이 모두 비교·인용하는 출발점 | **수작업 특징 의존**. 특징 계산이 느리고(2차 출처: 최소 5분), mesh의 비정형 구조를 이미지로 억지로 펴서 "국소 상관이 없는 특징을 이미지처럼 취급"한다는 비판(MeshSegNet, TSGCNet 서론) |
| 1,000개 규모(2차 출처) 학습 데이터로 당시로서는 큰 규모 실험 | 데이터·코드 비공개, 원문도 유료라 재현이 사실상 불가능 |
| 경계 보존 단순화, 원본 해상도 경계 보정 등 **경계 품질에 대한 실무적 처리**가 꼼꼼함 | 고정 라벨 semantic 방식이라 결손치·과잉치에서 번호 밀림 위험(후속 TSegNet이 지적) |
| 기포·부착물 등 이물에도 강건하다고 보고 | 지표가 면적 가중 정확도라 치은 비중에 부풀려짐. 치아별 DSC·경계 거리 지표 원문 미확인 |

**재현성**: 코드 ☐ (공식 코드 없음. 특징 추출만 Kalogerakis 2010 공개 코드 사용, 그 코드의 라이선스는 미확인) · 가중치 ☐ · 데이터 ☐ (비공개). 논문 자체 IEEE 유료(© IEEE).

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - 모델·코드는 쓸 수 없다. 대신 **설계 교훈**이 쓸모 있다: (1) 학습·추론은 단순화(downsample) mesh에서 하되 경계 face는 보존, (2) 예측 라벨을 원본 해상도로 되돌릴 때 경계 전용 보정이 필요, (3) face 단위 예측 뒤 graph cut으로 공간 일관성 확보. 이 세 가지는 지금의 point/mesh 딥러닝 모델(MeshSegNet, TSegNet, 3DTeethSeg'22 상위권)에도 그대로 붙는 후처리다.
  - 로봇 경로 계획에는 **치아–치은 경계선(gingival margin)** 이 원본 해상도에서 매끄럽게 나와야 한다. Fig. 5–8의 "단순화 → 매핑 → 경계 보정" 흐름은 경계선 추출 품질 기준을 세울 때 체크리스트로 쓸 수 있다.
- **주의할 점**:
  - 99.06%는 **면적 가중 정확도**라 우리가 필요한 "경계 오차 mm"와 무관하다. 성능 근거로 인용하지 말 것.
  - 데이터가 인상 기반 모델인지 IOS인지 원문으로 확인하지 못했다. IOS 원본(치은 아래 노이즈, 구멍, 혀·볼 점막 포함)과 도메인 차이가 클 수 있다.
  - CBCT–IOS 정합 관점에서는 치아 crown 분할 품질이 정합 정확도를 좌우하는데, 이 방법은 경계 거리 지표가 없어 정합용 품질 판단 근거가 없다.
- **다음 액션**:
  - [ ] 기관 구독으로 TVCG 원문 확보 후 Table(비교 방법, 데이터 규모, 하위집단)과 Fig. 9·10 수치를 이 리뷰에 채우기 — 담당자 미정 — 기한 미정
  - [ ] 우리 IOS 분할 파이프라인 후처리 설계 시 "graph cut + 원본 해상도 경계 보정" 단계를 별도 모듈로 두고, 경계 품질(HD, 경계선 평균 거리 mm)을 따로 측정 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [MeshSegNet (Lian et al., TMI 2020)](../2020/2020_Lian_MeshSegNet.md) | 후속·대안: 수작업 특징 + 이미지화 대신 raw mesh를 그래프 학습으로 직접 처리(end-to-end). graph cut 후처리는 계승. 서론에서 이 논문을 "국소 상관 없는 특징을 이미지처럼 취급"한다고 비판 |
| [TSegNet (Cui et al., MedIA 2021)](../2020/2020_Cui_TSegNet.md) | 후속: 이 논문 같은 고정 라벨 방식이 결손치에 약하다고 지적하고 centroid 기반 instance 분할로 해결 |
| [TSGCNet (Zhang et al., 2021)](../2021/2021_Zhang_TSGCNet.md) | 후속: 이 논문을 "hand-crafted 특징을 2D patch로 바꾸는 방식"으로 분류하고 2-stream graph 학습으로 대체 |
| [Mask-MCNet (Zanjani et al., 2021)](../2021/2021_Zanjani_MaskMCNet.md) | 동시대 대안: point cloud 기반 3D Mask R-CNN 계열 instance 분할 |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../2022/2022_BenHamadou_Teeth3DS.md) | 이후 등장한 공개 IOS 데이터셋. 이 논문의 비공개 데이터 문제를 해소하는 벤치마크 |
| [3DTeethSeg'22 Challenge (2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 이후 공개 벤치마크 챌린지. 서론에서 이 논문을 다단계 2-CNN 방법으로 소개 |
| [STSR Challenge (CBCT–IOS 정합)](../../cbct/2025/2025_STSRChallenge.md) | 응용 맥락: IOS 치아 분할 결과는 CBCT–IOS 정합의 대응 구조로 쓰인다 |
| [ToothSeg (CBCT, 2025)](../../cbct/2025/2025_ToothSeg.md) | 대조: CBCT 쪽 치아 instance 분할·번호 부여. IOS crown 분할과 결합하면 치근까지 포함한 치아 모델 구성 가능 |
