# [MeshSegNet] Deep Multi-Scale Mesh Feature Learning for Automated Labeling of Raw Dental Surfaces From 3D Intraoral Scanners

> **한 줄 요약**: IOS raw mesh의 각 cell(삼각형)에 15차원 기하 입력(꼭짓점 좌표·법선·상대 위치)을 주고, 두 반경의 인접 행렬로 다중 스케일 국소 문맥을 뽑는 graph-constrained learning module(GLM)과 local-to-global dense fusion으로 cell별 치아 라벨을 end-to-end 예측한 뒤 multi-label graph cut으로 다듬어, PointNet·PointNet++·PointConv보다 정확한 IOS 치아 라벨링을 보인 대표적 초기 mesh 딥러닝 방법. 코드는 MIT로 공개되어 이후 수많은 IOS 논문의 기준선이 되었다.

> ⚠️ **원문 접근 제한**: TMI 원문은 IEEE 유료이고, 공개 사본(UNC Carolina Digital Repository, DOI 10.17615/7vqa-3h04)은 작성 시점에 서버 접속이 되지 않아 **본문을 읽지 못했다**. 이 리뷰는 **IEEE Xplore 공개 정보(초록, 그림 캡션 10개, 저자 정보)**, **공식 GitHub 코드·README**, 같은 그룹의 후속 논문 **TS-MDL / iMeshSegNet (Wu et al., IEEE TMI 2022, [arXiv 2109.11941v4](https://arxiv.org/abs/2109.11941))** 의 서술·수치로 작성했다. 원 논문의 표 수치는 **원문 미확인**이며, 아래 정량 차트는 후속 논문(TS-MDL)의 MeshSegNet 재평가 수치다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Chunfeng Lian (1저자), Li Wang, Tai-Hsien Wu, Fan Wang, Pew-Thian Yap, Ching-Chang Ko, Dinggang Shen (교신) · UNC Chapel Hill Biomedical Research Imaging Center (Radiology), The Ohio State University College of Dentistry (Wu, Ko), Korea University 뇌인지공학과 (Shen) |
| 학회/저널 · 연도 | IEEE Transactions on Medical Imaging (TMI), vol. 39, no. 7, pp. 2440–2450, 2020년 7월호. **온라인 공개 2020-02-05** (IEEE Date of Publication, PubMed). DOI 10.1109/TMI.2020.2971730. 학회판: MeshSNet, MICCAI 2019 (LNCS 11769, DOI 10.1007/978-3-030-32226-7_93) |
| 링크 | [Paper (IEEE Xplore)](https://ieeexplore.ieee.org/document/8984309) · [Figures (캡션 공개)](https://ieeexplore.ieee.org/document/8984309/figures) · [저자 사본 (UNC CDR, 접속 불가였음)](https://doi.org/10.17615/7vqa-3h04) · [PubMed 32031933](https://pubmed.ncbi.nlm.nih.gov/32031933/) · arXiv: 없음 · [Code (MIT)](https://github.com/Tai-Hsien/MeshSegNet) · Data: 없음(비공개) |
| 태스크 | IOS raw mesh의 cell 단위 semantic labeling = 치은 + 치아 14개(상악 UR1–UR7, UL1–UL7), 즉 치아 번호 부여까지 포함한 분할 |
| 대상 구조 | 상악(maxillary) 치아 crown 14개 + 치은. 제3대구치 제외. 하악은 논문 평가 대상 아님(코드에는 하악 모델도 공개) |
| 데이터 | 실제 환자의 raw 상악 IOS 표면, 5-fold 교차검증(초록). 스캔 수: **원문 미확인**. 공식 코드 README는 "36 intraoral scans, 학습 24 / 검증 6 / 테스트 6, 좌우 flip + 20배 augmentation"이라고 적었으나 이것이 논문 실험과 같은 설정인지는 원문 미확인. 비공개 |
| 핵심 지표 | 원 논문: DSC·SEN·PPV(Fig. 5 box plot), 수치 **원문 미확인**. 후속 TS-MDL(별도 136건 데이터) 재평가: MeshSegNet DSC 0.943 ± 0.044, HD 2.420 ± 3.140 mm (graph cut 없이, TS-MDL Table II) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#IOS` `#mesh-segmentation` `#tooth-labeling` `#graph-constrained-learning` `#multi-scale` `#dense-fusion` `#graph-cut` `#PointNet` `#end-to-end` `#open-source` `#TMI`

---

## 1. 3줄 요약

1. **문제** — IOS raw 표면은 치은·구강 깊은 곳 품질이 낮고, 치아 모양이 사람·위치마다 크게 다르며 배열 이상·밀집이 흔하다. PointNet 같은 end-to-end 3D 분할은 작은 치아를 구분할 **세밀한 국소 기하 문맥**을 잡지 못하고, 이전 방법(Xu et al. 2019 등)은 수작업 특징을 이미지처럼 펴서 mesh의 비정형 구조를 무시했다(초록·서론 공개부분, TS-MDL·인용 문맥).
2. **방법** — raw cell 속성 15차원을 입력으로, 두 반경(짧은 A_S, 긴 A_L)의 인접 행렬 위에서 국소 특징을 평균 풀링하는 **GLM을 여러 단계에 넣어 다중 스케일 문맥**을 학습하고, 국소~전역 특징을 **dense fusion**으로 합쳐 cell 라벨을 예측, 마지막에 **multi-label graph cut**으로 경계를 정리한다.
3. **결과** — 5-fold 교차검증에서 PointNet·PointNet++·PointConv보다 유의하게 우수(초록, Fig. 3·5). 숫자 하나로 말하면: 후속 논문이 별도 데이터로 재평가한 MeshSegNet DSC **0.943**(graph cut 없이), 다만 추론 5.33초/스캔·학습 5,114초/epoch로 무겁다(TS-MDL Table II·III).

## 2. 그림으로 보는 논문

> 본문을 읽지 못해 그림 해설은 IEEE Xplore에 공개된 **그림 캡션 원문**과 공식 코드로 확인한 범위로 한정했다. 그림은 [IEEE Figures 탭](https://ieeexplore.ieee.org/document/8984309/figures)에서 로그인 없이 캡션·썸네일을 볼 수 있다.

### 2.1 전체 파이프라인 (다시 그리기)

Fig. 1 캡션 + 공식 코드(`meshsegnet.py`, `Mesh_dataset.py`, `step6_predict_with_post_processing_pygco.py`) + TS-MDL Sec. III의 MeshSegNet 설명을 합쳐 다시 그렸다.

```mermaid
flowchart LR
    A["입력: IOS raw mesh<br/>(상악, 약 10만 cell)"] --> B["다운샘플<br/>추론 시 1만 cell 이하로 축소 (코드)<br/>학습 시 치아 cell 전부 + 치은 일부로 6천 cell (코드)"]
    B --> C["cell별 15차원 입력<br/>꼭짓점 좌표 9 + 법선 3 + 상대 위치 3"]
    C --> D["MLP-1<br/>cell별 특징"]
    D --> E["FTM: feature transformer<br/>(TS-MDL 서술)"]
    E --> F["GLM-1<br/>A_S, A_L 두 인접 행렬 위<br/>symmetric average pooling"]
    F --> G["MLP-2"]
    G --> H["GLM-2<br/>다중 스케일 국소 문맥"]
    H --> I["Global max pooling<br/>전역 특징"]
    E --> J["Dense fusion<br/>FTM + GLM-1 + GLM-2 + 전역 특징 concat"]
    F --> J
    H --> J
    I --> J
    J --> K["MLP-3 → 1D conv + softmax<br/>cell별 15 class 확률"]
    K --> L["Multi-label graph cut 후처리<br/>(pygco)"]
    L --> M["원 해상도로 라벨 전달<br/>(코드 기준)"]
    M --> O["출력: cell별 치은 / 치아 14개 라벨"]
```

- A_S·A_L은 cell 무게중심(정규화 좌표) 간 거리가 각각 **0.1, 0.2 미만**인 쌍을 1로 둔 N×N 인접 행렬이다(공식 코드 `Mesh_dataset.py`). 논문 본문의 정의·반경 값은 원문 미확인.
- N×N 행렬 두 개와 행렬곱 때문에 메모리·계산량이 크다는 것이 MeshSegNet의 핵심 약점이고, 후속 iMeshSegNet은 이를 EdgeConv로 바꿨다(TS-MDL Sec. III).

### 2.2 핵심 Figure 해설

#### Fig. 1 — MeshSegNet 구조 개요 ([원문 보기, IEEE Figures](https://ieeexplore.ieee.org/document/8984309/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| raw mesh 데이터(cell 꼭짓점 좌표, cell 법선, 표면 전체 대비 상대 위치)를 입력으로 GLM으로 계층적 다중 스케일 문맥을 학습하고, dense fusion으로 국소~전역 특징을 결합해 개별 치아를 라벨링 | 왼쪽 입력 → GLM 단계 → 오른쪽 dense fusion과 cell 분류 | PointNet 골격에 **mesh 인접 구조(그래프) 기반 국소 풀링**을 끼워 넣은 형태. 수작업 특징이 필요 없는 end-to-end 구조라는 점이 Xu et al. (2019)과의 차이 |

#### Fig. 3 — 치아별 DSC 비교 ([원문 보기](https://ieeexplore.ieee.org/document/8984309/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 14개 치아(UR1–UR7, UL1–UL7)별 DSC를 5-fold 교차검증으로 PointNet, PointNet++, PointConv, MeshSegNet 비교 | 가로축 치아 번호, 세로축 DSC. 막대(또는 선) 네 종류가 방법 | 치아 **종류별로** 어디서 이득이 나는지 보는 그림. 구체 수치는 원문 미확인 |

#### Fig. 4 — 정성 비교 ([원문 보기](https://ieeexplore.ieee.org/document/8984309/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 네 방법(모두 graph cut 후처리 적용)과 수동 GT를 대표 4개 예시에서 비교. 노란 화살표·점선 원 = MeshSegNet이 더 나은 부분 | 행 = 예시, 열 = 방법. 색 = 치아 | 비교 방법에도 graph cut을 똑같이 적용했으므로, 차이는 **네트워크 특징 학습 차이**로 읽을 수 있다 |

#### Fig. 5 — DSC / SEN / PPV box plot, graph cut 전후 ([원문 보기](https://ieeexplore.ieee.org/document/8984309/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) DSC (b) SEN (c) PPV를 방법별로, graph cut 없이(w/o GC)·있이(with GC) box plot으로 비교 | 상자 위치가 높고 짧을수록 좋음 | 이 논문의 **주 결과 그림**. graph cut이 모든 방법을 끌어올리는지, MeshSegNet이 GC 없이도 앞서는지 확인하는 용도. 수치는 원문 미확인 |

#### Fig. 6 — graph cut 효과 예시 ([원문 보기](https://ieeexplore.ieee.org/document/8984309/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 수동 GT (b) GC 없는 자동 결과 (c) GC 적용 결과 | (b)→(c)에서 얼룩진 cell이 정리되는지 | cell 단위 분류는 이웃 일관성이 없어 고립된 오분류 cell이 남는다. 후처리 그래프 최적화가 사실상 필수 |

#### Fig. 7·8·9 — 입력 조합과 다중 스케일 ablation ([원문 보기](https://ieeexplore.ieee.org/document/8984309/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 7: 법선 제외 / 상대 위치 제외 / 전체 입력 비교 예시. Fig. 8: PointNet에 cell 위치만 vs 위치 + 상대 위치 + 법선을 넣은 5-fold 결과. Fig. 9: 단일 스케일 GLM(MeshSegNet-AS, MeshSegNet-AL) vs 다중 스케일(MeshSegNet) 예시 | 각각 입력·구조를 하나씩 바꾼 비교 | 법선·상대 위치 입력과 다중 스케일 인접 행렬이 각각 기여한다는 주장의 근거. Fig. 8은 "입력 특징만 바꿔도 PointNet이 좋아지는가"를 따로 확인해 구조 효과와 입력 효과를 분리하려는 설계 |

#### Fig. 10 — 극단적 외형 사례 ([원문 보기](https://ieeexplore.ieee.org/document/8984309/figures))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) UL6 결손 (b) UL7·UR7 결손 (c) 치아 사이 separator(교정용 분리기) (d) UR6·UL6에 브래킷 | 노란 화살표가 특이 부위 | 결손치·교정 장치가 있어도 라벨링이 된다는 성공 사례 제시. 다만 4건의 정성 예시뿐이라 일반화 근거로는 약하다 |

**실패 사례**: 캡션상 별도 실패 사례 그림은 없다. 확인 가능한 약점: (1) **계산 비용** — N×N 인접 행렬 두 개 때문에 메모리·시간이 커서 1만 cell 이하로 다운샘플해야 하고(코드 README: "otherwise most likely insufficient GPU memory"), TS-MDL 측정으로 추론 5.33초/스캔, 학습 5,114.4초/epoch(Table III). (2) **고정 15-class semantic** 방식이라 결손치가 많을 때 번호 밀림 위험이 구조적으로 존재(TSegNet Sec. 4.3이 MeshSegNet을 "결손치를 견고하게 처리하지 못하는 clustering 기반 방법"으로 분류). (3) TS-MDL Fig. 5 기준 대구치(UR/L6, UR/L7)에서 정확도가 낮고, 원인을 후방부 스캔 누락으로 추정(TS-MDL Sec. IV-C).

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

원 논문의 표 수치를 확인하지 못해, 같은 그룹 후속 논문 TS-MDL(136건 상악 IOS, 65:15:20 분할)의 **MeshSegNet 재평가 수치**를 그렸다. 원 논문의 PointNet·PointNet++·PointConv 비교 수치가 아니다.

```mermaid
xychart-beta
    title "TS-MDL Table II 기준 평균 DSC (graph cut 없이 / 있이)"
    x-axis ["MeshSegNet (GC 없음)", "iMeshSegNet (GC 없음)", "iMeshSegNet + GC"]
    y-axis "DSC" 0.90 --> 1.00
    bar [0.943, 0.953, 0.964]
```

```mermaid
xychart-beta
    title "TS-MDL Table III 추론 시간 (초/스캔)"
    x-axis ["MeshSegNet", "iMeshSegNet"]
    y-axis "sec per scan" 0 --> 6
    bar [5.33, 0.62]
```

### 3.2 핵심 수치 표

원 논문(TMI 2020) 결과 — 지표와 비교 구성만 확인, 수치 원문 미확인:

| 방법 | DSC ↑ | SEN ↑ | PPV ↑ | 비고 |
| --- | --- | --- | --- | --- |
| PointNet | 원문 미확인 | 원문 미확인 | 원문 미확인 | GC 전후 모두 보고(Fig. 5) |
| PointNet++ | 원문 미확인 | 원문 미확인 | 원문 미확인 | 〃 |
| PointConv | 원문 미확인 | 원문 미확인 | 원문 미확인 | 〃 |
| **MeshSegNet** | 원문 미확인 | 원문 미확인 | 원문 미확인 | 초록: 위 방법들보다 유의하게 우수 |

후속 논문 TS-MDL (Wu et al., IEEE TMI 2022, arXiv 2109.11941v4) 재평가 — Table II (graph cut 없이), Table III (시간):

| 방법 | DSC ↑ | SEN ↑ | PPV ↑ | HD (mm) ↓ | 학습 (초/epoch, 30샘플) | 추론 (초/스캔) |
| --- | --- | --- | --- | --- | --- | --- |
| MeshSegNet | 0.943 ± 0.044 | 0.946 ± 0.054 | 0.943 ± 0.051 | 2.420 ± 3.140 | 5,114.4 | 5.33 |
| iMeshSegNet | 0.953 ± 0.056 | 0.955 ± 0.064 | 0.953 ± 0.058 | 1.696 ± 1.087 | 253.6 | 0.62 |
| iMeshSegNet + graph cut | 0.964 ± 0.054 | 0.970 ± 0.061 | 0.960 ± 0.054 | 0.995 ± 0.722 | — | — |

- TS-MDL은 네 지표 모두 iMeshSegNet이 유의하게 우수(p = 0.0006 ~ 0.0209)라고 보고. 학습 약 20배, 추론 약 8.6배 빠름(5114.4/253.6 ≈ 20.2, 5.33/0.62 ≈ 8.6으로 표와 일치).
- TS-MDL 데이터(136건, iTero Element 기반 약 10만 cell)는 원 논문 데이터와 다르다. 두 논문 수치를 섞어 비교하면 안 된다.
- 참고: 현재 공식 저장소 README는 Teeth3DS로 학습한 iMeshSegNet 체크포인트가 600건 테스트에서 mean DSC 0.914(graph cut 없이)라고 적었다. 논문 수치가 아니라 저장소 보고치이며 MeshSegNet 원판 수치도 아니다.

### 3.3 Ablation — 무엇이 효과가 있었나

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| 입력에서 법선 제외 / 상대 위치 제외 (Fig. 7) | 전체 입력이 가장 좋은 예시 제시. 수치 원문 미확인 | 법선(국소 형상)과 상대 위치(치열 내 위치 = 번호 단서)가 모두 필요 |
| PointNet 입력: 위치만 → 위치 + 상대 위치 + 법선 (Fig. 8) | 5-fold 결과 비교. 수치 원문 미확인 | 입력 특징만으로 얻는 이득과 구조(GLM)로 얻는 이득을 분리 |
| 단일 스케일 GLM (A_S만 / A_L만) → 다중 스케일 (Fig. 9) | 다중 스케일이 나은 예시. 수치 원문 미확인 | 작은 치아(절치)와 큰 치아(대구치)를 함께 다루려면 두 반경이 필요 |
| graph cut 전후 (Fig. 5, 6) | 모든 방법에서 개선 경향(그림 설계상). 수치 원문 미확인 | cell 독립 분류의 고립 오분류를 정리 |
| SAP + 인접 행렬 → EdgeConv (후속 iMeshSegNet, TS-MDL Table II·III) | DSC 0.943 → 0.953, 추론 5.33 → 0.62초 | 원 구조의 병목이 인접 행렬 연산이었음을 확인 |

## 4. 방법 핵심

- **입력/출력**: 다운샘플된 IOS mesh의 cell N개 × 15차원(꼭짓점 좌표 9, cell 법선 3, 표면 전체 대비 상대 위치 3) + 인접 행렬 A_S, A_L (N×N). 출력은 cell별 15 class(치은 + 치아 14) 확률. 학습 시 6,000 cell(치아 cell 전부 + 무작위 치은 cell), 추론 시 1만 cell 초과면 다운샘플(공식 코드 README).
- **백본**: PointNet 계열 MLP + GLM 2단 + global max pooling + dense fusion(TS-MDL의 iMeshSegNet 설명이 "MeshSegNet을 계승, GLM 구현만 다름"이라고 명시).
- **핵심 아이디어**:
  1. **GLM**: mesh 이웃(두 반경)의 특징을 symmetric average pooling으로 모아 국소 기하 문맥을 학습 → 다중 스케일.
  2. **Dense fusion**: 여러 단계의 국소 특징 + 전역 특징을 모두 concat해 cell 분류.
  3. **Graph-cut 후처리**: multi-label graph cut으로 공간 일관성 확보.
- **손실 함수**: 원문 미확인. 공식 코드는 **Generalized Dice loss**(class weight 포함)를 사용.
- **학습 설정**: 원문 미확인. 공식 코드 기본값은 Adam(AMSGrad), 200 epoch, batch 10. 데이터 증강은 무작위 회전·이동·스케일 + 좌우 flip(README). 공개 체크포인트 파일명은 "15_classes_72samples"(36 스캔 × flip으로 추정).

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 수작업 특징 없이 raw mesh를 직접 쓰는 **end-to-end mesh 학습**을 IOS 치아 분할에 정착시킨 대표 연구 | 원 논문 데이터가 상악만, 규모도 작음(README 기준 36 스캔; 원문 미확인). 하악 정량 평가 없음 |
| 공식 코드(MIT) + 학습 스크립트 + 체크포인트가 공개되어 **가장 많이 재현·비교된 IOS 기준선** 중 하나 | N×N 인접 행렬 두 개로 메모리·시간이 큼 → 1만 cell 이하로 줄여야 하고 원 해상도 경계 정밀도 손실 |
| 법선·상대 위치 입력, 다중 스케일, graph cut 각각의 효과를 ablation으로 분리 | 고정 15-class semantic이라 결손치·과잉치·유치 혼합 치열에서 번호 체계가 깨질 수 있음 |
| 결손치·브래킷·separator 사례를 정성적으로 제시 | 제3대구치 제외(14개 치아). 평가 지표에 경계 거리(HD)가 원 논문에 있는지 원문 미확인 |

**재현성**: 코드 ☑ (MIT, [Tai-Hsien/MeshSegNet](https://github.com/Tai-Hsien/MeshSegNet); 저작권 표기 Chunfeng Lian & Tai-Hsien Wu. README에 "partially powered by SOVE Inc." 표기) · 가중치 ◐ (원판 15-class 상·하악 체크포인트는 git 이력에만 남음; 현재 기본 제공은 Teeth3DS로 학습한 iMeshSegNet 체크포인트 — Teeth3DS 라이선스 CC BY-NC-ND 4.0을 따른다고 README 명시, 상업 이용 불가 주의) · 데이터 ☐ (원 데이터 비공개, README: "unable to provide the data").

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **기준선(baseline)으로 즉시 사용 가능**: 코드가 MIT라 사내 실험·변형이 자유롭다. 다만 현재 공개 체크포인트는 Teeth3DS(CC BY-NC-ND 4.0) 학습분이라 **연구·평가용으로만** 쓰고, 제품에 넣을 모델은 우리 데이터로 다시 학습해야 한다.
  - 15차원 cell 입력(좌표 + 법선 + 상대 위치)과 graph cut 후처리는 어떤 IOS 분할 모델에도 붙일 수 있는 검증된 구성요소다. 특히 상대 위치 입력은 번호 부여(FDI) 단서로 효과가 있었다(Fig. 7·8).
  - 로봇 경로 계획·CBCT–IOS 정합에는 치아 crown 영역과 치은 경계가 필요하다. MeshSegNet 출력(치아별 cell 라벨)에서 바로 crown 영역을 얻을 수 있어, 정합의 대응 구조(crown surface)로 쓰는 1차 파이프라인을 빠르게 만들 수 있다.
- **주의할 점**:
  - **해상도 손실**: 1만 cell 다운샘플 후 예측 → 원본 복원 과정에서 경계가 거칠어진다. 로봇이 치은 경계(margin) 근처를 다룰 경우 원 해상도 경계 보정(예: Xu et al.의 fuzzy refinement, graph cut을 원본 mesh에서 재실행)이 필요하다.
  - **결손치·유치 혼합**: 15-class 고정 라벨은 결손이 많은 환자(우리 임상 대상일 가능성 높음)에서 번호 오류 위험이 있다. 번호가 중요하면 TSegNet 같은 centroid 기반 instance 방법이나 후처리 번호 정렬(CBCT ToothSeg의 동적계획법 같은)을 함께 고려.
  - 원 논문 데이터는 상악·소규모다(수집 기관·스캐너는 원문 미확인; 후속 TS-MDL은 UNC·OSU IRB, iTero Element 데이터). 우리 IOS 장비(제조사·해상도·스캔 범위)와 차이가 크므로 성능 수치를 그대로 기대하면 안 된다.
  - 속도: 원판은 5.33초/스캔(TS-MDL 환경)이라 실시간 용도는 무리. iMeshSegNet(0.62초)을 쓰는 편이 낫다.
- **다음 액션**:
  - [ ] 공식 저장소의 iMeshSegNet(Teeth3DS 체크포인트)를 우리 IOS 10건에 돌려 치아별 DSC·경계 HD(mm)를 측정, 다른 후보(TSegNet 재구현, 3DTeethSeg'22 상위권)와 같은 기준으로 비교 — 담당자 미정 — 기한 미정
  - [ ] 원 해상도 경계 보정 유무에 따른 치은 경계선 오차(mm) 측정 — 담당자 미정 — 기한 미정
  - [ ] 기관 구독 또는 UNC CDR 복구 후 원문 Table 수치를 이 리뷰에 채우기 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Xu et al. (TVCG 2019)](../2018/2018_Xu_ToothSegLabeling.md) | 선행 연구: 수작업 특징 + 2D CNN 다단계 방식. MeshSegNet 서론이 "국소 상관 없는 특징을 이미지처럼 취급"한다고 비판하며 end-to-end mesh 학습으로 대체 |
| [TSegNet (Cui et al., MedIA 2021)](../2020/2020_Cui_TSegNet.md) | 후속·대안: semantic 고정 라벨 대신 centroid 검출 + 치아별 분할(instance). MeshSegNet 계열이 결손치에 약하다고 지적 |
| [TSGCNet (Zhang et al., 2021)](../2021/2021_Zhang_TSGCNet.md) | 후속(Chunfeng Lian·Dinggang Shen 공저): 좌표 stream과 법선 stream을 분리한 2-stream graph 학습으로 MeshSegNet 개선 |
| [Mask-MCNet (Zanjani et al., 2021)](../2021/2021_Zanjani_MaskMCNet.md) | 동시대 대안: point cloud 기반 instance 분할 |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../2022/2022_BenHamadou_Teeth3DS.md) | 현재 공식 저장소 체크포인트의 학습 데이터(CC BY-NC-ND 4.0) |
| [3DTeethSeg'22 Challenge (2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 공개 벤치마크. 서론에서 MeshSegNet을 graph-constrained PointNet 변형으로 소개 |
| [TSegFormer (Xiong et al., 2023)](../2023/2023_Xiong_TSegFormer.md) | 후속 비교 대상: transformer 기반 IOS 분할 |
| [STSR Challenge (CBCT–IOS 정합)](../../cbct/2025/2025_STSRChallenge.md) | 응용 맥락: IOS crown 분할은 CBCT–IOS 정합의 대응 구조 |
| [ToothSeg (CBCT, 2025)](../../cbct/2025/2025_ToothSeg.md) | 대조: CBCT 치아 instance + 번호. 번호 순서를 동적계획법으로 최적화하는 후처리는 IOS semantic 방법의 번호 밀림 문제에도 참고할 만함 |
| [PointGroup (Jiang et al., 2020)](../2020/2020_Jiang_PointGroup.md) | 일반 3D instance 분할: semantic 라벨 대신 offset 기반 군집으로 instance를 만드는 접근. IOS 결손치 문제의 일반 해법 계열 |
