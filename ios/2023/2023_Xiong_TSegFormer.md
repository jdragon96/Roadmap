# [TSegFormer] TSegFormer: 3D Tooth Segmentation in Intraoral Scans with Geometry Guided Transformer

> **한 줄 요약**: IOS mesh를 point cloud(10,000점)로 바꿔 EdgeConv 점 임베딩 + self-attention 4층 encoder로 치아 간 장거리 관계를 학습하고, 치아/치은 이진 보조 head와 새로 정의한 "point curvature" 상위 40% 점에 집중하는 geometry-guided focal loss를 더해, 16,000 스캔 자체 데이터에서 mIoU 94.34 · DSC 96.01(Point Transformer 대비 +1.04 / +0.71)을, 외부 200건 임상 평가에서 실패율 24.0%(차순위 DCNet 45.5%)를 보고했다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Huimin Xiong\*, Kunle Li\*, Kaiyuan Tan\* (공동 1저자) 외 6명 (Yang Feng, Joey Tianyi Zhou, Jin Hao, Haochao Ying, Jian Wu, Zuozhu Liu†) · ZJU-UIUC Institute(Zhejiang University), Zhejiang University 구강의학원(Stomatology Hospital), Zhejiang University 공중보건대학, Angelalign Research Institute(Angel Align Inc., 투명교정 회사), A\*STAR CFAR·IHPC(싱가포르), ChohoTech Inc.(항저우) |
| 학회/저널 · 연도 | MICCAI 2023 (LNCS, pp. 421–432, DOI 10.1007/978-3-031-43987-2_41, Springer 온라인 2023-10-01, Crossref 기준). arXiv 2311.13234 v1 2023-11-22(학회 후 게시, 주석 "MICCAI 2023, STAR (Student Travel) award"). LNCS 권 번호는 **원문 미확인**. 선행 preprint: "TFormer: 3D Tooth Segmentation in Mesh Scans with Geometry Guided Transformer", arXiv 2210.16627 (2022-10-29, 같은 그룹, 같은 아이디어, arXiv가 텍스트 중복을 표시) |
| 링크 | [Paper (Springer DOI)](https://doi.org/10.1007/978-3-031-43987-2_41) · [arXiv](https://arxiv.org/abs/2311.13234) · [arXiv HTML](https://arxiv.org/html/2311.13234v1) · [선행 TFormer arXiv](https://arxiv.org/abs/2210.16627) · [Code](https://github.com/huiminxiong/TSegFormer) (MIT) · Data: 없음(비공개, 저장소 README도 데이터 출처를 밝히지 않음) · 학습 가중치: 없음 |
| 태스크 | IOS 치아 semantic segmentation, 33 class(FDI 영구치 32개 + 치은). 점 단위 예측 후 원 mesh 면으로 복원 |
| 대상 구조 | 치관(치아 32개, 사랑니 포함) + 치은. 유치 class 없음 |
| 데이터 | 자체 16,000 IOS mesh(전악궁, 면 100,000–350,000개, 2018–2021 중국 수집, 상·하악 균등, 전문가 라벨). 사랑니 포함 39.8%, 결손치 16.8%. 학습 12,000 / 검증 2,000 / 테스트 2,000. 외부 임상 평가셋 200건(복잡 사례). 스캐너 기종·해상도 분포는 SM Table 2에 있다고 하나 SM은 **원문 미확인**. 비공개 |
| 핵심 지표 | 테스트셋 전체: mIoU 94.34 · DSC 96.01 · Acc 97.97 (Table 1). 외부 200건: 임상 기준 성공 152 / 실패 48, 실패율 24.0%, 200건 추론 23.15 s (Table 5) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#IOS` `#point-cloud` `#tooth-segmentation` `#FDI-numbering` `#transformer` `#EdgeConv` `#curvature` `#focal-loss` `#multi-task` `#large-scale-dataset` `#MICCAI2023`

---

## 1. 3줄 요약

1. **문제** — 기존 IOS 치아 분할(MeshSegNet, TSGCNet, DCNet)은 치아-치아·치아-치은 경계에서 자주 틀려 시간이 걸리는 후처리(경계 smoothing)가 필요하고, 밀집·맹출 이상 같은 어려운 사례에서 불안정하며, 적은 데이터로만 평가되었다.
2. **방법** — 점 임베딩(EdgeConv)으로 지역 기하를, self-attention encoder로 치아 간 전역 관계를 잡는 3D transformer. 여기에 (a) 치아/치은 이진 보조 head와 (b) 이웃 normal 각도로 정의한 point curvature 상위 r=40% 점에 focal loss를 거는 geometry-guided loss를 더해 후처리 없이 경계를 다듬는다.
3. **결과** — 2,000 테스트 스캔에서 mIoU 94.34 / DSC 96.01로 7개 baseline 모두를 상·하악 모든 지표에서 앞섰고(Table 1), 학습 500건만으로도 12,000건으로 학습한 PointNet++·MeshSegNet·TSGCNet을 넘었다(Table 4). 외부 200건 임상 평가 실패율 24.0%.

## 2. 그림으로 보는 논문

> arXiv HTML 버전의 figure anchor(`#S1.F1` 등)로 링크했다. 표는 arXiv PDF 페이지(`#page=N`)로 링크했다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: IOS mesh<br/>면 100k–350k개"] --> B["면 무게중심 = 점<br/>point cloud P~"]
    B --> C["학습: 10,000점 다운샘플<br/>추론: P~를 10,000점 묶음으로 나눠<br/>ceil(N~/N)회 추론"]
    C --> D["점마다 8-d 입력<br/>xyz 3 + 면 normal 3<br/>Gaussian curvature 1 + point curvature 1"]
    D --> E["Point embedding<br/>linear 2층 + EdgeConv 2층"]
    E --> F["Encoder<br/>self-attention 4층 + linear"]
    V["category vector<br/>상악 / 하악 2-d"] --> G["전역 feature<br/>linear(V) + max pool + avg pool"]
    F --> G
    F --> H["점 feature + 전역 feature concat"]
    G --> H
    H --> M["Main head MLP<br/>33-class (FDI 32 + 치은)"]
    H --> X["Auxiliary head MLP<br/>2-class (치아 / 치은)"]
    M --> L1["L_seg: CE"]
    X --> L2["L_aux: CE, 가중치 1"]
    M --> L3["L_geo: point curvature 상위 40% 점<br/>focal loss gamma 2, 가중치 0.001"]
    M --> O["출력: 점 예측을 원 mesh 면에 매핑<br/>후처리 없음"]
```

학습 흐름(손실 3개)과 추론 흐름(main head만 사용, 원 mesh로 매핑)이 Fig. 1에서 색이 다른 화살표로 구분되어 있다. 보조 head는 학습 신호로만 쓰인다.

### 2.2 핵심 Figure 해설

#### Fig. 1 — TSegFormer 파이프라인 ([원문 보기](https://arxiv.org/html/2311.13234v1#S1.F1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Pre-processing Module(입력 변환 → 다운샘플 → feature 추출) → Point Embedding → Encoder → Segmentation Heads(Auxiliary / Main) → Loss Module(L_aux, L_geo, L_seg) → Inference Module(점 예측 → mesh 매핑) | 분홍 화살표 = 학습 흐름, 초록 화살표 = 추론 흐름. 아래 확대 상자가 encoder 내부(self-attention 4개 → Conv1D → h_p, MP·AP와 category vector → h_g) | 구조 자체는 PCT/DGCNN류 점 transformer에 가깝고, 치과 특화 요소는 **입력 curvature, 상·하악 category vector, 보조 head, geometry-guided loss** 네 가지다 |

#### Fig. 2 — 곡률 정의별 시각화와 성능 ([원문 보기](https://arxiv.org/html/2311.13234v1#S2.F2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) mean curvature, (b) Gaussian curvature, (c) 제안 point curvature를 치아 모델에 색으로 표시, (d) 각 곡률로 L_geo의 hard point를 골랐을 때의 mIoU / DSC (2,000건 데이터셋) | (c)에서 빨간 점이 교두 끝과 치아 경계에 몰려 있다. (d) 막대: mean 90.11 / 92.47, Gaussian 90.30 / 92.57, **point 91.25 / 93.49**, 곡률 없음 90.71 / 93.01 (막대 위 숫자 판독) | 기존 곡률로 hard point를 고르면 **곡률을 안 쓴 것보다 나쁘다**. point curvature(이웃 normal 각도 평균)만 경계를 깔끔하게 짚어 L_geo가 효과를 낸다 |

#### Fig. 3 — 어려운 사례 정성 비교 ([원문 보기](https://arxiv.org/html/2311.13234v1#S3.F3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Case 1 결손치 + 사랑니, Case 2 치아 사이 공간(spacing), Case 3 사랑니 + 맹출 이상, Case 4 밀집 치열에서 DGCNN, Point Transformer, TSGCNet, DCNet, TSegFormer, GT 비교 | 각 행 오른쪽 작은 확대 상자가 오류 부위. 색 = FDI 번호 | baseline은 오분류를 내거나 사랑니 하나를 통째로 놓치고(본문 3.4), TSegFormer는 경계가 더 매끄럽다. 다만 한 사례씩만 보여준 선택된 예시다 |

**실패 사례**: 본문 Fig. 3은 성공 사례 위주다. 실패 사례는 보충자료 SM Fig. 4에 있다고 하며, 본문은 실패 유형을 "결손치, 맹출된 사랑니, 함몰된 치은·치조골 부위"로 요약한다. 정량적으로는 외부 복잡 사례 200건 중 48건(24.0%)이 치과의사 위원회의 임상 기준을 통과하지 못했다(Table 5). SM 본문은 **원문 미확인**(Springer 보충자료에 접근하지 못함).

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

테스트셋 전체 mIoU (Table 1):

```mermaid
xychart-beta
    title "Table 1 테스트셋 전체 mIoU (%)"
    x-axis ["PointNet++", "TSGCNet", "MeshSegNet", "PVT", "DCNet", "DGCNN", "Point Transformer", "TSegFormer"]
    y-axis "mIoU (%)" 75 --> 100
    bar [82.57, 80.85, 83.87, 91.6, 92.02, 93.15, 93.3, 94.34]
```

외부 200건 임상 평가, 실패율 (Table 5):

```mermaid
xychart-beta
    title "Table 5 외부 200건 임상 실패율 (%)"
    x-axis ["TSGCNet", "MeshSegNet", "Point Transformer", "DCNet", "TSegFormer"]
    y-axis "clinical error rate (%)" 0 --> 100
    bar [92.5, 67.5, 51.5, 45.5, 24.0]
```

학습 데이터 양에 따른 TSegFormer 전체 mIoU (Table 4). 2,000건 이후 증가폭이 급격히 줄어든다:

```mermaid
xychart-beta
    title "Table 4 학습 스캔 수별 mIoU (%)"
    x-axis ["500", "1,000", "2,000", "4,000", "8,000", "12,000"]
    y-axis "mIoU (%)" 85 --> 96
    line [87.86, 91.78, 93.15, 93.93, 94.09, 94.34]
```

### 3.2 핵심 수치 표

지표: mIoU, DSC, Acc(점/면 단위 정확도). 거리 지표(HD, mm)와 instance 단위 지표(치아 검출 F1 등)는 없다. 원 해상도로 예측할 수 없는 baseline은 TSegFormer와 같은 추론 방식(10,000점 묶음 반복)을 적용했고, 나머지는 원래 추론 방식을 썼다고 한다.

Table 1 — 테스트셋 (캡션: "Tested on 1,000 patients"):

| 방법 | 하악 mIoU | 하악 DSC | 하악 Acc | 상악 mIoU | 상악 DSC | 상악 Acc | 전체 mIoU ↑ | 전체 DSC ↑ | 전체 Acc ↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PointNet++ | 81.11 | 85.33 | 94.96 | 83.89 | 87.12 | 96.28 | 82.57 | 86.27 | 95.65 |
| DGCNN | 92.41 | 94.49 | 97.68 | 93.82 | 95.61 | 98.01 | 93.15 | 95.08 | 97.85 |
| Point Transformer | 92.61 | 94.83 | 97.55 | 93.93 | 95.72 | 98.06 | 93.3 | 95.3 | 97.81 |
| PVT | 90.66 | 93.59 | 96.64 | 92.46 | 94.72 | 97.44 | 91.6 | 94.19 | 97.06 |
| MeshSegNet | 82.21 | 86.55 | 91.98 | 85.37 | 89.28 | 93.72 | 83.87 | 87.98 | 92.90 |
| TSGCNet | 80.71 | 85.23 | 92.78 | 80.97 | 85.28 | 93.86 | 80.85 | 85.25 | 93.34 |
| DCNet | 91.18 | 93.89 | 97.11 | 92.78 | 95.18 | 97.44 | 92.02 | 94.57 | 97.28 |
| **TSegFormer** | **93.53** | **95.36** | **97.72** | **95.07** | **96.60** | **98.20** | **94.34** | **96.01** | **97.97** |

Table 5 — 외부 복잡 사례 200건 임상 평가(5년 이상 경력 치과의사 위원회 판정):

| 방법 | 성공 ↑ | 실패 ↓ | 실패율 (%) ↓ | 파라미터 ↓ | 200건 추론 (s) ↓ |
| --- | --- | --- | --- | --- | --- |
| MeshSegNet | 65 | 135 | 67.5 | 1.81M | 128.56 |
| TSGCNet | 15 | 185 | 92.5 | 4.13M | 31.40 |
| Point Transformer | 97 | 103 | 51.5 | 6.56M | 437.21 |
| DCNet | 109 | 91 | 45.5 | **1.70M** | **5.79** |
| **TSegFormer** | **152** | **48** | **24.0** | 4.21M | 23.15 |

"임상 기준"의 구체적 정의(어떤 오류를 실패로 보는지)는 본문에 없다(**원문 미확인**). 추론 하드웨어도 본문에 없다.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 2 (전체 mIoU / DSC / Acc). 행별 체크 표시는 PDF 좌표로 열을 확인했다:

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| 둘 다 없음 (L_geo ✗, 보조 head ✗) | 93.15 / 95.01 / 97.67 | 기준 |
| 보조 head만 추가 | 93.54 / 95.37 / 97.74 (+0.39 mIoU) | 치아-치은 경계 교정 |
| L_geo만 추가 | 93.51 / 95.33 / 97.71 (+0.36 mIoU) | 고곡률(경계) 점 집중 |
| 둘 다 (최종) | 93.77 / 95.51 / 97.87 (+0.62 mIoU) | 효과가 부분적으로 겹쳐 단순 합보다 작다 |
| 곡률 종류 교체 (Fig. 2d, 2,000건) | point 91.25 → mean 90.11 / Gaussian 90.30 / 없음 90.71 (mIoU) | 잘못된 곡률은 오히려 해롭다 |
| DCNet에 L_geo 추가 (Table 3) | DCNet 89.32 / 92.31 / 96.46 → 90.75 / 93.47 / 96.82 (+1.43 mIoU) | L_geo는 다른 모델에도 붙일 수 있는 범용 손실 |
| 학습 데이터 500 → 12,000건 (Table 4) | 87.86 → 94.34 mIoU | 500건으로도 PointNet++·MeshSegNet·TSGCNet(12,000건 학습)을 넘는다. 2,000건(93.15)이면 거의 모든 baseline 수준 |
| 점 임베딩 구조 (SM Table 1) | 본문 서술만: 순수 MLP가 최악, EdgeConv + linear 조합이 최고 | 수치는 **원문 미확인** |

**표 간 불일치 메모**:
- Table 2의 최종 모델(93.77 / 95.51 / 97.87)이 Table 1·4의 TSegFormer(94.34 / 96.01 / 97.97)와 다르다. Ablation의 학습 데이터 크기나 설정이 다른 것으로 보이나 서술이 없다.
- Table 3의 DCNet(89.32 mIoU)도 Table 1의 DCNet(92.02)과 다르다. 역시 설정 서술이 없다.
- Table 1 캡션은 "1,000 patients"인데 테스트셋은 2,000 스캔이다. 환자당 상·하악 2 스캔이라면 맞지만 본문에 명시되지 않았다.
- 면 수가 서론에서는 "100,000–400,000", 3.1절에서는 "100,000–350,000"이다.

## 4. 방법 핵심

- **입력/출력**: mesh 면 무게중심을 점으로 쓴 point cloud. 학습 시 10,000점 샘플, 추론 시 전체 점을 10,000점 묶음으로 나눠 ceil(N~/N)회 돌린 뒤 원 mesh 면에 매핑. 점마다 8-d(xyz, 면 normal, Gaussian curvature, point curvature). 출력은 점/면별 33-class.
- **백본**: point embedding(linear 2층 + EdgeConv 2층) + self-attention 4층 encoder + linear. 상·하악을 알려주는 2-d category vector를 전역 feature에 넣어 악궁 혼동을 막는다.
- **핵심 아이디어**:
  1. **point curvature** m_i = (1/|K(i)|) Σ θ(n_i, n_j): 2차 이웃 K(i)와의 normal 각도(radian) 평균. 교두 끝과 치아 경계에서 크다.
  2. **geometry-guided loss**: point curvature 상위 r = 40% 점 집합 S(r)에 focal loss(γ = 2). 경계 점 hard example mining에 해당.
  3. **multi-task 보조 head**: 치아/치은 이진 분류로 치은 경계를 따로 학습.
- **손실 함수**: L_total = L_seg(CE) + 0.001 · L_geo + 1 · L_aux(CE). 하이퍼파라미터 탐색(SM Fig. 1)에서 성능이 안정적이었다고 서술.
- **학습 설정**: 상세 설정은 SM Table 4·5에 있다고 하나 **원문 미확인**. GitHub README의 실행 예는 `--epochs 200 --num_points 10000`. 의존성 python 3.7.11, torch 1.9.0+cu111. GPU 종류 **원문 미확인**. 추론 200건 23.15 s(약 0.12 s/건, 하드웨어 미기재).

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 16,000 스캔(학습 12,000)이라는 큰 규모로 7개 baseline을 같은 조건에서 비교. 다른 그룹 방법(MeshSegNet, TSGCNet)의 대규모 재현 수치를 제공 | 데이터·가중치 비공개. 중국 단일 국가, 투명교정 회사 관련 데이터라 환자군(교정 환자 편향)과 스캐너 분포가 우리와 다를 수 있다 |
| FDI 32개 + 치은을 바로 예측(상·하악 vector 포함). 후처리 없음 | **semantic 분할**이다. 같은 번호가 두 군데 나오거나 한 치아가 두 번호로 갈리는 경우를 막는 instance 단계가 없다 |
| 외부 200건에 치과의사 위원회의 임상 판정을 추가. 실패율이라는 실용적 지표 | 임상 기준 정의, 판정자 수, 맹검 여부가 본문에 없다. 거리 지표(mm)도 없다 |
| L_geo는 다른 모델에 붙여도 효과(DCNet +1.43 mIoU). 구현이 간단 | 10,000점 다운샘플 학습이라 원 해상도 경계 정밀도는 점-면 매핑에 의존 |
| 코드 MIT 라이선스 | 표 간 수치 불일치(Ablation 기준이 다름), 핵심 세부(SM)가 보충자료에만 있음. 공개 벤치마크(Teeth3DS / 3DTeethSeg'22) 결과 없음 |

**재현성**: 코드 ☑ (MIT, 학습·평가 스크립트만, 데이터 로더는 자체 데이터 형식 가정) · 가중치 ☐ · 데이터 ☐ (자체 16,000건·외부 200건 모두 비공개).

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **코드가 MIT**라 상용 로봇 소프트웨어에도 가져다 쓸 수 있다(저작권 고지 유지). 가중치가 없으므로 Teeth3DS 같은 공개 데이터나 우리 데이터로 다시 학습해야 한다.
  - **point curvature + geometry-guided loss**는 우리 모델에 바로 붙일 수 있는 작은 모듈이다. 로봇 작업에 중요한 치은 마진·인접면 경계 정밀도를 올리는 손실로 먼저 시험할 가치가 있다.
  - **데이터 양 곡선(Table 4)**: 2,000건에서 93.15, 12,000건에서 94.34로, 2,000건 이후 증가가 작다. 우리 자체 라벨링 예산을 잡을 때 "수천 건 규모면 대부분의 이득을 얻는다"는 참고 수치가 된다(다만 같은 분포 안 테스트 결과).
  - 출력이 FDI 번호라 **CBCT–IOS 정합의 치아 단위 대응**(CBCT ToothSeg의 번호별 치아 ↔ IOS의 번호별 치관)에 바로 연결할 수 있다.
- **주의할 점**:
  - semantic 분할이라 **같은 번호가 두 곳에 나오는 오류를 구조적으로 막지 못한다**. 로봇 경로 계획에 넣기 전에 번호별 연결요소 분석·순서 검사(CBCT ToothSeg의 동적계획법 같은 후처리) 같은 instance 정리 단계를 우리가 추가해야 한다.
  - 외부 복잡 사례에서 4건 중 1건이 임상 기준 실패다. 로봇 자동화에서는 실패 감지(신뢰도·번호 일관성 검사)와 사람 확인 단계가 필수다.
  - 교정 환자 데이터 중심이라 보철·임플란트·브래킷이 많은 환자군에서의 성능은 알 수 없다.
  - 경계 오차가 mm로 보고되지 않아 안전 마진 설계에는 쓸 수 없다. 우리가 직접 측정해야 한다.
- **다음 액션**:
  - [ ] TSegFormer 코드(MIT)를 Teeth3DS로 학습해 공개 벤치마크 기준 성능을 확인하고, 우리 IOS 소량에 적용해 번호 중복·누락 빈도를 측정 — 담당자 미정 — 기한 미정
  - [ ] point curvature 기반 L_geo를 우리 후보 모델(예: 공개 벤치마크 상위 모델)에 붙여 경계 mm 오차 개선 여부를 ablation — 담당자 미정 — 기한 미정
  - [ ] semantic 출력 → 치아 instance 정리(번호별 연결요소, 중복 번호 해소) 후처리 모듈 설계 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Lian et al. 2020 — MeshSegNet](../2020/2020_Lian_MeshSegNet.md) | 비교 대상: 대규모 재현에서 mIoU 83.87, 임상 실패율 67.5% |
| [Zhang et al. 2021 — TSGCNet](../2021/2021_Zhang_TSGCNet.md) | 비교 대상: 대규모 재현에서 mIoU 80.85(최하), 임상 실패율 92.5%. 원 논문(80개)의 88.99와 큰 차이 |
| [Cui et al. 2021 — TSegNet](../2020/2020_Cui_TSegNet.md) | 관련 연구로 인용(MedIA 2021): 치아 중심 기반 instance 분할. TSegFormer는 비교에 넣지 않음 |
| [Zanjani et al. 2021 — Mask-MCNet](../2021/2021_Zanjani_MaskMCNet.md) | 대조: 원 해상도 patch + instance 검출. TSegFormer는 다운샘플 + semantic |
| [Xu et al. 2019 — 3D Tooth Segmentation and Labeling](../2018/2018_Xu_ToothSegLabeling.md) | 선행 연구로 인용: 후처리로 경계를 다듬어야 했던 초기 방법 |
| [Ben-Hamadou et al. 2022 — Teeth3DS](../2022/2022_BenHamadou_Teeth3DS.md) | 공개 데이터셋: TSegFormer를 재학습·검증할 현실적 기반(이 논문은 사용하지 않음) |
| [3DTeethSeg'22 Challenge (2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 같은 해 공개 벤치마크: instance + 번호 평가. TSegFormer 결과는 여기에 없음 |
| [CrossTooth (2025)](../2025/2025_CrossTooth.md) | 후속: 경계 정밀도에 초점을 둔 IOS 치아 분할 |
| [Lu et al. 2025 — 3DTeethSAM](../2026/2026_Lu_3DTeethSAM.md) | 후속: foundation model 기반 IOS 치아 분할 |
| [TSegAgent (2026)](../2026/2026_TSegAgent.md) | 후속: 최신 IOS 치아 분할 |
| [Schult et al. 2023 — Mask3D](../2023/2023_Schult_Mask3D.md) | 일반 3D transformer instance 분할: semantic인 TSegFormer에 instance query를 더하는 방향의 참고 |
| [ToothSeg (CBCT, 2025)](../../cbct/2025/2025_ToothSeg.md) | CBCT 치아 instance + FDI. TSegFormer의 IOS 번호와 짝지으면 치아 단위 CBCT–IOS 정합 가능. 번호 순서 최적화 후처리도 참고 |
| [STSR 2025 Challenge (CBCT 분할 + CBCT–IOS 정합)](../../cbct/2025/2025_STSRChallenge.md) | 응용 맥락: CBCT–IOS 정합 과제를 다룬다. IOS 치아 번호 분할(TSegFormer류)이 정합의 대응점 후보가 될 수 있다. 라벨 방식은 대조적(적은 라벨 + semi-supervised vs 대규모 라벨) |
