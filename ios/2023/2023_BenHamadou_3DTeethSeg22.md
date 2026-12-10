# [3DTeethSeg'22] 3DTeethSeg'22: 3D Teeth Scan Segmentation and Labeling Challenge

> **한 줄 요약**: MICCAI 2022 위성 행사로 열린 첫 IOS 치아 위치·분할·FDI 번호 부여 챌린지의 결과 보고서다. 데이터는 Teeth3DS(1,800 스캔, 학습 1,200 / 테스트 600)였다. 44팀이 예비 단계에 참가했고 10팀이 최종 단계에 제출했으며, 논문은 상위 6팀을 정리했다. 1위 CGIP(Point Transformer + PointGroup식 offset 군집 + 경계 인지 샘플링)가 종합 점수 0.9539, TSA 0.9859를 냈다. 지표별 1위는 서로 달랐다. 위치는 FiboSeg, 번호 식별은 IGIP가 가장 높았다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Achraf Ben-Hamadou, Oussama Smaoui, Ahmed Rekik 외 총 32명(주최측과 참가 6팀) · CRNS Sfax(튀니지), Udini(프랑스), Inria Grenoble/LJK, 서울대, 숭실대, UNC Chapel Hill, Univ. of Michigan, 산둥대, ShanghaiTech, 코펜하겐대, 오스템임플란트, Radboud UMC, Charité/BIH |
| 학회/저널 · 연도 | **arXiv preprint만 있다** (2305.18277, v1 2023-05-29, 개정판 없음). comments는 "29 pages, MICCAI 2022 Singapore, Satellite Event, Challenge"이고 journal-ref는 없다. 검색으로도 저널 출판본을 찾지 못했다. 연도 규칙(preprint면 v1 연도)에 따라 **폴더 2023이 맞다**(챌린지 개최는 2022) |
| 링크 | [arXiv](https://arxiv.org/abs/2305.18277) · [PDF](https://arxiv.org/pdf/2305.18277v1) · [HTML (ar5iv)](https://ar5iv.labs.arxiv.org/html/2305.18277) · [챌린지 코드·평가](https://github.com/abenhamadou/3DTeethSeg_MICCAI_Challenges) · [Grand Challenge](https://3dteethseg.grand-challenge.org/) · [Data (OSF)](https://osf.io/xctdy/) · [1위 CGIP 코드 (ToothGroupNetwork)](https://github.com/limhoyeon/ToothGroupNetwork) |
| 태스크 | IOS 치아 localization(중심점) + vertex 단위 instance segmentation + FDI labeling |
| 대상 구조 | 치아 crown(FDI 32개 번호), 잇몸(label 0) |
| 데이터 | Teeth3DS · 900명 1,800 스캔 · 학습 1,200(치아 16,004) / 테스트 600(치아 7,995) · 스캐너 3종(Primescan, Trios3, iTero Element 2 Plus) · 데이터 CC BY-NC-ND 4.0(상업 이용은 별도 라이선스) · 논문 자체 arXiv 라이선스는 CC BY-SA 4.0 |
| 핵심 지표 | 1위 CGIP Score 0.9539 · TSA 0.9859 / FiboSeg Exp(−TLA) 0.9924 / IGIP TIR 0.9289 |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#challenge` `#MICCAI2022` `#intraoral-scan` `#IOS` `#tooth-instance-segmentation` `#FDI-labeling` `#Point-Transformer` `#PointGroup` `#multi-view-rendering` `#Teeth3DS`

---

## 1. 3줄 요약

1. **문제**: IOS 치아 분할·번호 부여 방법은 많았지만 공개 데이터와 공통 평가가 없어서 방법끼리 비교할 수 없었다. 저자들은 치아 모양이 서로 닮았고, 배열이 사람마다 다르며, 총생·결손치·보철·교정장치가 있다는 점을 어려움으로 꼽았다.
2. **방법**: Teeth3DS로 3단계 챌린지(학습 → 10건 예비 평가 → Docker 제출 비공개 최종 평가)를 열었다. 평가는 위치(TLA), 분할(TSA), 번호 식별(TIR) 3개 지표로 했다. 참가 6팀의 방법은 2단계 "중심점 → crop → 분할" 계열(IGIP, OS, Champers), 점 군집 계열(CGIP), 2D 다시점 렌더링 계열(FiboSeg), voxel U-Net + Random Walker 계열(TeethSeg)로 나뉜다.
3. **결과**: 1위 CGIP의 종합 점수는 0.9539(TSA 0.9859)였다. 하지만 위치는 FiboSeg(Exp(−TLA) 0.9924), 번호는 IGIP(TIR 0.9289)가 가장 좋았다. 정성 결과에서는 치아 누락과 치아-잇몸 경계 오류가 주된 실패였다. 저자들은 다음 회차에서 경계의 정확도·매끄러움과 실행 시간을 평가하자고 제안했다.

## 2. 그림으로 보는 논문

> 그림 링크는 arXiv PDF 페이지(`#page=N`)와 ar5iv HTML 앵커로 건다.

### 2.1 전체 파이프라인 (다시 그리기)

**챌린지 구성 (2절, 3.1절, 4절)**

```mermaid
flowchart LR
    A["Teeth3DS<br/>900명 · 1,800 IOS<br/>FDI + instance GT"] --> B["Training phase<br/>1,200 스캔 + GT 공개<br/>다운로드·등록 요청 500건 이상"]
    B --> C["Preliminary test<br/>10 스캔으로 제출 점검<br/>44팀 참가"]
    C --> D["Final test<br/>Docker 제출<br/>비공개 테스트 데이터<br/>10팀 제출"]
    D --> E["지표 3종<br/>Exp(-TLA) · TSA · TIR"]
    E --> F["종합 Score<br/>세 지표 평균과 일치(검산)"]
    F --> G["상위 6팀 보고<br/>CGIP · FiboSeg · IGIP<br/>TeethSeg · OS · Champers"]
```

**상위 3팀 파이프라인 비교 (Table 1, 4.1–4.3절)**

```mermaid
flowchart TB
    subgraph A1["1위 CGIP: Lim et al. (서울대·숭실대)"]
        a1["mesh에서 FPS로 점 샘플링<br/>좌표 + 법선"] --> a2["PGM: Point Transformer<br/>semantic + 중심 offset 예측"]
        a2 --> a3["offset으로 이동한 점을<br/>DBSCAN으로 치아별 군집"]
        a3 --> a4["TCM: 치아 중심 주변 crop<br/>tooth-gingiva mask로 정제"]
        a4 --> a5["경계 근처 재샘플링 BAPS<br/>+ contrastive boundary learning"]
        a5 --> a6["최근접 점으로 전체 vertex에 전파<br/>instance 내 다수결로 FDI"]
    end
    subgraph B1["2위 FiboSeg: Leclercq et al. (UNC·Michigan)"]
        b1["PyTorch3D 다시점 렌더링<br/>법선 RGB + depth, 320 px"] --> b2["MONAI Residual U-Net<br/>34 클래스, DiceCE"]
        b2 --> b3["pixel-face 대응으로<br/>가중 다수결 투표"]
        b3 --> b4["island removal<br/>+ morphological closing"]
    end
    subgraph C1["3위 IGIP: Zhuang et al. (산둥대·ShanghaiTech)"]
        c1["32,768점 다운샘플<br/>치아-잇몸 이진 분리"] --> c2["PointNet++ 중심점 offset 회귀<br/>density peaks 군집"]
        c2 --> c3["중심점 주변 N/8 patch<br/>거리 가중치 + 곡률로 개별 치아 분할"]
        c3 --> c4["shape + position 특징으로<br/>33 클래스 분류"]
        c4 --> c5["치열궁 곡선 후처리로<br/>중복·순서 오류 교정"]
    end
```

### 2.2 핵심 Figure 해설

#### Fig. 1 · Fig. 3: 어노테이션 과정과 샘플 ([Fig. 1, PDF p.6](https://arxiv.org/pdf/2305.18277v1#page=6) · [Fig. 3, PDF p.8](https://arxiv.org/pdf/2305.18277v1#page=8) · [HTML](https://ar5iv.labs.arxiv.org/html/2305.18277#S2.F1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 1은 8단계 어노테이션(전처리 → 치아 crop → UV mapping → 경계 주석 → 3D 역투영 → crown 추출 → FDI 라벨 → 임상 검수), Fig. 3은 무작위 환자 6명의 정면·교합면 렌더링 | 검수에서 누락·경계·번호 오류가 나오면 각각 2, 4, 7단계로 되돌아간다 | 내용은 [Teeth3DS 리뷰](../2022/2022_BenHamadou_Teeth3DS.md)와 같다. 초록은 "human-machine hybrid algorithm"으로 주석했다고 쓰지만, 본문에는 기계 쪽 단계에 대한 설명이 없다 |

#### Table 1: 참가 6팀 방법 요약 ([PDF p.10](https://arxiv.org/pdf/2305.18277v1#page=10) · [HTML](https://ar5iv.labs.arxiv.org/html/2305.18277#S4.T1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 팀별 한 줄 요약(입력 표현, 단계 구성, 후처리) | 캡션은 "저자 알파벳순"이라고 하지만 실제 순서는 최종 순위순이다(Lim, Leclercq, Zhuang, Dascalu, Yong, van Nistelrooij) | 6팀 중 5팀이 **다단계** 구조다. 3D 점/메쉬 직접 처리 4팀, 2D 렌더링 2팀(FiboSeg 다시점, OS 교합면 top view)이다 |

#### Fig. 4–8: 팀별 방법 그림 ([Fig. 4 CGIP, p.11](https://arxiv.org/pdf/2305.18277v1#page=11) · [Fig. 5 FiboSeg, p.13](https://arxiv.org/pdf/2305.18277v1#page=13) · [Fig. 6 IGIP, p.15](https://arxiv.org/pdf/2305.18277v1#page=15) · [Fig. 7 TeethSeg, p.17](https://arxiv.org/pdf/2305.18277v1#page=17) · [Fig. 8 OS, p.18](https://arxiv.org/pdf/2305.18277v1#page=18))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| CGIP는 (a) FPS와 BAPS 두 번의 샘플링으로 instance 라벨을 만드는 전체 흐름과 (b) PGM/TCM 구조, FiboSeg는 렌더링 → U-Net → 투표, IGIP는 중심점 → patch 분할 → 분류 → 치열궁 후처리, TeethSeg는 voxel U-Net 거친 분할 → Random Walker 정밀화, OS는 top view HRNet 중심점 → 치아별 crop 분할 → KNN 업샘플을 보여 준다 | 각 그림에서 "치아를 먼저 찾는가(중심점), 점을 먼저 묶는가(군집), 2D로 우회하는가"를 보면 계열이 갈린다 | 6위 Champers(Radboud)는 그림이 없다. 다른 팀과 달리 **상악/하악 정보를 사전 정보로 받았고**, 7개 위치 클래스로 줄여 분류한 뒤 좌우와 사랑니를 규칙으로 복원했다 |

#### Table 2: 최종 순위표 ([PDF p.23](https://arxiv.org/pdf/2305.18277v1#page=23) · [HTML](https://ar5iv.labs.arxiv.org/html/2305.18277#S5.T2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 6팀의 Exp(−TLA), TSA, TIR, Score | Score가 클수록 높은 순위다. Exp(−TLA)는 TLA(정규화 거리, 낮을수록 좋음)를 높을수록 좋은 값으로 바꾼 것이다. 이 변환은 본문에 설명이 없다 | Score는 "2절에서 설명한 global score"라고 하지만 **2절에 정의가 없다.** 6팀 모두 Score가 세 지표의 산술 평균과 소수점 4자리까지 일치한다(예: CGIP (0.9658+0.9859+0.9100)/3 = 0.9539). 1위와 2위의 차이는 0.0059다 |

#### Fig. 9: 정성 비교 ([PDF p.24](https://arxiv.org/pdf/2305.18277v1#page=24) · [HTML](https://ar5iv.labs.arxiv.org/html/2305.18277#S5.F9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 하악 2개(a, b), 상악 2개(c, d) 샘플에 대한 GT와 5팀 결과 | 첫 행이 GT이고 아래로 순위순이다. 색은 FDI 번호다 | 시각적 순위도 정량 순위와 대체로 같다. CGIP가 가장 깔끔하다. **FiboSeg는 대부분의 치아에서 잇몸-치아 경계가 부정확하다.** 2D 렌더링 방식이라 위치(TLA)는 1위였지만 TSA는 0.9293에 그쳤다 |

**실패 사례** (Fig. 9, 5.2절):
- **치아 누락**: 여러 팀에서 나왔다. IGIP(샘플 d)와 OS(샘플 a, b)에서 특히 두드러진다. 2단계 방식은 중심점을 놓치면 그 치아 전체를 잃는다.
- **치아-잇몸 경계 부정확**: FiboSeg는 대부분의 치아, TeethSeg는 샘플 b, c, d에서 경계가 부정확하다. TeethSeg는 voxel 해상도가 메쉬보다 낮아서 생기는 문제를 Random Walker로 보정하려 했지만 경계 오류가 남았다.
- **데이터 쪽 어려운 사례**: Champers는 학습에서 교정장치 스캔 7건과 심한 부정교합 2건을 제외했다. 데이터에 이런 사례가 섞여 있다는 뜻이다. 다만 테스트셋에서 이 사례들의 성능은 따로 보고되지 않았다.
- **6위 팀의 낮은 위치 점수**: Champers의 Exp(−TLA)는 0.6242다(역산하면 평균 TLA 약 0.47). TLA는 예측이 없으면 치아당 패널티 5를 주므로 일부 스캔 실패가 원인일 수 있다. 논문에 원인 분석은 없다(원문 미확인).

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

**(a) Table 2: 최종 Score**

```mermaid
xychart-beta
    title "3DTeethSeg'22 final Score (Table 2)"
    x-axis ["CGIP", "FiboSeg", "IGIP", "TeethSeg", "OS", "Chompers"]
    y-axis "Score" 0.75 --> 1.0
    bar [0.9539, 0.9480, 0.9427, 0.9133, 0.8826, 0.7974]
```

**(b) Table 2: 지표별 비교. 막대 = TSA, 선 1 = Exp(−TLA), 선 2 = TIR**

```mermaid
xychart-beta
    title "TSA (bar), Exp(-TLA) (line 1), TIR (line 2), Table 2"
    x-axis ["CGIP", "FiboSeg", "IGIP", "TeethSeg", "OS", "Chompers"]
    y-axis "Score" 0.6 --> 1.0
    bar [0.9859, 0.9293, 0.9750, 0.9678, 0.9693, 0.8886]
    line [0.9658, 0.9924, 0.9244, 0.9184, 0.7845, 0.6242]
    line [0.9100, 0.9223, 0.9289, 0.8538, 0.8940, 0.8795]
```

### 3.2 핵심 수치 표

**Table 2: 최종 결과**

| 순위 · 팀 | 계열 | Exp(−TLA) ↑ | TSA ↑ | TIR ↑ | Score ↑ |
| --- | --- | --- | --- | --- | --- |
| 1 · CGIP (Lim et al.) | 3D 점 군집 (Point Transformer + offset + DBSCAN) | 0.9658 | **0.9859** | 0.9100 | **0.9539** |
| 2 · FiboSeg (Leclercq et al.) | 2D 다시점 렌더링 (Residual U-Net) | **0.9924** | 0.9293 | 0.9223 | 0.9480 |
| 3 · IGIP (Zhuang et al.) | 3D 중심점 → patch 분할 → 분류 | 0.9244 | 0.9750 | **0.9289** | 0.9427 |
| 4 · TeethSeg (Dascalu et al.) | voxel 3D U-Net + Random Walker | 0.9184 | 0.9678 | 0.8538 | 0.9133 |
| 5 · OS (Yong et al., 오스템임플란트) | 2D top view 중심점(HRNet) → 3D crop 분할 | 0.7845 | 0.9693 | 0.8940 | 0.8826 |
| 6 · Champers/Chompers (van Nistelrooij et al.) | Stratified Transformer 중심점 → cascade 분할 | 0.6242 | 0.8886 | 0.8795 | 0.7974 |

**참가 규모 (4절)**: 데이터 다운로드·등록 요청 500건 이상, 예비 단계 44팀, 최종 리더보드 제출 10팀, 논문 보고 6팀.

### 3.3 Ablation: 무엇이 효과가 있었나

챌린지 보고서라 통제된 ablation은 없다. 아래는 팀 간 비교에서 읽히는 경향이다(해석은 리뷰어 의견이고, 논문이 정량적으로 검증한 것은 아니다).

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| 경계 근처 재샘플링(BAPS) + contrastive boundary learning (CGIP) | TSA 0.9859로 1위. 단독 효과는 원문 미확인 | IOS는 경계 근처 vertex 밀도가 높아서 FPS 샘플만으로는 경계 라벨이 흐려진다. 경계에 점을 더 뽑아 다시 추론하는 방식이 분할 정확도에 유리하다 |
| 2D 다시점 렌더링 (FiboSeg) | Exp(−TLA) 0.9924로 1위, TSA는 0.9293으로 6팀 중 5위 | 2D 투영은 치아를 놓치지 않고 찾는 데는 강하지만 3D 경계로 되돌릴 때 정밀도를 잃는다. v1 Teeth3DS 서문에서 저자들이 예상한 그대로다 |
| 치열궁 곡선 기반 번호 후처리 (IGIP) | TIR 0.9289로 1위 | 번호 오류(중복, 순서 뒤바뀜)를 치열 순서 규칙으로 고친다. 해부학적 사전 지식이 번호 식별에 효과적이다 |
| voxel 변환 + 3D U-Net (TeethSeg) | TIR 0.8538로 최하 | 메쉬를 저해상도 voxel로 바꾸면 경계와 번호 정보를 함께 잃는다 |
| 2D top view 중심점 검출 (OS) | Exp(−TLA) 0.7845 | 교합면 한 시점만으로는 중심점을 놓치기 쉽다. Fig. 9에서도 OS의 치아 누락이 보인다 |
| 위치 클래스 7개로 축소 + 상·하악 사전 정보 (Champers) | Exp(−TLA) 0.6242, TSA 0.8886 | 좌우·상하 구분을 규칙으로 복원하는 설계다. 성능 저하 원인은 원문 미확인 |

## 4. 방법 핵심

- **입력/출력**: IOS mesh(OBJ)를 넣으면 vertex마다 FDI 라벨과 instance ID가 나온다. 최종 평가는 Docker 컨테이너로 비공개 테스트 데이터에서 돌렸다. 테스트 스캔 수는 Teeth3DS split상 600건이지만 본문에서 "two testing sets"(상·하악으로 추정)라는 표현만 쓰고 최종 평가 건수를 따로 적지 않았다(원문 미확인). 실행 환경(GPU, 시간 제한)도 원문에 없다.
- **백본(1위 CGIP)**: Point Transformer. PGM은 semantic 라벨과 중심 offset을 예측하고(PointGroup과 비슷한 방식), 이동한 점을 DBSCAN으로 묶는다. TCM은 치아 중심 주변을 crop해 tooth-gingiva mask를 예측하고 PGM 결과를 정제한다.
- **핵심 아이디어(CGIP)**:
  1. **Boundary Aware Point Sampling**: 1차 예측에서 경계 근처 점을 찾아 거기서 점을 더 뽑고, 같은 네트워크를 한 번 더 돌린다.
  2. **Contrastive Boundary Learning**: 경계 양쪽 점의 특징을 서로 밀어내도록 학습한다.
  3. 샘플링하지 않은 vertex는 최근접 점의 라벨을 따르고, instance 안에서 semantic 라벨 다수결로 FDI 번호를 정한다.
- **다른 팀의 주요 설정**:
  - FiboSeg: 320 px 렌더링, 법선 RGB + depth 4채널, MONAI Residual U-Net(채널 16–256), 34 클래스(치아 32 + 잇몸 + 배경), DiceCE, AdamW lr 1e-4. 메쉬 서브샘플링을 하지 않는다.
  - IGIP: 32,768점, PointNet++ 중심점 회귀(smooth L1 + 분리 항 λ=0.2 + chamfer), density peaks 군집, patch 크기 N/8, 33 클래스 분류.
  - OS: 512×512 top view, HRNet heatmap, DBSCAN, 메쉬를 50,000 face 이하로 decimation, graph-constrained 이진 분할 + graph-cut, KNN 업샘플.
  - Champers: grid 서브샘플링, Stratified Transformer, 중심점 단계 6회와 분할 단계 2회 반복 후 IoU 0.35 이상 proposal 병합, proposal당 3,528 이웃점. 중심점 단계 500 epoch(1,191건), 분할 단계 100 epoch(1,072/119 분할).
- **평가 지표**: TLA(정규화 거리, 누락 시 치아당 패널티 5), TSA(치아 instance별 F1 평균), TIR(중심이 치아 크기 절반 이내이고 라벨까지 맞으면 정답). 리더보드는 Exp(−TLA), TSA, TIR와 그 평균(Score)을 보고한다.
- **학습 설정**: 팀마다 다르다. CGIP의 학습 하이퍼파라미터는 논문에 없다(원문 미확인). 공개 코드 README에 따르면 체크포인트는 60 epoch 학습본이다.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 첫 공개 IOS 치아 분할 챌린지다. 학습·테스트 데이터와 GT, 평가 스크립트가 모두 공개돼 이후 연구(예: CrossTooth)의 비교 기준이 됐다 | 동료 심사 출판본이 없는 preprint다. Score 정의 누락, 팀 이름 혼용 등 편집 완성도가 낮다 |
| Docker 제출과 비공개 테스트로 테스트셋 과적합을 막았다 | TSA는 치아별 F1이라 **경계의 mm 단위 정확도와 매끄러움을 재지 않는다.** 저자들도 결론에서 다음 회차 과제로 인정했다 |
| 3D 점 군집, 2D 렌더링, voxel, 2단계 crop 등 서로 다른 계열을 같은 데이터에서 비교했다 | 실행 시간과 연산량을 평가하지 않았다. 순위 안정성(bootstrap 등)과 통계 검정도 없다 |
| 지표를 셋으로 나눠 "분할은 잘하지만 번호를 틀리는" 팀을 구분할 수 있다 | 상위 6팀만 보고했고 나머지 4팀 결과는 없다. 데이터 분포 편향(소아·교정 위주)에 대한 하위 그룹 분석도 없다 |

**내부 불일치**:
- **Score 정의 누락**: 5.1절은 "2절에서 설명한 global score"로 순위를 정했다고 하지만 2절과 3.2절에 Score 정의가 없다. 계산해 보면 세 지표의 산술 평균과 일치한다.
- **TLA와 Exp(−TLA)**: TLA는 거리(낮을수록 좋음)로 정의했는데 표에는 변환 설명 없이 Exp(−TLA)가 실려 있다.
- **팀 이름**: 6위 팀이 Table 1과 4.6절에서는 "Champers", Table 2와 GitHub 리더보드에서는 "Chompers", Teeth3DS+ v3에서는 "Radboud"다.
- **Table 1 정렬**: 캡션은 "저자 알파벳순"인데 실제로는 순위순이다.
- **Fig. 9**: 캡션은 "global ranking 순서"라고 하지만 6팀 중 5팀만 실려 있다(6위 없음). 본문은 이 샘플을 "validation dataset"에서 뽑았다고 쓴다. 최종 평가는 비공개 테스트였으므로 어느 데이터인지 불명확하다.
- **그림 참조 오류**: 4.1.1절이 "Fig. 1(b)"를 가리키지만 맞는 그림은 Fig. 4(b)다.
- **데이터 호스팅**: 본문은 Figshare라고 하지만 현재 공식 다운로드는 OSF(osf.io/xctdy)다.
- **주석 방식**: 초록의 "human-machine hybrid algorithm"과 달리 본문은 수작업 + 임상 검수 과정만 설명한다.

**재현성**: 코드 ☑ (평가 스크립트와 참고 Docker 제출 예시는 [챌린지 저장소](https://github.com/abenhamadou/3DTeethSeg_MICCAI_Challenges)에 있다. GitHub에 LICENSE 파일 없음. 1위 CGIP는 [ToothGroupNetwork](https://github.com/limhoyeon/ToothGroupNetwork)로 공개했고 LICENSE 파일은 없다. 나머지 5팀은 논문에 코드 링크가 없다(원문 미확인)) · 가중치 ☑ (CGIP만 확인. README의 `challenge_branch`에 챌린지 제출 체크포인트, Google Drive에 재학습 체크포인트가 있다) · 데이터 ☑ (Teeth3DS, OSF. CC BY-NC-ND 4.0, 상업 이용은 Udini 별도 라이선스)

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**
  - **1위 CGIP 코드와 가중치**: ToothGroupNetwork는 학습·추론 코드와 체크포인트를 공개한 유일한 상위팀 구현이다. 같은 저장소에 TSegNet 등 비교 모델 학습 설정도 들어 있다. 우리 팀의 **IOS 치아 instance 분할 베이스라인**으로 가장 먼저 돌려 볼 후보다.
  - **설계 교훈**: 경계 근처 재샘플링(CGIP)과 치열궁 기반 번호 후처리(IGIP)는 모델과 독립적으로 붙일 수 있는 모듈이다. 로봇 쪽에서 중요한 것은 (1) 잇몸 경계 정확도와 (2) 번호를 틀리지 않는 것이므로 두 모듈을 함께 검토할 만하다.
  - **평가 체계 차용**: TLA/TSA/TIR를 그대로 쓰되, 저자들이 빠졌다고 인정한 **경계 지표(boundary IoU, 경계선 평균·최대 거리 mm)**와 **추론 시간**을 우리 쪽에서 추가해야 한다.
- **주의할 점**
  - **라이선스**: 데이터는 CC BY-NC-ND 4.0이다. 상업 제품용 모델 학습에는 Udini와 별도 계약이 필요하다. ToothGroupNetwork와 챌린지 저장소에는 LICENSE 파일이 없으므로 기본적으로 저작권자 허락 없이 재사용·재배포할 수 없다. 사내 제품에 쓰려면 저자(서울대 CGIP 팀)에게 라이선스를 문의해야 한다. 공개 체크포인트는 Teeth3DS로 학습됐으므로 데이터 라이선스 문제도 함께 따라온다.
  - **지표 해석**: 1위 TSA 0.9859는 "치아별 F1"이다. **잇몸 경계선이 몇 mm 정확한지는 알 수 없다.** CBCT-IOS 정합이나 경로 계획에서 경계 오차를 안전 마진으로 쓰려면 자체 측정이 필요하다.
  - **치아 누락 위험**: 2단계(중심점 → crop) 방식은 중심점을 놓치면 치아 전체를 잃는다(Fig. 9). 로봇 계획 단계에서는 **검출된 치아 수와 FDI 연속성 검사**(빠진 번호가 실제 결손인지 검출 실패인지)를 후처리로 넣어야 한다.
  - **도메인 갭**: 데이터의 약 70%가 16세 미만 교정 환자다. 상위팀 성능이 임플란트 대상 성인(결손치, 보철물, 임플란트 지대주)에서도 유지되는지는 검증되지 않았다.
  - **국내 산업 참고**: 5위 OS 팀은 오스템임플란트다. 임플란트 업계에서도 IOS 치아 분할을 직접 개발하고 있다는 신호다.
- **다음 액션**
  - [ ] ToothGroupNetwork `challenge_branch` 체크포인트로 Teeth3DS 테스트 split에서 TSA/TIR 재현 (담당: 미정, 기한: 미정)
  - [ ] 같은 모델을 자체 성인 IOS 20–30건에 돌려 TSA, boundary IoU, 경계 거리(mm), 치아 누락률 측정 (담당: 미정, 기한: 미정)
  - [ ] CGIP 팀에 코드·가중치 라이선스 문의, Udini에 데이터 상업 라이선스 문의 (담당: 미정, 기한: 미정)
  - [ ] FDI 연속성·좌우 일관성 검사 후처리(IGIP식 치열궁 곡선) 프로토타입 (담당: 미정, 기한: 미정)

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Teeth3DS / Teeth3DS+ (Ben-Hamadou et al., 2022)](../2022/2022_BenHamadou_Teeth3DS.md) | 짝 논문. 이 챌린지의 데이터셋 논문 |
| [CrossTooth (Xi et al., CVPR 2025)](../2025/2025_CrossTooth.md) | 후속 연구. 이 챌린지 데이터로 1위 CGIP 방법(ToothGroupNet)과 비교해 mIoU +2.3, boundary IoU +5.7 |
| [TSegNet (Cui et al., MedIA 2021)](../2020/2020_Cui_TSegNet.md) | 선행 연구. Champers가 "largely inspired"라고 밝힌 2단계 구조, IGIP 중심점 손실의 출처 |
| [PointGroup (Jiang et al., CVPR 2020)](../2020/2020_Jiang_PointGroup.md) | 선행 연구. 1위 CGIP의 PGM이 따른 offset 이동 + 군집 방식 |
| [MeshSegNet (Lian et al., TMI 2020)](../2020/2020_Lian_MeshSegNet.md) | 선행 연구. OS 팀이 개선해 쓴 graph-constrained learning module과 graph-cut 정제의 출처 |
| [Mask-MCNet (Zanjani et al., 2021)](../2021/2021_Zanjani_MaskMCNet.md) | 선행 연구. 1.4절에서 소개한 Monte Carlo RPN + Mask R-CNN식 IOS instance 분할 계열(관계 세부는 해당 리뷰 참조) |
| [Xu et al. 3D Tooth Segmentation and Labeling (TVCG)](../2018/2018_Xu_ToothSegLabeling.md) | 선행 연구. 1.4절에서 소개한 다단계 CNN 방식 |
| [TSGCNet (Zhang et al., CVPR 2021)](../2021/2021_Zhang_TSGCNet.md) | 관련 연구. 좌표·법선 2-stream IOS 분할(본문 1.4절의 TSGCN은 Zhao et al. TMI 2022로, 별개 논문) |
| [TSegFormer (Xiong et al., MICCAI 2023)](../2023/2023_Xiong_TSegFormer.md) | 후속 연구. Transformer 기반 IOS 분할(관계 세부는 해당 리뷰 참조) |
| [3DTeethSAM (Lu et al., 2025)](../2026/2026_Lu_3DTeethSAM.md) | 후속 연구(관계 세부는 해당 리뷰 참조) |
| [BATISNet (2025)](../2025/2025_BATISNet.md) | 후속 연구(관계 세부는 해당 리뷰 참조) |
| [TSegAgent (2026)](../2026/2026_TSegAgent.md) | 후속 연구(관계 세부는 해당 리뷰 참조) |
| [SoftGroup (Vu et al., CVPR 2022)](../2022/2022_Vu_SoftGroup.md) | 관련 연구. PointGroup 계열 일반 3D instance 분할. CGIP의 군집 단계를 개선할 후보 |
| [Mask3D (Schult et al., ICRA 2023)](../2023/2023_Schult_Mask3D.md) | 관련 연구. query 기반 일반 3D instance 분할(관계 세부는 해당 리뷰 참조) |
| [ToothFairy2 Challenge (Bolelli et al., MedIA 2026)](../../cbct/2026/2026_Bolelli_ToothFairy2Challenge.md) | 비교 대상. CBCT 쪽 챌린지. 순위 안정성 분석과 instance/FDI 지표 설계가 이 논문보다 정교하다 |
| [STSR 2025 Challenge](../../cbct/2025/2025_STSRChallenge.md) | 관련 연구. CBCT 치아 분할과 CBCT-IOS 정합 챌린지 |
| [ToothSeg (2025)](../../cbct/2025/2025_ToothSeg.md) | 관련 연구. CBCT 치아 분할(관계 세부는 해당 리뷰 참조) |
