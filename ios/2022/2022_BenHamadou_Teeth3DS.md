# [Teeth3DS / Teeth3DS+] Teeth3DS: a benchmark for teeth segmentation and labeling from intra-oral 3D scans

> **한 줄 요약**: 900명 환자의 상·하악 구강 스캔(IOS) 1,800건에 치아 23,999개를 vertex 단위로 분할하고 FDI 번호까지 붙인 최초의 공개 IOS 벤치마크다. MICCAI 2022 3DTeethSeg 챌린지의 데이터셋으로 만들어졌다. 개정판(v2·v3, 제목 "Teeth3DS+")에서는 340건에 치아 랜드마크 6종을 더해 MICCAI 2024 3DTeethLand까지 포괄했다. 같은 데이터로 치른 분할 챌린지에서 1위 팀의 TSA(치아별 F1 평균)는 0.9859였다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | **v1**: Achraf Ben-Hamadou, Oussama Smaoui, Houda Chaabouni-Chouayakh, Ahmed Rekik, Sergi Pujades, Edmond Boyer, Julien Strippoli, Aurélien Thollot, Hugo Setbon, Cyril Trosset, Edouard Ladroit (11명) · **v2/v3**: Ben-Hamadou, Nour Neifar, Rekik, Smaoui, Firas Bouzguenda, Pujades, Boyer, Ladroit (8명) · Centre de Recherche en Numérique de Sfax(CRNS, SMARTS Lab, 튀니지), Udini(프랑스), Inria Grenoble/LJK(프랑스) |
| 학회/저널 · 연도 | **arXiv preprint만 있다** (2210.06094). v1 2022-10-12, v2 2024-11-11, v3 2026-01-06. journal-ref 없음, v3 comments는 "Draft". 저자 그룹 홈페이지 publication 목록에도 "arXiv 2022"로만 올라 있다. 연도 규칙(preprint면 v1 연도)에 따라 **폴더 2022가 맞다** |
| 링크 | [arXiv](https://arxiv.org/abs/2210.06094) · [v3 HTML](https://arxiv.org/html/2210.06094v3) · [v1 PDF](https://arxiv.org/pdf/2210.06094v1) · [Dataset 안내](https://crns-smartvision.github.io/teeth3ds) · [Data (OSF, 분할)](https://osf.io/xctdy/) · [Data (OSF, 랜드마크)](https://osf.io/um96h/) · [평가 코드](https://github.com/abenhamadou/3DTeethSeg_MICCAI_Challenges) · [3DTeethLand 코드 (Apache-2.0)](https://github.com/crns-smartvision/3DTeethLand) · [PyG `torch_geometric.datasets.Teeth3DS`](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Teeth3DS.html) |
| 태스크 | IOS 치아 detection(위치) + instance segmentation + FDI labeling, v2부터 치아 랜드마크 검출 추가 |
| 대상 구조 | 치아 crown(FDI 11–18, 21–28, 31–38, 41–48), 잇몸(label 0) · 랜드마크 6종(Mesial, Distal, Cusp, Inner, Outer, Facial) |
| 데이터 | 1,800 스캔 / 900명 / 치아 23,999개 · 스캐너 3종(Dentsply Primescan, 3Shape Trios3, iTero Element 2 Plus), 정확도 10–90 µm, 점 밀도 30–80 pts/mm² · 학습 1,200 / 테스트 600 · 랜드마크 340 스캔(학습 240 / 테스트 100), 랜드마크 30,536개 · OBJ + vertex별 JSON 라벨 · **라이선스 CC BY-NC-ND 4.0, 상업적 이용은 Udini와 별도 계약** |
| 핵심 지표 | 3DTeethSeg'22 최고값: TSA 0.9859(CGIP) · Exp(−TLA) 0.9924(FiboSeg) · TIR 0.9289(IGIP) / 3DTeethLand 최고: overall mAP 0.781, mAR 0.656(Radboud) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#dataset` `#benchmark` `#intraoral-scan` `#IOS` `#tooth-instance-segmentation` `#FDI-labeling` `#dental-landmark` `#MICCAI2022` `#MICCAI2024` `#CC-BY-NC-ND`

> **버전 주의**: 이 리뷰는 최신판 v3(2026-01, "Teeth3DS+")를 기준으로 하고, v1(2022-10)과 다른 점은 따로 적었다. 계획 파일명은 v1 제목을 따랐다.

---

## 1. 3줄 요약

1. **문제**: IOS 치아 분할·번호 부여 연구는 늘었지만 공개 데이터셋과 표준 평가 프로토콜이 없었다. 그래서 방법끼리 공정하게 비교할 수 없었다.
2. **방법**: 프랑스·벨기에 협력 치과에서 GDPR을 지켜 모은 900명의 상·하악 스캔 1,800건을 만들었다. 치아마다 구 형태로 잘라 UV 평면에 펼친 뒤 2D 폴리곤으로 경계를 그리고 3D로 되돌렸다. 그다음 FDI 번호를 붙였고, 임상 전문가 검수에서 걸리면 해당 단계로 되돌리는 루프를 돌렸다. 평가 지표로는 TLA(위치), TSA(분할), TIR(번호 식별)를 제안했다.
3. **결과**: 이 데이터로 치른 3DTeethSeg'22에서 상위 6팀의 TSA는 0.8886–0.9859, TIR은 0.8538–0.9289였다(v3 Table 3). 저자들은 "치아 누락 검출은 1/100 이하가 돼야 한다"며 완전 자동화까지는 아직 멀다고 결론 내렸다.

## 2. 그림으로 보는 논문

> 그림 링크는 v3 arXiv HTML 앵커와 v3 PDF 페이지(`#page=N`)로 건다. v1에만 있는 그림은 v1 PDF로 건다.

### 2.1 전체 파이프라인 (다시 그리기)

**어노테이션 파이프라인 (Fig. 1, v3 기준 9단계)**

```mermaid
flowchart LR
    A["입력 IOS mesh<br/>Primescan / Trios3 / iTero"] --> B["1. 전처리와 자세 정규화<br/>degenerate face 제거<br/>PCA로 교합면 정렬"]
    B --> C["2. 치아별 구형 crop<br/>이웃 치아와 잇몸 포함"]
    C --> D["3. UV mapping<br/>harmonic parameterization<br/>곡률 overlay"]
    D --> E["4. 2D 폴리곤으로<br/>치아 경계 수작업"]
    E --> F["5. 경계를 3D로 역투영"]
    F --> G["6. crown 추출"]
    G --> H["7. FDI 번호 부여"]
    H --> I["8. 임상 검수"]
    I -- "치아 누락" --> C
    I -- "경계 오류" --> E
    I -- "번호 오류" --> H
    I --> J["9. 랜드마크 어노테이션<br/>340 스캔, v2부터"]
    J -- "랜드마크 오류" --> J
    J --> K["최종 GT<br/>OBJ + vertex별 labels / instances JSON<br/>+ kpt JSON"]
```

**벤치마크 구성 (Table 1, 2, 3, 4)**

```mermaid
flowchart TB
    D["Teeth3DS / Teeth3DS+<br/>900명 · 1,800 스캔 · 치아 23,999개"] --> S1["분할·번호 과제<br/>학습 600명 / 1,200 스캔 / 16,004 치아<br/>테스트 300명 / 600 스캔 / 7,995 치아"]
    D --> S2["랜드마크 과제 (v2부터)<br/>170명 / 340 스캔 / 30,536 랜드마크<br/>학습 240 / 테스트 100"]
    S1 --> M1["지표: TLA, TSA, TIR<br/>MICCAI 2022 3DTeethSeg"]
    S2 --> M2["지표: mAP, mAR<br/>거리 임계값 0–3 mm, 0.1 mm 간격<br/>MICCAI 2024 3DTeethLand"]
```

### 2.2 핵심 Figure 해설

#### Fig. 1: 어노테이션 과정 ([v3 HTML](https://arxiv.org/html/2210.06094v3#S2.F1) · [v3 PDF p.4](https://arxiv.org/pdf/2210.06094v3#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| IOS 한 건이 전처리 → 치아 crop → UV mapping → 경계 주석 → 3D 역투영 → crown 추출 → FDI 라벨 → 임상 검수 → 랜드마크 주석을 거쳐 GT가 되는 과정 | 검수(8단계)에서 나가는 되돌림 화살표가 핵심이다. 누락은 2단계, 경계 오류는 4단계, 번호 오류는 7단계, 랜드마크 오류는 9단계로 돌아간다 | 3D 메쉬에서 직접 칠하지 않고 **UV 평면에 펼쳐 곡률을 보며 2D로 경계를 그린다.** 치아-잇몸 경계 품질은 이 단계의 annotator 판단에 달려 있다. v1은 8단계였고 v3에서 랜드마크 단계가 더해져 9단계가 됐다 |

#### Fig. 2 (v3) / Fig. 4 (v1): 데이터 레코드 구조 ([v3 HTML](https://arxiv.org/html/2210.06094v3#S3.F2) · [v3 PDF p.7](https://arxiv.org/pdf/2210.06094v3#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 학습/테스트 → 턱(upper/lower) → 환자 UUID 순서의 폴더 구조. 스캔은 OBJ, 라벨은 같은 이름의 JSON, 랜드마크는 `_kpt.json` | JSON의 `labels`(FDI 번호)와 `instances`(치아 인스턴스 ID) 배열 길이가 OBJ vertex 수와 같다. 0은 잇몸이다 | **vertex 단위 라벨**이라 mesh 그대로 쓸 수 있다. 다운샘플링하면 라벨을 따로 옮겨야 한다. 랜드마크는 xyz 좌표와 클래스로 주어진다 |

#### Table 1 · Fig. 3: 치아 번호별 분포와 턱당 치아 수 ([Table 1](https://arxiv.org/html/2210.06094v3#S4.T1) · [Fig. 3](https://arxiv.org/html/2210.06094v3#S4.F3) · [v3 PDF p.8–9](https://arxiv.org/pdf/2210.06094v3#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Table 1은 FDI 번호별 학습/테스트 치아 수, Fig. 3은 턱당 치아 수 분포(파이 차트, 상악 a / 하악 b) | 각 번호에서 학습:테스트가 약 2:1이 되도록 나눴다(예: 12번 888개 중 591개 학습, 66.55%) | **사랑니(18, 28, 38, 48)는 번호당 36–47개뿐이다.** 다른 번호(약 620–900개)의 5% 안팎이다. 14개 치아 턱이 가장 많다(Fig. 3과 v2 본문: 상악 53.4%, 하악 58.9%). v2 본문은 8개·9개 치아 상악이 각각 0.1%, 0.8%라고 적었다. **결손치가 많은 턱은 매우 드물다** |

#### Table 2: 랜드마크 통계 ([v3 HTML](https://arxiv.org/html/2210.06094v3#S4.T2) · [v3 PDF p.9](https://arxiv.org/pdf/2210.06094v3#page=9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 랜드마크 과제의 환자 170명, 스캔 340건(학습 240 / 테스트 100), 랜드마크 30,536개와 클래스별 개수 | Cusp가 가장 많다(상악 학습 2,583, 하악 학습 3,010). 나머지 5종은 치아당 1개씩이라 개수가 비슷하다(약 1,570–1,600) | Inner/Outer 점은 **치아가 잇몸과 만나는 경계**에 찍는다. IOS-CBCT 정합이나 치경부 기준점으로 직접 쓸 수 있는 GT다 |

#### Table 3 · Fig. 4 · Fig. 5: 3DTeethSeg 결과 ([Table 3](https://arxiv.org/html/2210.06094v3#S5.T3) · [Fig. 4](https://arxiv.org/html/2210.06094v3#S5.F4) · [Fig. 5](https://arxiv.org/html/2210.06094v3#S5.F5) · [v3 PDF p.10–12](https://arxiv.org/pdf/2210.06094v3#page=10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Table 3은 최종 6팀(CGIP, FiboSeg, IGIP, TeethSeg, OS, Radboud)의 TLA/TSA/TIR, Fig. 4는 같은 스캔에 대한 6팀 결과 비교, Fig. 5는 스캔별 TSA/TLA/TIR boxplot | Table 3의 "TLA" 열은 실제로 **Exp(−TLA)** 값이다(높을수록 좋음, 챌린지 논문 Table 2와 동일). Fig. 5에서 박스가 넓을수록 스캔 간 편차가 크다 | 팀마다 강한 지표가 다르다. 분할은 CGIP(0.9859), 위치는 FiboSeg(0.9924), 번호는 IGIP(0.9289)가 가장 높다. 저자들은 boxplot의 outlier가 "불규칙한 해부 구조나 아티팩트가 있는 어려운 임상 케이스"라고 설명한다. 세부 분석은 [3DTeethSeg'22 리뷰](../2023/2023_BenHamadou_3DTeethSeg22.md) 참조 |

#### Table 4 · Fig. 6–8: 3DTeethLand 결과 ([Table 4](https://arxiv.org/html/2210.06094v3#S5.T4) · [Fig. 6](https://arxiv.org/html/2210.06094v3#S5.F6) · [v3 PDF p.13–15](https://arxiv.org/pdf/2210.06094v3#page=13))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 6팀의 카테고리별(mesial_distal, inner_outer, cusp, facial) mAP/mAR와 overall 값, 정성 비교(Fig. 6), 스캔별 분포(Fig. 7 mAP, Fig. 8 mAR) | 거리 임계값 0–3 mm(0.1 mm 간격)에서 계산한 AP/AR의 평균이다 | 1위 Radboud도 overall mAR이 0.656이다. **mAP는 0.78 안팎이지만 mAR은 0.66 이하**라서 랜드마크를 빠뜨리는 경우가 많다. Fig. 6에서 3DIMLAND는 랜드마크가 빠지거나 엉뚱한 곳에 찍혔다 |

**실패 사례**: 이 논문은 데이터셋 논문이라 실패 분석이 짧다.
- **어려운 임상 케이스**: Fig. 5, 7, 8의 outlier를 저자들은 "irregular anatomy or artifacts"라고만 설명한다. 케이스별 원인 분석은 없다.
- **경계 불안정**: Fig. 4에 대해 "일부 방법은 어려운 영역에서 경계가 무너진다"고만 적었다. 구체적 사례는 챌린지 논문 Fig. 9에 있다.
- **랜드마크 누락**: Fig. 6에서 하위 팀은 랜드마크를 빠뜨리거나 잘못된 곳에 찍는다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

**(a) Table 1: 상악 FDI 번호별 치아 수 (학습+테스트 합계)**

```mermaid
xychart-beta
    title "Upper jaw teeth per FDI label, train + test (Table 1)"
    x-axis ["18", "17", "16", "15", "14", "13", "12", "11", "21", "22", "23", "24", "25", "26", "27", "28"]
    y-axis "Teeth" 0 --> 950
    bar [42, 622, 890, 881, 879, 834, 888, 899, 899, 897, 844, 889, 870, 890, 638, 36]
```

**(b) Table 3: 3DTeethSeg 최종 6팀. 막대 = TSA, 선 = TIR (%)**

```mermaid
xychart-beta
    title "3DTeethSeg final: TSA (bar) and TIR (line), Table 3"
    x-axis ["CGIP", "FiboSeg", "IGIP", "TeethSeg", "OS", "Radboud"]
    y-axis "Score (%)" 80 --> 100
    bar [98.59, 92.93, 97.50, 96.78, 96.93, 88.86]
    line [91.00, 92.23, 92.89, 85.38, 89.40, 87.95]
```

**(c) Table 4: 3DTeethLand 6팀. 막대 = overall mAP, 선 = overall mAR**

```mermaid
xychart-beta
    title "3DTeethLand: overall mAP (bar) and mAR (line), Table 4"
    x-axis ["Radboud", "ChohoTech", "YY-LAB", "YN-LAB", "IGIP-LAB", "3DIMLAND"]
    y-axis "Score" 0.4 --> 0.8
    bar [0.781, 0.772, 0.716, 0.648, 0.596, 0.585]
    line [0.656, 0.628, 0.616, 0.528, 0.470, 0.459]
```

### 3.2 핵심 수치 표

**데이터 구성 (Table 1, 2, 2.1절)**

| 항목 | 학습 | 테스트 | 합계 |
| --- | --- | --- | --- |
| 환자 (분할) | 600 | 300 | 900 |
| 스캔 (분할) | 1,200 | 600 | 1,800 |
| 치아 | 16,004 (상 7,933 / 하 8,071) | 7,995 (상 3,965 / 하 4,030) | 23,999 |
| 환자 (랜드마크) | 120 | 50 | 170 |
| 스캔 (랜드마크) | 240 | 100 | 340 |
| 랜드마크 | 21,394 | 9,142 | 30,536 |

환자 구성: 교정 50%, 보철 50%. 남녀 각 50%. **약 70%가 16세 미만**, 약 27%가 16–59세, 약 3%가 60세 이상.

**Table 3: 3DTeethSeg 최종 결과 (v3 표기 그대로, "TLA" 열은 Exp(−TLA))**

| 팀 | Exp(−TLA) ↑ | TSA ↑ | TIR ↑ |
| --- | --- | --- | --- |
| CGIP | 0.9658 | **0.9859** | 0.9100 |
| FiboSeg | **0.9924** | 0.9293 | 0.9223 |
| IGIP | 0.9244 | 0.9750 | **0.9289** |
| TeethSeg | 0.9184 | 0.9678 | 0.8538 |
| OS | 0.7845 | 0.9693 | 0.8940 |
| Radboud | 0.6242 | 0.8886 | 0.8795 |

**Table 4: 3DTeethLand (overall만 발췌)**

| 팀 | Overall mAP ↑ | Overall mAR ↑ |
| --- | --- | --- |
| Radboud | **0.781** | **0.656** |
| ChohoTech | 0.772 | 0.628 |
| YY-LAB | 0.716 | 0.616 |
| YN-LAB | 0.648 | 0.528 |
| IGIP-LAB | 0.596 | 0.470 |
| 3DIMLAND | 0.585 | 0.459 |

### 3.3 Ablation: 무엇이 효과가 있었나

데이터셋 논문이라 ablation은 없다. 대신 데이터 구성에서 읽히는 편향을 정리한다.

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| 사랑니 클래스 (18/28/38/48) | 번호당 36–47개로 다른 번호의 약 5% | 사랑니 번호 부여는 데이터 부족으로 약할 수밖에 없다. 실제로 [CrossTooth](../2025/2025_CrossTooth.md)는 사랑니 오분류를 주요 한계로 꼽았다 |
| 결손치 턱 | 14개 치아 턱이 과반(상 53.4%, 하 58.9%), 8–9개 치아 턱은 1% 미만 | 결손치가 많은 성인·고령 환자(임플란트 대상)는 데이터에 거의 없다. 60세 이상이 약 3%다 |
| 연령 분포 | 약 70%가 16세 미만 | 교정 환자 중심이다. 영구치 맹출 중인 혼합치열이 섞였을 가능성이 있지만 논문은 따로 분석하지 않았다(원문 미확인) |
| 스캐너 3종 | 스캐너별 분포 수치는 없음(원문 미확인) | 스캐너별 성능 차이를 분석할 수 없다 |
| v1 → v3 개정 | 분할 데이터 자체는 동일(1,800 / 23,999), 랜드마크 340건 추가 | 기존 분할 결과와 비교 가능성은 유지된다. 다만 공식 split이 두 가지(챌린지 split, Teeth3DS 공식 split, GitHub README)라서 논문마다 어느 split을 썼는지 확인해야 한다 |

## 4. 방법 핵심

- **입력/출력**: 원본 IOS mesh(OBJ)를 넣으면 vertex마다 FDI 라벨(0 = 잇몸)과 instance ID가 나온다. 랜드마크는 스캔별 JSON에 클래스와 xyz 좌표로 담긴다.
- **백본**: 해당 없음(데이터셋 논문). 참가팀 방법은 챌린지 논문에 있다.
- **핵심 아이디어**:
  1. **UV 평면 주석**: 치아 주변을 구 형태로 잘라 harmonic parameterization으로 원판에 펼친다. 곡률을 overlay한 채 2D 폴리곤으로 경계를 그린 뒤 3D로 역투영한다. 시점을 바꾸지 않고 한 화면에서 경계 전체를 볼 수 있다.
  2. **되돌림 검수 루프**: 경력 10년 이상의 교정·구강외과·근관 전문가가 검수하고, 오류 유형별로 해당 단계로 되돌린다.
  3. **치아 번호별 2:1 층화 분할**: 스캔뿐 아니라 FDI 번호 수준에서도 학습:테스트 비율을 맞췄다.
- **평가 지표 (5.1절)**:
  - **TLA**: GT 치아 중심과 가장 가까운 예측 중심 사이의 거리를 GT 치아 크기로 정규화해 평균한다(낮을수록 좋음). 예측이 없으면 치아당 패널티 5(치아 크기의 5배)를 준다. 리더보드에는 Exp(−TLA)로 보고된다.
  - **TSA**: 치아 instance별 F1(precision/recall)의 평균이다.
  - **TIR**: GT 치아 중 "가장 가까운 예측 중심이 치아 크기의 절반 이내에 있고 라벨도 같은" 비율이다.
  - **랜드마크 mAP/mAR**: 4개 카테고리(mesial/distal, cusp, inner/outer, facial)별로 0–3 mm, 0.1 mm 간격 임계값에서 AP/AR을 구해 평균한다.
- **손실 함수 / 학습 설정**: 해당 없음.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 최초의 대규모 공개 IOS 분할 벤치마크다. CrossTooth(CVPR 2025) 같은 후속 연구가 이 데이터(3DTeethSeg'22)로 평가한다 | **CC BY-NC-ND 4.0**이다. 상업적 사용과 파생 데이터 재배포가 막혀 있다 |
| vertex 단위 instance + FDI 라벨, 3개 스캐너, 교정·보철 환자를 반씩 포함한다 | 환자 약 70%가 16세 미만이고 결손치 턱은 드물다. 임플란트·보철 대상 성인 분포와 다르다 |
| 표준 지표(TLA/TSA/TIR)와 평가 코드를 공개했다. PyTorch Geometric에도 들어가 있다 | TSA는 치아별 F1이라 **치아-잇몸 경계의 mm 단위 정확도는 직접 재지 않는다.** 저자들도 v1과 챌린지 논문에서 경계 평가 필요성을 인정했다 |
| 같은 스캔에 랜드마크를 더해 분할과 랜드마크 과제를 하나의 데이터로 묶었다 | 주석자 간 일치도(inter-rater agreement)를 보고하지 않았다. 스캐너별 분포도 없다 |
|  | 4년째 arXiv preprint이고 동료 심사를 거친 출판본이 없다. 버전 간 수치가 서로 다르다(아래) |

**버전 간·내부 불일치**:
- **저자와 제목**: v1은 11명에 "Teeth3DS: a benchmark ..."다. v2/v3는 8명(Chaabouni-Chouayakh, Strippoli, Thollot, Setbon, Trosset 빠짐, Neifar, Bouzguenda 추가)에 "Teeth3DS+: An Extended Benchmark ..."다.
- **챌린지 결과 범위**: v1/v2 본문은 "TLA 45.3–96.58%, TSA 81.26–98.59%, TIR 68.36–91%"라고 쓴다. v3 Table 3은 Exp(−TLA) 62.42–99.24%, TSA 88.86–98.59%, TIR 85.38–92.89%다. v1 범위는 최종 6팀 표와 맞지 않는다(예: v1의 TIR 최댓값 91%는 CGIP 값인데 IGIP는 92.89%). 다른 제출 집합을 쓴 것으로 보이지만 출처는 원문 미확인이다.
- **TLA 표기**: v3 Table 3의 열 이름은 "TLA"인데 정의는 거리(낮을수록 좋음)다. 값은 Exp(−TLA)다.
- **랜드마크 테스트셋**: v2 본문과 데이터 사이트는 "Teeth3DS 240건 + 분할 라벨이 없는 추가 100건(비공개 테스트)"이라고 한다. v3는 "랜드마크가 달린 스캔은 모두 분할 데이터셋에 포함된다"고 한다.
- **랜드마크 결과 범위**: v3 본문은 "mAP 0.578–0.785, mAR 0.438–0.656"인데 Table 4 overall 값은 mAP 0.585–0.781, mAR 0.459–0.656이다. HTML 표의 overall 두 열 이름이 모두 "Overall mAP"로 표기돼 있다(두 번째는 mAR로 보인다).
- **랜드마크 색**: v2는 Mesial 빨강·Cusp 파랑·Inner 노랑·Outer 청록, v3는 Mesial 파랑·Cusp 빨강·Inner 청록·Outer 노랑으로 바뀌었다.
- **호스팅**: v1은 "Figshare에 올릴 예정", v2와 현재 사이트는 OSF다.
- **팀 이름**: v3는 6위 팀을 "Radboud"로 적는다. 챌린지 논문은 "Champers"(Table 1, 4.6절)와 "Chompers"(Table 2)를 섞어 쓴다.

**재현성**: 코드 ☑ (평가 스크립트 [3DTeethSeg_MICCAI_Challenges](https://github.com/abenhamadou/3DTeethSeg_MICCAI_Challenges), GitHub에 LICENSE 파일 없음 / [3DTeethLand](https://github.com/crns-smartvision/3DTeethLand), Apache-2.0 / PyG 로더) · 가중치 ☐ (데이터셋 논문. 우승팀 가중치는 챌린지 리뷰 참조) · 데이터 ☑ (OSF 공개, 별도 등록 절차는 사이트에 언급 없음. **CC BY-NC-ND 4.0, 비상업 연구·교육 용도만 허용.** 상업 연구, 상업 AI 모델 학습·평가, 제품 통합은 Udini(contact@udini.ai)의 별도 상업 라이선스가 필요하다고 GitHub README에 명시돼 있다)

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**
  - **사전 연구용 표준 데이터**: IOS 치아 instance 분할과 FDI 번호 부여 모델을 비교할 공통 기준이다. 내부 연구·프로토타입 단계에서 모델 선정과 벤치마크(TSA/TIR/TLA) 재현에 쓸 수 있다. PyG 로더로 바로 불러올 수 있다.
  - **랜드마크 GT**: Inner/Outer(치아-잇몸 경계점), Cusp, Mesial/Distal 랜드마크는 **CBCT-IOS 정합의 초기 대응점**으로 쓸 수 있다. 예를 들어 CBCT 치아 분할에서 얻은 cusp 후보와 IOS 랜드마크를 맞춰 rigid 초기값을 잡을 수 있다. 340건뿐이라 학습보다는 검증용으로 적합하다.
  - **평가 코드 재사용**: TLA/TSA/TIR 계산 스크립트를 자체 IOS 데이터 평가에 그대로 쓸 수 있다. 다만 LICENSE 파일이 없으므로 사내 재배포 전에 저자에게 확인해야 한다.
- **주의할 점**
  - **라이선스가 가장 큰 제약이다.** CC BY-NC-ND 4.0이므로 **로봇 제품에 들어갈 모델을 이 데이터로 학습하거나 평가하려면 Udini와 상업 라이선스를 따로 맺어야 한다.** ND 조건 때문에 우리가 경계를 다시 다듬거나 라벨을 추가한 파생 데이터셋도 배포할 수 없다. 공개 가중치(예: 챌린지 우승 모델)도 이 데이터로 학습됐으므로 제품 탑재 전에 법무 검토가 필요하다.
  - **환자 분포 갭**: 70%가 16세 미만 교정 환자이고 결손치 턱이 드물다. 임플란트 로봇의 대상인 **부분 무치악 성인, 보철물·임플란트가 많은 구강**에서는 성능이 떨어질 가능성이 크다. 자체 데이터로 반드시 재평가해야 한다.
  - **경계 정확도는 보장되지 않는다**: TSA(치아별 F1)가 높아도 잇몸 경계선이 mm 단위로 정확하다는 뜻은 아니다. 로봇 경로 계획에서 잇몸 경계를 안전 영역으로 쓰려면 boundary IoU나 경계 거리(mm)처럼 별도 지표를 우리가 정의해야 한다.
  - **crown만 있다**: IOS에는 치근과 치조골이 없다. 로봇 경로 계획에 필요한 치근·하치조관 정보는 CBCT 분할([ToothFairy2](../../cbct/2026/2026_Bolelli_ToothFairy2Challenge.md))과 정합해야 얻을 수 있다.
  - **split 확인**: 챌린지 split과 공식 split이 따로 있다. 논문 수치를 비교할 때는 어느 split인지부터 확인해야 한다.
- **다음 액션**
  - [ ] Udini(contact@udini.ai)에 상업 라이선스 조건(학습 가중치 사용 범위 포함) 문의 (담당: 미정, 기한: 미정)
  - [ ] OSF에서 데이터 6개 파트와 split 파일을 받아 PyG 로더로 적재, 스캐너·치아 수 분포 재집계 (담당: 미정, 기한: 미정)
  - [ ] 자체 성인 임플란트 환자 IOS 20–30건에 같은 JSON 포맷으로 라벨링해 도메인 갭 측정용 테스트셋 구성 (담당: 미정, 기한: 미정)
  - [ ] 랜드마크 340건으로 IOS 랜드마크 → CBCT 정합 초기화 실험 설계 (담당: 미정, 기한: 미정)

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [3DTeethSeg'22 Challenge (Ben-Hamadou et al., 2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 짝 논문. 이 데이터셋으로 치른 MICCAI 2022 챌린지 보고서와 참가 6팀 방법 |
| [CrossTooth (Xi et al., CVPR 2025)](../2025/2025_CrossTooth.md) | 후속 연구. 이 데이터(1,800 스캔)를 무작위 1,440/360으로 나눠 치아-잇몸 경계 분할을 평가 |
| [Xu et al. 3D Tooth Segmentation and Labeling (TVCG)](../2018/2018_Xu_ToothSegLabeling.md) | 선행 연구. 본문 참고문헌 [6]으로 인용된 초기 딥러닝 IOS 분할 |
| [MeshSegNet (Lian et al., TMI 2020)](../2020/2020_Lian_MeshSegNet.md) | 선행 연구. 본문 참고문헌 [14]로 인용된 mesh 직접 처리 방식 |
| [TSegNet (Cui et al., MedIA 2021)](../2020/2020_Cui_TSegNet.md) | 선행 연구. 중심점 예측 후 치아별 분할하는 2단계 방식. 챌린지 참가팀 중 Champers가 이 구조를 바탕으로 했고 IGIP도 중심점 손실을 따랐다 |
| [Mask-MCNet (Zanjani et al., 2021)](../2021/2021_Zanjani_MaskMCNet.md) | 선행 연구. IOS 치아 instance 분할(관계 세부는 해당 리뷰 참조) |
| [TSGCNet (Zhang et al., CVPR 2021)](../2021/2021_Zhang_TSGCNet.md) | 선행 연구. 좌표·법선 2-stream IOS 분할 |
| [TSegFormer (Xiong et al., MICCAI 2023)](../2023/2023_Xiong_TSegFormer.md) | 비교 대상. Transformer 기반 IOS 분할(평가 데이터는 해당 리뷰 참조) |
| [3DTeethSAM (Lu et al., 2025)](../2026/2026_Lu_3DTeethSAM.md) | 후속 연구. SAM2 기반 IOS 치아 분할(관계 세부는 해당 리뷰 참조) |
| [BATISNet (2025)](../2025/2025_BATISNet.md) | 후속 연구. IOS 치아 instance 분할(관계 세부는 해당 리뷰 참조) |
| [TSegAgent (2026)](../2026/2026_TSegAgent.md) | 후속 연구. IOS 치아 분할(관계 세부는 해당 리뷰 참조) |
| [ToothFairy2 Challenge (Bolelli et al., MedIA 2026)](../../cbct/2026/2026_Bolelli_ToothFairy2Challenge.md) | 비교 대상. CBCT 쪽 공개 데이터셋·챌린지. IOS-CBCT 융합 시 짝이 되는 데이터 |
| [STSR 2025 Challenge](../../cbct/2025/2025_STSRChallenge.md) | 관련 연구. CBCT 치아 분할과 CBCT-IOS 정합 챌린지 |
| [ToothSeg (2025)](../../cbct/2025/2025_ToothSeg.md) | 관련 연구. CBCT 치아 분할(관계 세부는 해당 리뷰 참조) |
