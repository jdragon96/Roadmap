# [ToothFairy2 Challenge] Multi-structure segmentation in CBCT volumes: The ToothFairy2 challenge

> **한 줄 요약**: MICCAI 2024 ToothFairy2 챌린지(42클래스 CBCT 다구조 분할, 학습 480 / 비공개 테스트 50) 결과 보고서다. 최종 순위표에 26팀이 올랐다. 1~3위는 모두 nnU-Net 계열에 L/R mirroring 제거, 큰 patch, 앙상블, 오검출(FP) 제거 후처리를 더한 구성이었고, 1위(Isensee·Kirchhoff, nnU-Net ResEnc ×2)는 전체 DSC 0.925를 냈다. 사후 분석에서는 치아 영역 분할보다 FDI 번호 부여가 더 어렵다는 점이 드러났다.

> ⚠ **데이터 라이선스 정정 (2026-12-10)**: 공식 다운로드 페이지([ditto.ing.unimore.it](https://ditto.ing.unimore.it/toothfairy2/))는 ToothFairy·ToothFairy2 데이터를 **CC BY-NC-SA 4.0(비상업)**으로 표기합니다. 논문과 챌린지 페이지의 CC BY-SA 표기와 다르므로, 이 리뷰의 라이선스 표기는 다운로드 페이지 기준으로 고쳤습니다. 상업적으로 쓰려면 별도 계약이 필요한지 법무 검토가 필요합니다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Federico Bolelli, Luca Lumetti, Niels van Nistelrooij (공동 1저자) 외 총 36명 · University of Modena and Reggio Emilia, Radboud UMC, Sapienza Univ. Rome, DKFZ Heidelberg, Shanghai Jiao Tong Univ., ShanghaiTech Univ., ETH Zürich, HES-SO Valais, TU Wien 등 |
| 학회/저널 · 연도 | Medical Image Analysis 112 (2026) 104095 · 2026-04-23 온라인 공개, 2026년 7월호 · Open Access (CC BY 4.0) |
| 링크 | [Paper (DOI)](https://doi.org/10.1016/j.media.2026.104095) · [Published PDF (ETH Research Collection, CC BY)](https://www.research-collection.ethz.ch/server/api/core/bitstreams/d590b82b-d84d-48e3-9303-a334e10cb670/content) · arXiv: 없음(확인 못 함) · [Code (MIT)](https://github.com/AImageLab-zip/ToothFairy) · [Data](https://ditto.ing.unimore.it/) · [Challenge / Leaderboard](https://toothfairy2.grand-challenge.org/) |
| 태스크 | 42클래스 3D semantic segmentation 챌린지와 사후 분석(치아 instance/FDI 지표, 순위 안정성) |
| 대상 구조 | 하악골(1)·상악골(2), 좌/우 IAC(3, 4), 좌/우 상악동(5, 6), 인두(7), 브리지(8), 크라운(9), 임플란트(10), FDI 치아 11–48 |
| 데이터 | ToothFairy2 · 530 볼륨(학습 480 공개: Affidea, NewTom/NTVGiMK4, 0.3 mm / 테스트 50 비공개: Radboud UMC, i-CAT Extended Field, FOV 16×22 cm, 0.4 mm를 리스케일) · 학습 데이터 CC BY-NC-SA 4.0(공식 다운로드 페이지 기준, 비상업), 사용자 등록 필요 |
| 핵심 지표 | 1위 전체 DSC 0.925 · HD95 18.869 mm · IAC: 상위 5팀 DSC 0.872–0.898, HD95 1.474–2.022 mm |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#challenge` `#MICCAI2024` `#CBCT` `#multi-class-segmentation` `#nnU-Net` `#ResEnc` `#FDI-numbering` `#ranking-stability` `#inferior-alveolar-canal`

---

## 1. 3줄 요약

1. **문제**: 1회 ToothFairy(2023)는 IAC 하나만 다뤘다. 치아, 턱뼈, 상악동, 인두, 보철물까지 한 번에 분할하는 공개 3D 벤치마크는 없었다.
2. **방법**: 42클래스 완전 3D 라벨 데이터셋으로 MICCAI 2024 챌린지를 열었다. 참가 알고리즘은 Docker로 받아 Grand Challenge AWS(T4 16 GB)에서 비공개 테스트셋 50개에 돌렸다. 순위는 클래스별 DSC/HD95 순위의 평균으로 정했다. 사후에는 치아 instance/FDI 지표(Instance F1, TP-DSC, Panoptic-DSC)와 bootstrap 순위 안정성을 추가로 분석했다.
3. **결과**: 1위 nnU-Net ResEnc 앙상블의 전체 DSC는 0.925였다. 상위 5팀 모두 IAC DSC가 약 0.89였다. 상악동과 보철물은 여전히 어렵다. 치아 Foreground-DSC는 0.95 안팎으로 높지만, FDI 번호까지 맞혀야 하는 multi-class 지표에서는 팀 간 격차가 크게 벌어졌다.

## 2. 그림으로 보는 논문

> 그림 링크는 ETH Research Collection의 출판본 PDF(CC BY) 페이지 번호(`#page=N`, 표지 1쪽 포함)로 건다. 저널 원문은 [DOI](https://doi.org/10.1016/j.media.2026.104095)에서 볼 수 있다.

### 2.1 전체 파이프라인 (다시 그리기)

**챌린지 구성**

```mermaid
flowchart LR
    A["학습 데이터 공개<br/>2024-05-02 · 480 CBCT"] --> B["Preliminary phase<br/>07-08 ~ 08-18<br/>학습셋 중 5볼륨으로 디버깅"]
    B --> C["Final phase<br/>08-01 ~ 08-18<br/>팀당 최대 2회 제출"]
    C --> D["Docker 실행<br/>Grand Challenge AWS<br/>T4 16 GB · 인터넷 차단"]
    D --> E["비공개 테스트 50<br/>Radboud · i-CAT"]
    E --> F["클래스별 DSC · HD95<br/>42 x 2 = 84 순위 + Mem · Time"]
    F --> G["클래스별 순위 평균 = 최종 순위<br/>동점 시 Mem · Time"]
    G --> H["사후 분석<br/>치아 instance/FDI 지표<br/>bootstrap 1000회 순위 안정성"]
```

**상위 3팀 파이프라인 비교 (Table 3, 4.1절)**

```mermaid
flowchart TB
    subgraph A1["1위 A: Isensee, Kirchhoff"]
        a1["nnU-Net ResEnc<br/>patch 160x320x320 · 7 stages"] --> a2["L/R mirroring off<br/>1500 epochs · 5-fold"]
        a2 --> a3["2-model ensemble<br/>서로 다른 seed"] --> a4["클래스별 CCA 크기 컷오프"]
    end
    subgraph B1["2위 B: Jiang"]
        b0["데이터 필터링<br/>480에서 65건 제외, 415건 사용"] --> b1["nnU-Net x5<br/>patch 80x160x160 · 500 epochs"]
        b1 --> b2["5-model 확률 앙상블"] --> b3["ASO: 라벨별 최소 크기 계수 학습"]
    end
    subgraph C1["3위 C: Wang"]
        c1["Stage 1 nnU-Net<br/>5개 거대 구조 · 좌우 구분 없음"] --> c2["정중시상면으로 좌우 분리<br/>RAI 재정렬"]
        c2 --> c3["Stage 2 nnU-Net<br/>치아 crop과 prior로 35클래스"] --> c4["보철 포함 스캔으로 fine-tune<br/>Tversky alpha 0.7, beta 0.3"]
    end
```

### 2.2 핵심 Figure 해설

#### Fig. 1: 참가 지역 히트맵과 챌린지 타임라인 ([원문 보기](https://www.research-collection.ethz.ch/server/api/core/bitstreams/d590b82b-d84d-48e3-9303-a334e10cb670/content#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 왼쪽은 국가별 제출 수 지도(로그 스케일), 오른쪽은 일정이다(학습 데이터 공개 5/2 → Preliminary 7/8 → Final 8/1 → 마감 8/18 → 워크숍 10/6) | 색이 밝을수록 제출이 많다 | 타임라인 기준 최종 참가 26팀, post-challenge까지 누적 303 제출. 본문 4절은 "29개 팀이 업로드, preliminary 164건, final 132건"으로 집계 시점(2025-07-31)이 다르다 |

#### Table 1 · Fig. 2 · Fig. 3: 데이터셋 비교, 샘플, 클래스 분포 ([Table 1](https://www.research-collection.ethz.ch/server/api/core/bitstreams/d590b82b-d84d-48e3-9303-a334e10cb670/content#page=4) · [Fig. 2](https://www.research-collection.ethz.ch/server/api/core/bitstreams/d590b82b-d84d-48e3-9303-a334e10cb670/content#page=5) · [Fig. 3](https://www.research-collection.ethz.ch/server/api/core/bitstreams/d590b82b-d84d-48e3-9303-a334e10cb670/content#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Table 1은 기존 데이터셋 비교(라벨 수 포함), Fig. 2는 라벨 샘플, Fig. 3은 클래스별 출현율(학습 □ vs 테스트 ○) | Fig. 3에서 같은 클래스의 □와 ○ 사이 간격이 곧 train/test 분포 차이다 | **상악동은 학습셋에서 약 10–15%에만 있다.** 익명화 과정에서 수직 FOV를 잘랐기 때문이다. 반면 테스트셋에는 대부분 있다. 상악동 성능이 낮은 이유가 이 분포 차이에 있다. 3절은 "~15%", 6.1절은 "about 10%"로 수치가 서로 다르다 |

#### Table 2 · Table 3: 최종 순위표와 상위 방법 비교 ([원문 보기](https://www.research-collection.ethz.ch/server/api/core/bitstreams/d590b82b-d84d-48e3-9303-a334e10cb670/content#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Table 2는 유효 제출 26팀의 최종 순위와 mean position(1위 4.6, 2위 4.8, 3위 5.2), Table 3은 상위 3팀의 모델, augmentation, 전·후처리, loss, 예측 라벨 수 | mean position은 84개 클래스별 순위의 평균이다. 낮을수록 좋다 | 상위 3팀이 모두 nnU-Net이다. 새 아키텍처가 아니라 **데이터 처리, 스케일 업, 후처리**에서 승부가 갈렸다 |

#### Fig. 5 · Fig. 6: 치아 사후 지표 정의 ([원문 보기](https://www.research-collection.ethz.ch/server/api/core/bitstreams/d590b82b-d84d-48e3-9303-a334e10cb670/content#page=9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 5는 예측 치아와 GT를 Dice 0.1 이상일 때 1:1로 매칭하는 방식, Fig. 6은 9가지 오류 시나리오(누락, 추가, 병합, 분할, 좌우 swap 등)에서 각 지표가 어떻게 변하는지 | 시나리오 (i) label swap에서는 Foreground-DSC가 그대로지만 multi-class 지표는 떨어진다 | 지표 하나로는 모든 오류를 잡을 수 없다. 치아 번호(FDI) 오류를 보려면 multi-class instance 지표가 필요하다 |

#### Table 4: 상위 5팀 구조 그룹별 성능 ([원문 보기](https://www.research-collection.ethz.ch/server/api/core/bitstreams/d590b82b-d84d-48e3-9303-a334e10cb670/content#page=10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 그룹(Overall, IAC, Sinus, Teeth, Jawbones, Pharynx, Others)별 DSC/HD95 mean ± std | std가 매우 크다(HD95 ±100 mm 이상). 일부 케이스에서 치아가 반대편으로 잘못 분류되는 등 극단 오차가 있다는 뜻이다 | 1위 A는 전체·치아·IAC 외 다수 그룹에서 강하다. **Jawbone은 C와 E(표준 nnU-Net)가 더 좋다.** Others의 HD95는 C만 16.670 mm로 낮다(다른 팀은 약 38–58 mm) |

#### Table 5 · Fig. 7: 치아 FDI 지표와 순위 안정성 ([원문 보기](https://www.research-collection.ethz.ch/server/api/core/bitstreams/d590b82b-d84d-48e3-9303-a334e10cb670/content#page=11))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Table 5는 Docker를 공개한 8팀을 다시 돌려 얻은 Teeth Class/Foreground DSC와 instance/multi-class 지표, Fig. 7은 bootstrap 1000회 기반 순위 분포 blob plot((a) Dice, (b) HD95, (c) 둘 다) | Fig. 7에서 blob이 클수록 그 순위가 자주 나온다는 뜻이다. ×는 median 순위, 세로선은 95% 구간이다 | Foreground-DSC는 하위 팀도 0.8–0.95 수준이다. 하지만 FDI까지 요구하는 multi-class Panoptic-DSC는 0.63–0.93으로 크게 벌어진다. 상위권 순위는 bootstrap에서도 안정적이다 |

#### Fig. 8: 정성 결과, 두 케이스 × 8팀 ([원문 보기](https://www.research-collection.ethz.ch/server/api/core/bitstreams/d590b82b-d84d-48e3-9303-a334e10cb670/content#page=12))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 좁은 FOV, 15번 임플란트와 크라운 (b) 넓은 FOV, 상악동과 브리지. 최종 순위 순으로 A, B, C, E, I, L, O, R | 왼쪽이 GT이고 오른쪽으로 갈수록 순위가 낮다 | (a) A는 임플란트만 놓쳤다. 후처리가 작은 성분을 지웠기 때문이다. B, C, E는 47번을 47과 48로 쪼갰다. (b) 상악치 위쪽 구조(상악동, 상악골)는 모든 팀이 약하다. 학습셋에 이 영역이 적기 때문이다 |

#### Fig. 9: 구조별 정성 결과, 상위 3팀 ([원문 보기](https://www.research-collection.ethz.ch/server/api/core/bitstreams/d590b82b-d84d-48e3-9303-a334e10cb670/content#page=13))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| jawbone(a–b), 하악관(c–d), 상악동(e–f), 인두 기도(g–h), 보철(i–j), 자연치(k–l)를 구조별로 한 종류씩 보여 준다 | 각 행에서 GT, A, B, C 순으로 비교한다 | **IAC 예측은 자주 끊기거나 경로가 갈라진다.** 예측된 관의 반경은 GT보다 균일하다. A는 피부 일부를 하악골로 과분할하기도 한다. 치아 오류는 split, merge, 번호 오류 세 가지이고, 모든 팀이 instance-aware하지 않은 semantic 방식을 써서 생긴다 |

**실패 사례**:
- **IAC 단절과 분기**: Fig. 9(c–d)에서 예측 하악관이 끊기거나 잘못된 경로로 갈라진다. 로봇 안전 마진 관점에서 가장 위험한 유형이다.
- **좌우 swap**: 대칭 치아의 FDI 번호를 좌우로 뒤바꾸면 해당 클래스의 HD95가 수십 mm로 튄다. Teeth HD95의 std가 ±100 mm를 넘는 원인이다.
- **치아 split과 merge**: 47번을 47과 48로 쪼개는 사례가 B, C, E에서 나왔다(Fig. 8a).
- **FOV 밖 영역**: 학습셋에서 수직 FOV가 잘려 상악동과 상악골 윗부분이 부족했다. 넓은 FOV 테스트 스캔에서 모든 팀이 실패했다.
- **보철물과 금속 아티팩트**: 크라운 누락, 브리지를 크라운으로 오분류, 임플란트를 크라운의 연장으로 오인하는 사례가 있다. 후처리가 작은 임플란트 성분을 지워 버리기도 한다.
- **인두**: 비인두(nasopharynx)를 과소분할하는 경향이 있다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

**(a) Table 4: 상위 5팀 전체(Overall) 평균 DSC (%)**

```mermaid
xychart-beta
    title "ToothFairy2 final test - Overall DSC, top 5 (Table 4)"
    x-axis ["A Isensee", "B Jiang", "C Wang", "D Gao", "E Shi"]
    y-axis "DSC (%)" 88 --> 94
    bar [92.5, 91.7, 91.1, 91.1, 90.2]
```

**(b) Table 4: 상위 5팀 IAC HD95 (mm), 낮을수록 좋음**

```mermaid
xychart-beta
    title "L/R IAC HD95 in mm, top 5 (Table 4)"
    x-axis ["A Isensee", "B Jiang", "C Wang", "D Gao", "E Shi"]
    y-axis "HD95 (mm)" 0 --> 2.5
    bar [1.606, 1.548, 1.474, 2.022, 1.557]
```

**(c) Table 5: 치아 Foreground-DSC(막대)와 Multi-class Panoptic-DSC(선) (%)**

```mermaid
xychart-beta
    title "Teeth: Foreground DSC (bar) vs multi-class Panoptic-DSC (line), Table 5"
    x-axis ["1 A", "2 B", "3 C", "5 E", "9 I", "12 L", "15 O", "18 R"]
    y-axis "Score (%)" 50 --> 100
    bar [95.8, 95.3, 95.3, 95.1, 95.4, 92.0, 88.9, 80.1]
    line [92.88, 92.05, 90.16, 89.76, 89.82, 87.32, 78.43, 62.71]
```

### 3.2 핵심 수치 표

**Table 4: 상위 5팀 그룹별 결과 (DSC / HD95 mm, mean)**. std는 생략했고 원문에는 mean ± std로 실려 있다.

| 그룹 | (A) Isensee, Kirchhoff | (B) Jiang | (C) Wang | (D) Gao | (E) Shi |
| --- | --- | --- | --- | --- | --- |
| **Overall** | **0.925** / 18.869 | 0.917 / 17.647 | 0.911 / **17.564** | 0.911 / 18.576 | 0.902 / 26.794 |
| **L/R IAC** | 0.897 / 1.606 | 0.891 / 1.548 | **0.898** / **1.474** | 0.872 / 2.022 | 0.892 / 1.557 |
| L/R Sinus | **0.891** / 33.724 | 0.813 / **30.996** | 0.837 / 38.994 | 0.836 / 37.028 | 0.886 / 49.945 |
| Teeth | **0.930** / 17.878 | 0.925 / 16.930 | 0.915 / 18.603 | 0.918 / **16.892** | 0.904 / 25.851 |
| **Jawbones** | 0.931 / 14.492 | 0.946 / 6.901 | 0.956 / **4.202** | 0.938 / 12.258 | **0.957** / 4.693 |
| Pharynx | **0.955** / **3.911** | 0.944 / 5.308 | 0.951 / 4.061 | 0.947 / 4.168 | 0.936 / 9.982 |
| Others (crown·bridge·implant) | **0.896** / 38.479 | 0.887 / 38.172 | 0.894 / **16.670** | 0.883 / 43.731 | 0.851 / 58.273 |

**Table 5: 치아 사후 지표 (Docker를 공개한 팀만)**

| 순위 · ID | Teeth Class DSC | Teeth Foreground DSC | Instance F1 | Instance Panoptic-DSC | Multi-class F1 | Multi-class TP-DSC | Multi-class Panoptic-DSC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 · A | **0.931** | **0.958** | **0.9910** | **0.9386** | **0.9795** | **0.9482** | **0.9288** |
| 2 · B | 0.925 | 0.953 | 0.9903 | 0.9308 | 0.9780 | 0.9411 | 0.9205 |
| 3 · C | 0.915 | 0.953 | 0.9780 | 0.9173 | 0.9594 | 0.9395 | 0.9016 |
| 5 · E | 0.905 | 0.951 | 0.9776 | 0.9149 | 0.9556 | 0.9395 | 0.8976 |
| 9 · I | 0.894 | 0.954 | 0.9729 | 0.9146 | 0.9525 | 0.9433 | 0.8982 |
| 12 · L | 0.883 | 0.920 | **0.9910** | 0.8894 | 0.9689 | 0.9008 | 0.8732 |
| 15 · O | 0.804 | 0.889 | 0.9614 | 0.8097 | 0.9291 | 0.8419 | 0.7843 |
| 18 · R | 0.500 | 0.801 | 0.8688 | 0.6590 | 0.7976 | 0.7872 | 0.6271 |

### 3.3 Ablation: 무엇이 효과가 있었나

챌린지 보고서라서 통제된 ablation은 없다. 아래는 팀 간 비교에서 저자들이 끌어낸 관찰이다.

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| L/R mirroring 비활성화 (A, C) | A는 mirroring을 켰을 때 성능이 떨어지는 것을 관찰했다. 정량 수치는 원문 미확인 | 좌우 대칭 구조의 좌/우 라벨을 혼동시킨다. 상위 3팀 중 둘은 mirroring을 껐고, C는 정중시상면 분할과 RAI 재정렬로 좌우 정보를 넣었다 |
| 큰 patch와 깊은 네트워크 (A: 160×320×320, 7 stages) | A가 1위. Teeth Class DSC 0.931, multi-class Panoptic 0.9288로 최고 | 거의 전체 볼륨(median 169×347×371)을 한 번에 보면 치아 번호 판단에 필요한 전역 문맥을 얻는다 |
| ResEnc vs 표준 nnU-Net | 상악동(학습셋 약 10%만 존재): A(ResEnc) 0.891 vs B, C, D 0.813–0.837 / Jawbone: A 0.931 vs C, E 0.956–0.957 | 데이터가 적은 클래스에서는 ResEnc가 유리하다. 경계가 뚜렷한 뼈는 가벼운 표준 nnU-Net이 더 낫다 |
| 학습 데이터 필터링 (B: 480 → 415) | 2위(mean position 4.8, 1위와 0.2 차이) | 노이즈 라벨 65건을 제외해 데이터의 양보다 질을 택했고, 가벼운 모델로도 1위에 근접했다 |
| 보철 클래스 전용 fine-tuning과 Tversky loss (C) | Others HD95 16.670 mm (다른 팀 38–58 mm) | Tversky(α=0.7, β=0.3)로 FP를 억제해 금속 보철의 오검출을 크게 줄였다 |
| FP 제거 후처리 (A: CCA 컷오프, B: ASO) | 상위권 공통 요소. 단독 효과는 원문 미확인 | 작은 FP 성분이 DSC/HD95를 크게 망친다. 다만 작은 임플란트처럼 진짜 성분까지 지울 위험이 있다(Fig. 8a) |

## 4. 방법 핵심

- **입력/출력**: CBCT 볼륨(.mha)을 넣고 42클래스 label map(ID 0–48, FDI 확장)을 얻는다. 추론은 Docker 컨테이너로 g4dn.xlarge(T4 16 GB, CPU 4개, RAM 16 GB) 또는 g4dn.2xlarge(T4 16 GB, CPU 8개, RAM 32 GB)에서 실행했다. 출력이 없으면 Dice 0, HD95는 볼륨 대각선 길이, 시간은 10분으로 처리한다.
- **백본**: 상위 3팀 모두 nnU-Net이다. A는 nnU-Net ResEnc ×2, B는 nnU-Net ×5, C는 2단계 nnU-Net cascade다. 하위권은 RGB 비디오 foundation model, nnU-Net이 아닌 아키텍처, 언어 결합 Transformer, multi-axial to 3D 파이프라인 등을 시도했다.
- **핵심 아이디어(우승팀 A)**:
  1. patch를 160×320×320으로 키우고 깊이를 6에서 7 stage로 늘렸다.
  2. L/R mirroring을 끄고, 1500 epoch, 5-fold CV로 학습했다.
  3. 클래스와 지표별로 CV에서 최적화한 크기 컷오프로 작은 FP를 지웠다. 제출본은 전체 학습셋에서 seed만 다르게 학습한 모델 2개의 앙상블이다.
- **손실 함수**: A와 B는 Dice + Cross-Entropy, C는 Dice + CE(1·2단계)에 2단계 fine-tuning에서 Tversky를 더했다(Table 3).
- **평가와 순위**: 클래스별 DSC와 HD95를 볼륨 평균한 뒤 지표·클래스별로 따로 순위를 매긴다(42×2). 이 순위들의 평균이 최종 순위이고, 동점이면 메모리와 시간 순위로 가른다. 이는 Maier-Hein et al.(2018)의 metric-based aggregation 권고를 따른 것이다. NSD 대신 HD95를 고른 이유로 저자들은 "IAN과 치근 사이 거리처럼 상한(upper bound)이 임상적으로 중요하기 때문"이라고 밝혔다.
- **학습 설정**: 팀마다 다르다. A의 학습 GPU와 학습 시간은 원문 미확인이다. B는 patch 80×160×160, 500 epoch, 5-fold다. C는 1단계 patch 80×160×160, 2단계 80×160×192다.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 공개 학습 데이터(480, CC BY-NC-SA)와 비공개 테스트셋(다른 기관, 다른 장비, 다른 annotator)으로 장기적이고 공정한 벤치마크를 갖췄다. post-challenge 리더보드도 계속 열려 있다 | 학습 데이터가 단일 기관·단일 장비다. 상악동은 학습셋에서 약 10–15%에만 있고, 보철물도 적으며, 인접 임플란트·크라운은 치아별로 분리되어 있지 않다 |
| 상위권 코드와 사전학습 가중치, 평가 코드를 공개했다(MIT). 우승 레시피를 바로 재현할 수 있다 | 42클래스 중 35개가 치아라서, 클래스별 순위 평균 방식에서는 **치아 성능이 순위를 지배한다**. 실제로 1위 A가 jawbone에서는 6위였다. 저자들도 그룹별 표(Table 4)를 용도별 선택 기준으로 쓰라고 권한다 |
| Foreground, instance, multi-class 지표를 분리해 "분할은 되지만 번호를 틀린다"는 실패 유형을 정량화했다 | 같은 그룹이 여러 계정으로 중복 제출한 정황이 있어 사후에 제거했다. 순위 집계가 참가 풀 구성에 민감하다는 점은 저자들도 인정한다 |
| bootstrap 기반 순위 안정성 분석까지 했다 | 치수강, 치근관, 절치관 같은 미세 구조는 없다(ToothFairy3에서 확장). 예측 불확실성 보정(calibration)도 다루지 않았다 |

**재현성**: 코드 ☑ ([AImageLab-zip/ToothFairy](https://github.com/AImageLab-zip/ToothFairy), MIT. 평가 스크립트, Docker 템플릿, 참가팀 구현) · 가중치 ☑ (본문에 "implementations of the submitted models, and their pre-trained weights"를 공개했다고 기술. 팀별 가중치 라이선스는 원문 미확인) · 데이터 ☑ (학습 480, CC BY-NC-SA, [ditto.ing.unimore.it](https://ditto.ing.unimore.it/) 등록 필요. 논문 작성 시점 다운로드 요청 1,423건. 테스트 50은 Grand Challenge 제출로만 평가)

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**
  - **우승 레시피**: nnU-Net ResEnc, patch 160×320×320, 7 stages, L/R mirroring off, 1500 epochs, 클래스별 CCA 크기 컷오프, 2-seed 앙상블. 코드와 가중치가 챌린지 저장소(MIT)에 있다. 우리 팀의 **치아·턱뼈·IAC 동시 인식 베이스라인**으로 가장 먼저 돌려 볼 후보다. 추론은 T4 16 GB 환경에서 돌아가도록 검증됐다.
  - **IAC 성능 기대치**: 상위 5팀의 IAC DSC는 0.872–0.898, HD95는 1.474–2.022 mm다. 로봇 드릴링 경로의 **안전 마진은 최소한 이 HD95 범위보다 커야 한다.** HD95는 95퍼센타일이고 Fig. 9에서 단절 사례도 보였으므로, 실제 마진은 최대 오차와 단절 검출 로직까지 포함해 정해야 한다.
  - **구조별 모델 선택**: 그룹별로 최고 팀이 다르다. jawbone은 C와 E(표준 nnU-Net) 계열, 보철 FP 억제는 C의 Tversky fine-tuning, 전체와 치아 번호는 A가 낫다. 우리 용도(IAC와 턱뼈 우선)에 맞춰 **그룹별 앙상블이나 모델 분리**를 검토할 만하다.
  - **평가 체계 차용**: 치아에는 Foreground-DSC와 multi-class instance F1/Panoptic-DSC(Fig. 5, 6)를 쓰면 번호 오류를 따로 볼 수 있다. 임플란트 식립 대상 치아 번호를 잘못 매기면 치명적이므로 FDI 정확도를 별도 지표로 관리해야 한다.
- **주의할 점**
  - **라이선스**: 데이터는 CC BY-NC-SA(상업 이용 불가, ShareAlike. 공식 다운로드 페이지 기준), 코드는 MIT다. 학습된 가중치가 CC BY-NC-SA 파생물인지에 대한 법무 판단이 필요하다. 팀별 가중치의 개별 라이선스는 원문 미확인이다.
  - **장비와 FOV 갭**: 학습은 NewTom 0.3 mm, 테스트는 i-CAT 0.4 mm다. 수직 FOV가 잘린 학습 스캔이 많아 상악 위쪽(상악동, 상악골 상부)이 약하다. 상악 임플란트용 로봇이라면 이 영역을 자체 데이터로 보강해야 한다.
  - **좌우 swap**: 상위 5팀의 치아 HD95 평균이 약 17–26 mm(Table 4)로 큰 것은 좌우 swap 같은 극단 오류 때문이다. 로봇 계획 단계에서 **좌우 일관성 검사(정중시상면 기준)**를 후처리로 넣어야 한다.
  - **후처리의 부작용**: FP 제거 컷오프가 작은 임플란트를 지운 사례가 있다. 안전 관련 클래스(IAC)에 과도한 크기 필터를 걸면 실제 구조를 지울 수 있다.
- **다음 액션**
  - [ ] 챌린지 저장소의 `ToothFairy2/algorithms`에서 1위(A) 구현과 가중치를 받아 학습 데이터 일부로 추론 재현 (담당: 미정, 기한: 미정)
  - [ ] 자체 CBCT 10~20건에 대해 IAC DSC, HD95, 최대 거리 오차, 단절 여부를 측정해 도메인 갭 정량화 (담당: 미정, 기한: 미정)
  - [ ] 치아 FDI 좌우 swap 검출 후처리(정중시상면 기준 좌우 검사) 프로토타입 (담당: 미정, 기한: 미정)
  - [ ] ToothFairy3(치수강, 절치관, 설측관 추가, 장비 추가) 공개 현황 확인 (담당: 미정, 기한: 미정)

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Segmenting Maxillofacial Structures in CBCT Volumes (Bolelli et al., CVPR 2025)](../2025/2025_Bolelli_ToothFairy2.md) | 선행 연구. 같은 ToothFairy2 데이터셋 논문. 데이터 구축과 8개 모델 벤치마크, nnU-Net plan 개선 |
| [ToothFairy Challenge (Bolelli et al., IEEE TMI 2024)](../2024/2024_Bolelli_ToothFairy.md) | 선행 연구. 1회 챌린지(MICCAI 2023, IAC 단일 클래스, 443 스캔) |
| [Deep Label Propagation for IAN (Cipriano et al., CVPR 2022)](../2022/2022_Cipriano_IANLabelPropagation.md) | 선행 연구. IAC 공개 데이터. 반자동 라벨링 초안 모델의 학습 데이터 |
| [Tooth & Alveolar Bone Segmentation (Cui et al., Nat. Commun. 2022)](../2022/2022_Cui_ToothAlveolarBone.md) | 선행 연구. 반자동 라벨링에서 치아 초안 모델의 학습 데이터로 쓰였다 |
| [Mandibular Canal Segmentation (Jaskari et al., 2020)](../2020/2020_Jaskari_MandibularCanal.md) | 선행 연구. Table 1과 2.3절의 초기 U-Net 기반 IAC 분할 |
| [ToothNet (Cui et al., CVPR 2019)](../2019/2019_Cui_ToothNet.md) | 선행 연구. bounding box 기반 치아 instance segmentation |
| [Multi-class Tooth Segmentation (Shaheen et al., 2021)](../2021/2021_Shaheen_MultiClassTooth.md) | 선행 연구. multi-class(FDI) 치아 분할, 다단계 접근 |
| [DentalSegmentator (Dot et al., 2024)](../2024/2024_Dot_DentalSegmentator.md) | 비교 대상. nnU-Net 기반 CBCT 다구조 분할 오픈 도구(관계 세부는 해당 리뷰 참조) |
| [STS Challenge (Wang et al., 2024)](../2024/2024_Wang_STSChallenge.md) | 비교 대상. 준지도 치아 분할 챌린지 |
| [STSR 2025 Challenge](../2025/2025_STSRChallenge.md) | 비교 대상. MICCAI 2025 준지도 치아·치수강 분할과 CBCT-IOS 정합 챌린지 |
| [AACN ToothSeg (2026)](./2026_AACN_ToothSeg.md) | 관련 연구. CBCT 치아 분할(관계 세부는 해당 리뷰 참조) |
