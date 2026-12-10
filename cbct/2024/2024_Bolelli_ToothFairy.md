# [ToothFairy] Segmenting the Inferior Alveolar Canal in CBCTs Volumes: The ToothFairy Challenge

> **한 줄 요약**: MICCAI 2023 ToothFairy 챌린지의 설계와 결과를 정리한 논문이다. 공개 학습 데이터(CBCT 443개 중 153개 voxel 라벨)와 다른 기관·다른 장비의 비공개 테스트 50개로 하치조관(IAC) 분할을 처음 공통 벤치마크했다. 1위(nnU-Net + 신뢰도 기반 self-training)는 Dice 0.796, HD95 4.49 mm를 기록했다.

> ⚠ **데이터 라이선스 정정 (2026-12-10)**: 공식 다운로드 페이지([ditto.ing.unimore.it](https://ditto.ing.unimore.it/toothfairy2/))는 ToothFairy·ToothFairy2 데이터를 **CC BY-NC-SA 4.0(비상업)**으로 표기합니다. 논문과 챌린지 페이지의 CC BY-SA 표기와 다르므로, 이 리뷰의 라이선스 표기는 다운로드 페이지 기준으로 고쳤습니다. 상업적으로 쓰려면 별도 계약이 필요한지 법무 검토가 필요합니다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Federico Bolelli, Luca Lumetti, Shankeeth Vinayahalingam 외 총 36명 · UNIMORE(조직), Radboud University Medical Center(공동 조직, 테스트 데이터), 참가 팀(SJTU, ShanghaiTech, AGH/HES-SO, DKFZ, Osstem Implant, Sano 등) |
| 학회/저널 · 연도 | IEEE Transactions on Medical Imaging, Vol. 44, No. 4, pp. 1890–1906, **2025년 4월호**(온라인 게재 2024-12-25), DOI 10.1109/TMI.2024.3523096, PMID 40030587. 폴더는 2024로 두었지만 권호 기준 출판 연도는 2025 |
| 링크 | [Paper (IEEE Xplore, CC BY 4.0)](https://ieeexplore.ieee.org/document/10816445) · [PDF (HES-SO 저장소)](https://publications.hevs.ch/index.php/attachments/single/1895) · arXiv: 없음(검색으로 찾지 못함) · [Code (GitHub, MIT)](https://github.com/AImageLab-zip/ToothFairy) · [Challenge](https://toothfairy.grand-challenge.org/) · [Data (ditto)](https://ditto.ing.unimore.it/toothfairy) · [Docker 이미지](https://hub.docker.com/u/toothfairychallenge) |
| 태스크 | IAC binary 3D segmentation 챌린지(벤치마크 설계 + 참가 방법 비교) |
| 대상 구조 | 하치조관(IAC, 내부에 IAN·동맥·정맥 포함) |
| 데이터 | ToothFairy 데이터셋. **학습(공개)**: 443개, NewTom/NTVGiMK4, 0.3 mm, Affidea Center(Modena). sparse 2D 라벨 443개 전체, 그중 dense 3D 라벨 153개. CC BY-NC-SA 4.0(공식 다운로드 페이지 기준, 비상업), 등록 후 다운로드. **테스트(비공개)**: 50개 전부 dense 라벨, Radboudumc, i-CAT 3D Imaging System, Extended Field(FOV 지름 16 cm × 높이 22 cm), 0.4 mm |
| 핵심 지표 | 1위 Dice 0.796±0.093 · HD95 4.49±6.08 mm (Table III). 참고: 주석자 간 일치도 Dice 0.81(공개 테스트 15개) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#CBCT` `#IAC` `#IAN` `#challenge` `#benchmark` `#nnU-Net` `#semi-supervised` `#domain-shift` `#MICCAI2023` `#TMI2025`

---

## 1. 3줄 요약

1. **문제**: IAC 분할 연구는 대부분 비공개 데이터로 각자 평가해 서로 비교할 수 없었다(Jaskari, Lahoud, Usman, Chun 등, Table I). 공개 데이터는 Maxillo(Cipriano 2022) 하나뿐이었다.
2. **방법**: Maxillo를 확장한 ToothFairy 데이터셋을 공개했다(443 스캔, dense 153개. 기존 91개 중 40개를 IACAT 2.0으로 재라벨링하고 62개를 새로 라벨링). 테스트는 **다른 기관, 다른 장비**의 비공개 50개로, docker 제출 후 Grand Challenge AWS(T4 GPU)에서 실행해 Dice와 HD95 평균 순위로 순위를 매겼다.
3. **결과**: 상위 3개 방법이 Dice 0.75 이상, HD95 10 mm 미만이었다. 1위 Liu et al.은 Dice 0.796, HD95 4.49 mm다. 상위 4팀 중 3팀이 nnU-Net 기반이었다. 1위와 다른 top-5 사이의 차이는 통계적으로 유의하지 않았다(Fig. 10).

## 2. 그림으로 보는 논문

> 공개 PDF(HES-SO 저장소, 출판사판과 동일 레이아웃)의 해당 페이지(`#page=N`)로 링크했다. IEEE Xplore 원문에서도 같은 Fig. 번호로 볼 수 있다.

### 2.1 전체 파이프라인 (다시 그리기)

챌린지 전체 흐름:

```mermaid
flowchart LR
    A["학습 데이터 443개<br/>NewTom VGi, 0.3 mm<br/>Modena"] --> B["IACAT 2.0 라벨링<br/>전문가 5명, 1인 라벨 + 타 전문가 검수<br/>sparse 443 / dense 153"]
    B --> C["공개 배포<br/>ditto, CC BY-NC-SA"]
    C --> D["참가 팀 학습<br/>외부 데이터 허용, 사용 팀 없음"]
    D --> E["Docker 제출<br/>인터넷 차단"]
    T["테스트 50개<br/>i-CAT, 0.4 mm<br/>Radboudumc, 비공개"] --> F
    E --> F["Grand Challenge AWS<br/>g4dn, NVIDIA T4 16GB"]
    F --> G["예비 단계: 3개 볼륨<br/>최종 단계: 50개, 팀당 2회"]
    G --> H["평균 Dice, 평균 HD95 각각 순위<br/>두 순위 평균 = 최종 순위<br/>동률 시 메모리, 시간"]
```

1위 방법(A, Liu et al.)의 구조(본문 Sec. IV-A와 Table IV를 재구성):

```mermaid
flowchart LR
    L["dense 라벨 153개"] --> P["전처리<br/>CCL로 불연속 라벨 제거<br/>균일 리샘플, z-score"]
    P --> T1["Teacher nnU-Net 학습<br/>CE + Dice"]
    T1 --> PL["sparse 전용 290개에<br/>pseudo-label 생성"]
    PL --> S["체크포인트 간 예측 안정성 점수<br/>상위 k개 중 연결 성분 2개인 것만 선택"]
    S --> ST["Student nnU-Net 재학습<br/>pseudo-label에 strong augmentation"]
    ST --> TTA["Test-time augmentation"]
    TTA --> O["IAC 마스크"]
```

### 2.2 핵심 Figure 해설

읽는 순서: 라벨링 절차(Fig. 3) → 데이터 분포와 도메인 차이(Fig. 4–6) → 순위 안정성(Fig. 8, 10) → 정성 결과(Fig. 9, 11) → 지표 분포(Fig. 12, 13) → 속도(Fig. 14) → 예비·최종 비교(Fig. 15).

#### Fig. 3: 라벨링 절차 ([원문 보기, PDF p.4](https://publications.hevs.ch/index.php/attachments/single/1895#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) axial 슬라이스의 panoramic base curve(빨강), (b) panorex와 관 윗선(빨강), 관에 직교하는 평면(초록), (c)–(f) 관 직교 단면(CSV)에 초록 원으로 표시한 관 | (b)의 빨간 선이 임상 표준 sparse 라벨이다. (c)–(f)의 단면별 원을 모아 alpha-shape로 만든 것이 dense 라벨이다 | IACAT 2.0은 Cipriano 2022 모델(PosPadUNet3D)을 CSV 주석 보조에 쓰고, 국소 contrast stretching으로 어두운 관을 드러낸다. **모델이 라벨링 도구 안에 들어간 형태**라 라벨에 모델 편향이 섞일 가능성이 있다(리뷰어 의견) |

#### Fig. 6 (+ Fig. 5): 공개(학습) vs 비공개(테스트) 강도 분포 ([원문 보기, PDF p.6](https://publications.hevs.ch/index.php/attachments/single/1895#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 6: 두 데이터의 강도 KDE(-1200~2000). Fig. 5: 각 데이터로 따로 학습한 nnU-Net의 conv 가중치와 instance norm 파라미터 분포 비교 | 두 곡선이 어긋날수록 도메인 차이가 크다. Fig. 5에서는 conv 가중치가 거의 겹치지만 instance norm 통계는 다르다 | 장비가 바뀌면(NewTom → i-CAT) **강도 분포가 밀린다**. 비공개 스캔 대부분에 음수 강도가 없다. 공개 스캔을 0~2200으로 clip하면 차이가 크게 준다. 3위 팀은 [-100, 900] clip으로 대응했다 |

#### Fig. 8 · Fig. 10: 순위 안정성과 유의성 ([Fig. 8, PDF p.9](https://publications.hevs.ch/index.php/attachments/single/1895#page=9) · [Fig. 10, PDF p.10](https://publications.hevs.ch/index.php/attachments/single/1895#page=10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 8: bootstrap 1000회에서 각 알고리즘이 얻은 순위 빈도(blob plot, 검은 X = 중앙 순위). Fig. 10: 일측 Wilcoxon signed-rank(5%) 쌍별 유의성 행렬(Dice, HD95) | blob이 한 순위에 몰려 있으면 순위가 안정적이다. Fig. 10에서 노란 칸은 x축 방법이 y축 방법보다 유의하게 우수함을, 파란 칸은 유의차 없음을 뜻한다 | 상위권은 순위가 안정적이지만, **1위가 다른 top-5보다 유의하게 우월하지는 않다**. 실무적으로 상위 3–5개 방법은 "동급"으로 보고, 속도, 라이선스, 코드 품질로 고르면 된다 |

#### Fig. 9: 정성 결과, 대구치 발치 시 IAN 손상 위험 케이스 ([원문 보기, PDF p.10](https://publications.hevs.ch/index.php/attachments/single/1895#page=10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 대구치 뿌리와 관이 맞닿은 위험 케이스에서 CBCT 투영, GT, 방법 A, B, C, I, J, T의 예측 | 좌상단은 원본 투영, 좌하단은 GT, 나머지 6칸은 각 방법이다. 관이 뿌리 쪽으로 휘는 변위를 따라가는지 본다 | 상위 방법들은 **치근에 의해 밀린 관의 변위도 잘 잡는다**. 임상적으로 가장 중요한 케이스에서 오히려 성능이 좋다는 근거다(Fig. 13 참고) |

#### Fig. 11: best / median / worst 케이스 ([원문 보기, PDF p.11](https://publications.hevs.ch/index.php/attachments/single/1895#page=11))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 성능이 가장 좋은 (a), 중간 (b), 가장 나쁜 (c) 테스트 케이스의 6개 방법 예측 | (b)에서 하위 방법(J, T)은 관이 끊기거나 일부만 잡힌다. (c)는 대부분 방법이 실패한다 | **최악 케이스는 해면골(cancellous bone) 대비가 낮아 관 경계가 안 보이는 경우**다. 방법 간 편차는 쉬운 케이스보다 어려운 케이스에서 크게 벌어진다 |

#### Fig. 12 · Fig. 13: 방법별 지표 분포, 위험 vs 비위험 케이스 ([원문 보기, PDF p.12](https://publications.hevs.ch/index.php/attachments/single/1895#page=12))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 12: 방법 A–U의 케이스별 DSC와 HD95 boxplot(outlier 제거). Fig. 13: 대구치 발치 IAN 손상 위험 케이스(6개)와 비위험 케이스(44개)의 평균 DSC와 HD95 | x축은 방법 ID(최종 순위 순)다. HD95는 박스 길이와 수염이 꼬리 위험을 보여 준다. Fig. 13은 파란 점이 위험, 주황이 비위험이다 | 방법 간 차이는 **HD95에서 훨씬 크다**. 모든 방법이 위험 케이스에서 DSC가 더 높았고, HD95는 21개 중 15개 방법이 위험 케이스에서 더 낮았다. 저자 해석은 "관–대구치 구분이 관–해면골 구분보다 쉽다"이다 |

#### Fig. 14: 추론 시간 ([원문 보기, PDF p.12](https://publications.hevs.ch/index.php/attachments/single/1895#page=12))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 코드를 공개한 순위 1, 2, 3, 8, 10위 방법(A, B, C, I, J)의 케이스별 추론 시간 boxplot(T4 GPU) | y축은 초 단위다. 그래프를 읽으면 대략 A ~16 s, B·C·I ~8–9 s, J ~25 s 수준이다(그래프 판독 근사치, 본문에 수치표 없음) | 모두 **1분 이내**다. 1위는 2, 3위보다 느리다. 수술 전 플래닝 단계라면 충분한 속도다 |

**실패 사례**
- **낮은 해면골 대비**: 최악 케이스(Fig. 11c)의 원인이다. 관 경계를 사람도 구분하기 어렵다.
- **빈 예측**: 하위 방법들(O, P, Q, T, U)은 일부 스캔에서 아무것도 예측하지 못해 평균 HD95가 inf가 됐다(Table III).
- **예비 단계 과적합**: 예비 단계 3개 볼륨에 맞춘 팀들이 최종 50개에서 성능이 떨어졌다. 예비에서 최종으로 DSC가 오른 팀은 1위뿐이다(Fig. 15).
- **라벨 자체의 결함**: 일부 환자의 관 라벨이 끊겨 있다. 골밀도 차이가 없는 구간이나 노이즈 때문에 3D 라벨이 불가능했던 곳이다(Sec. III-D). 1위 팀은 이런 불연속 라벨을 학습에서 제거했다.
- **도메인 시프트**: 학습(NewTom)과 테스트(i-CAT)의 강도 분포 차이(Fig. 6).

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Table III 최종 순위 1–10위와 조직위 baseline(M, 13위)의 평균 Dice. 테스트는 비공개 50개다.

```mermaid
xychart-beta
    title "ToothFairy final test: mean Dice, Table III"
    x-axis ["1 A Liu", "2 B Wang", "3 C Wodzinski", "4 D Kirchhoff", "5 E Huang", "6 F Su", "7 G Ye", "8 H Yang", "8 I Han Osstem", "10 J Szczepanski", "13 M baseline"]
    y-axis "Dice" 0.6 --> 0.85
    bar [0.796, 0.769, 0.760, 0.739, 0.715, 0.734, 0.728, 0.731, 0.700, 0.675, 0.699]
```

같은 방법들의 평균 HD95(mm, 낮을수록 좋음). Dice보다 차이가 훨씬 크게 벌어진다.

```mermaid
xychart-beta
    title "ToothFairy final test: mean HD95 in mm, Table III"
    x-axis ["1 A Liu", "2 B Wang", "3 C Wodzinski", "4 D Kirchhoff", "5 E Huang", "6 F Su", "7 G Ye", "8 H Yang", "8 I Han Osstem", "10 J Szczepanski", "13 M baseline"]
    y-axis "HD95 (mm)" 0 --> 45
    bar [4.49, 7.45, 9.22, 13.90, 13.10, 18.00, 18.90, 28.60, 15.70, 14.90, 38.60]
```

> 참고 기준선: 두 전문가가 공개 테스트 15개를 독립 라벨링했을 때 평균 Dice는 **0.81**이었다. 1위 0.796은 이 값에 근접하지만, 측정 세트가 다르다(공개 NewTom 15개 vs 비공개 i-CAT 50개). "사람 수준 도달"로 단정할 수는 없다.

### 3.2 핵심 수치 표

Table III 발췌(평균 ± SD, 비공개 테스트 50개):

| 방법 | Dice ↑ | HD95 (mm) ↓ | 기타 지표 | 비고 |
| --- | --- | --- | --- | --- |
| **A: Liu et al. (중국)** | **0.796 ± 0.093** | **4.49 ± 6.08** | Dice 1위, HD95 1위 | nnU-Net + 신뢰도 선택 self-training, sparse 라벨 활용 |
| B: Wang et al. (중국) | 0.769 ± 0.106 | 7.45 ± 10.90 | 2위 / 2위 | nnU-Net + occupancy network 기하 fine-tune, sparse 라벨을 Gaussian heatmap으로 사전학습 |
| C: Wodzinski et al. (스위스) | 0.760 ± 0.088 | 9.22 ± 14.40 | 3위 / 3위 | 3D ResUNet, 전체 볼륨 입력, Soft Dice + Focal, dense만 사용 |
| D: Kirchhoff et al. (독일) | 0.739 ± 0.146 | 13.90 ± 28.70 | 4위 / 5위 | nnU-Net, Focal, clDice, modified HD loss 실험, 5-fold 앙상블 |
| I: Han et al. (한국, Osstem Implant) | 0.700 ± 0.148 | 15.70 ± 24.80 | 공동 8위 | 같은 소속의 N은 14위(0.643 / 40.20) |
| M: Lumetti et al. (조직위 baseline) | 0.699 ± 0.151 | 38.60 ± 48.00 | 13위 | 시상 대상 아님 |
| O, P, Q, T, U | 0.507–0.642 | inf | 15–21위 | 일부 스캔에서 빈 예측 |

데이터셋 비교(Table I, II):

| 데이터셋 | 학습 (검증) | 테스트 | 라벨 | 공개 |
| --- | --- | --- | --- | --- |
| Jaskari 2020 | 457 (52) | 128 | 학습 2D / 테스트 128 2D + 15 3D | ✗ |
| Lahoud 2022 | 166 (39) | 30 | 3D | ✗ |
| Usman 2022 | 510 | 500 | 3D | ✗ |
| Chun 2023 | 32 | 18 | 3D | ✗ |
| Cipriano 2022 (Maxillo) | 324 (8) | 15 | 학습 332 2D, 76 3D / 테스트 15 2D, 15 3D | ✓ |
| **ToothFairy 2023** | **435 (8)** | **50** | **학습 443 2D, 153 3D / 테스트 3D** | ✓ (테스트는 Grand Challenge 경유) |

### 3.3 Ablation: 무엇이 효과가 있었나

챌린지 논문이라 통제된 ablation은 없다. 아래는 참가 방법 비교와 분석에서 저자들이 정리한 효과적 요소다(Sec. VII, Table IV).

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| sparse 라벨 사용 여부(A, B 사용 / C, D 미사용) | 사용 팀이 1, 2위. 통제 실험이 아니라 인과는 불명 | sparse 라벨만 있는 290개 볼륨을 self-training pseudo-label이나 heatmap 사전학습으로 활용한 팀이 상위였다 |
| 불연속·불량 dense 라벨 제거(A) | 정량 분리 없음. 저자들은 비공개 세트 정확도 향상 요인으로 꼽음 | 라벨 정제가 모델 개선만큼 중요하다 |
| 강도 정규화와 clipping, 강한 intensity augmentation | 정량 분리 없음. Fig. 6에서 0~2200 clip 시 분포 차이 감소 | 장비 간 강도 차이 대응이 외부 테스트 성능을 좌우한다 |
| 전체 볼륨 입력(C: full re-sampled volume, 3d_fullres) vs 패치 | C는 3위, 대신 높은 계산 자원 필요 | 메모리가 허락하면 패치 학습보다 전체 볼륨이 유리하다(저자 권고) |
| 예비 단계(3개) → 최종(50개) | 1위만 DSC 상승, 나머지는 하락(Fig. 15) | 소수 예비 케이스에 대한 과적합 경고 |
| 위험 케이스(6) vs 비위험(44) | 모든 방법에서 위험 케이스 DSC가 더 높음. HD95는 21개 중 15개 방법에서 더 낮음 | 치근과 맞닿은 구간은 오히려 대비가 좋아 쉽다 |

## 4. 방법 핵심

챌린지 논문이므로 "방법"은 벤치마크 설계와 상위 방법의 공통점으로 정리한다.

- **입력/출력**: CBCT 볼륨 전체(학습 0.3 mm, 테스트 0.4 mm)를 받아 IAC binary 볼륨(관 = 1)을 낸다. 평가는 docker로 제출해 인터넷이 차단된 AWS g4dn(T4 16GB)에서 실행한다.
- **백본**: 상위 4팀 중 3팀이 nnU-Net(A, B, D), 1팀이 3D ResUNet(C)이다. 2D 슬라이스 기반 방법은 상위권에 없었다.
- **핵심 아이디어**(저자 요약, Sec. VII):
  1. 불연속 dense 라벨 제거 같은 **데이터 정제**.
  2. intensity clipping, z-score, 강한 intensity augmentation으로 **장비 간 강도 차이에 대응**.
  3. sparse 라벨을 self-training이나 pseudo-label로 활용하는 **semi-supervised 학습**.
  4. 손실 함수 조합(Dice + Focal 또는 modified HD), 앙상블과 TTA, 작은 연결 성분 제거 후처리.
- **손실 함수**: A는 CE + Dice, B는 Focal Dice, C는 Soft Dice + Focal(동일 가중), D는 Focal, clDice, modified Hausdorff를 실험했다(Table IV).
- **학습 설정**: 팀별로 다르다. C는 AdamW에 지수 감쇠 LR을 썼다. 그 밖의 GPU와 epoch는 팀별 원문(각 팀 논문과 코드)을 봐야 한다(본 논문 미기재). 추론 시간은 공개된 5개 방법 모두 케이스당 1분 미만이다(Fig. 14).
- **순위 산정**: metric-based aggregation(평균)이다. Dice 순위와 HD95 순위를 평균하고, 동률이면 메모리와 시간 순위로 가른다. Maier-Hein et al.의 권고를 따랐고, ChallengeR로 bootstrap 1000회 안정성을 분석했다.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| **IAC 분할의 첫 공통 벤치마크**다. 학습 데이터가 공개(CC BY-NC-SA, 비상업)되고, 테스트는 post-challenge phase로 계속 제출할 수 있다 | 학습 데이터가 단일 기관, 단일 장비다. 저자들도 "다기관 공개 데이터가 이상적"이라고 인정한다 |
| 테스트가 **다른 국가, 다른 기관, 다른 장비**라 도메인 일반화를 실제로 측정한다 | 테스트 50개 중 IAN 손상 위험 케이스는 6개뿐이라, 임상 핵심 시나리오에 대한 통계적 힘이 약하다 |
| 상위 방법 코드와 docker, 가중치를 공개(MIT)해 재현할 수 있다 | 각 볼륨을 1명이 라벨링하고 1명이 검수했다. 주석자 간 Dice가 0.81이라 0.8 근처 이상의 차이는 라벨 노이즈와 구분하기 어렵다 |
| bootstrap 순위 안정성과 Wilcoxon 유의성 분석으로 순위를 과신하지 않게 해 준다 | 평균 Dice와 HD95만으로 순위를 매긴다. 관이 끊기는지(topology), 위치별 오차, 위음성 같은 안전 관점 지표는 없다 |
| 실패 모드(낮은 해면골 대비, 빈 예측, 예비 단계 과적합)를 구체적으로 보고한다 | 본문 수치 불일치가 있다. Maxillo 볼륨 수가 본문 "343"인데 Table II와 Cipriano 2022는 91 + 256 = 347이다. 참가 팀 수도 Sec. IV는 "19 teams", 결론은 "Eighteen research teams"다 |
| | 하악골, 치아 등 주변 구조를 함께 분할하지 않는다(이후 ToothFairy2에서 확장) |

**재현성**: 코드 ☑ ([AImageLab-zip/ToothFairy](https://github.com/AImageLab-zip/ToothFairy), MIT. `ToothFairy/algorithms`에 Liu, Wang, Wodzinski, Kirchhoff, Szczepański 팀 코드와 평가 스크립트 포함) · 가중치 ☑ (본문: 사전학습 가중치 공개, [docker hub](https://hub.docker.com/u/toothfairychallenge)) · 데이터 ◐ (학습 443개는 ditto에서 CC BY-NC-SA, 등록 필요. 테스트 50개는 윤리위 승인 문제로 비공개이고 Grand Challenge 제출로만 평가 가능). 논문은 CC BY 4.0.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**
  - **데이터**: dense 153개와 sparse 290개는 우리가 쓸 수 있는 가장 큰 공개 IAC 3D 라벨이다. 사내 IAC 모델의 사전학습 데이터로 1순위다.
  - **모델**: 1위(A, nnU-Net self-training)와 3위(C, ResUNet 전체 볼륨) 코드와 docker가 공개돼 있다. 우리 CBCT에 바로 돌려 baseline을 잡을 수 있다. 1–5위가 통계적으로 비슷하므로 추론 속도(B, C가 A보다 빠름)와 코드 유지보수성으로 골라도 된다.
  - **평가 인프라**: post-challenge phase로 우리 모델을 같은 외부 테스트 세트에 제출해 객관적 수치를 얻을 수 있다. 공개 [평가 스크립트](https://github.com/AImageLab-zip/ToothFairy)로 Dice와 HD95 계산 방식을 맞출 수 있다.
  - **도메인 갭 대응 레시피**: intensity clipping(예: 0~2200 또는 [-100, 900]), z-score, 강한 intensity augmentation. 장비가 다른 우리 데이터에 그대로 적용해 볼 만하다.
- **주의할 점**
  - **HD95 4.49 ± 6.08 mm는 로봇 안전 마진으로 쓰기에 크다.** 임상에서 흔히 말하는 관–임플란트 안전거리(수 mm, 본 논문 외 일반 임상 관행)와 같은 크기의 오차다. 1위조차 SD가 평균보다 크다. 꼬리 위험이 있으므로 모델 출력만으로 드릴 정지 경계를 정하면 안 된다. 불확실도 추정이나 술자 확인 단계, 추가 마진이 필요하다.
  - **평균 지표만으로는 안전성을 판단할 수 없다.** 관 끊김(빈 예측, 일부 구간 누락)은 위음성이므로 로봇에는 가장 위험한 실패다. 우리 평가에는 관 연속성(연결 성분 2개 여부, 중심선 커버리지)과 드릴 경로 근처 구간의 오차를 따로 넣어야 한다.
  - **우리 장비가 학습(NewTom VGi)이나 테스트(i-CAT) 장비와 다르면** 또 다른 도메인 시프트가 생긴다. Fig. 5–6처럼 강도 분포를 먼저 비교해야 한다.
  - **라이선스**: 학습 데이터 CC BY-NC-SA의 비상업·ShareAlike 조건이 학습된 가중치와 상업 제품에 어떻게 적용되는지는 법무 검토가 필요하다(본 논문은 "research purposes"로 공유 가능하다고 기술). 코드는 MIT라 상대적으로 자유롭다.
  - **한국 기업 참가**: Osstem Implant 팀(I: 공동 8위, Dice 0.700 / HD95 15.70)이 참가했다. 국내 임플란트 업계도 같은 문제를 풀고 있다는 경쟁 신호다.
- **다음 액션**
  - [ ] ToothFairy 학습 데이터를 다운로드하고 라이선스 조항(CC BY-NC-SA, 비상업 범위)의 법무 검토를 요청한다 · 담당: TBD · 기한: TBD
  - [ ] 1위(A)와 3위(C) docker를 사내 CBCT 10–20건에 돌려 Dice, HD95, 관 연속성, 추론 시간을 측정한다. 우리 장비와 NewTom/i-CAT의 강도 분포도 비교한다 · 담당: TBD · 기한: TBD
  - [ ] 로봇 안전 경계용 평가 지표 초안을 만든다. HD95 외에 위음성 거리(GT 관 표면 중 예측에서 빠진 부분의 최대 거리), 관 연속성, 드릴 경로 주변 ROI 오차를 넣는다 · 담당: TBD · 기한: TBD
  - [ ] 사내 모델이 준비되면 Grand Challenge post-challenge phase에 제출해 외부 기준 수치를 확보한다 · 담당: TBD · 기한: TBD

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Jaskari 2020: Mandibular Canal](../2020/2020_Jaskari_MandibularCanal.md) | 선행 연구. 비공개 대규모(637) 거친 라벨 학습의 대표 사례로 Table I에 정리됐다 |
| [Cipriano 2022: IAN Deep Label Propagation](../2022/2022_Cipriano_IANLabelPropagation.md) | 직접 전신. Maxillo 데이터셋(ToothFairy의 기반)과 PosPadUNet3D, deep label expansion. IACAT 2.0이 이 모델을 주석 보조에 쓴다 |
| [Bolelli 2025: ToothFairy2](../2025/2025_Bolelli_ToothFairy2.md) | 후속 데이터셋. IAC에 하악골, 치아, 상악골, 인두 등 다구조를 추가(결론에서 예고) |
| [Bolelli 2026: ToothFairy2 Challenge](../2026/2026_Bolelli_ToothFairy2Challenge.md) | 후속 챌린지(MICCAI 2024) 결과 논문 |
| [Wang 2024: STS Challenge](../2024/2024_Wang_STSChallenge.md) | 동시대의 치아 분할 챌린지. 챌린지 설계와 평가 방식 비교 대상 |
| [STSR Challenge 2025](../2025/2025_STSRChallenge.md) | 후속 치아 분할 챌린지. 벤치마크 운영 방식 비교 |
| [Dot 2024: DentalSegmentator](../2024/2024_Dot_DentalSegmentator.md) | nnU-Net 기반 다구조 CBCT 분할 도구. 상위 팀들과 같은 nnU-Net 계열 실사용 사례 |
