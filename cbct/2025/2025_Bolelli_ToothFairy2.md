# [ToothFairy2] Segmenting Maxillofacial Structures in CBCT Volumes

> **한 줄 요약**: 42개 악안면 구조(상·하악골, 좌/우 하치조관, 상악동, 인두, FDI 치아 32개, 보철물·임플란트)를 voxel 단위 3D로 라벨링한 공개 CBCT 데이터셋 ToothFairy2(학습 480 + 비공개 테스트 50)를 내놓고, CNN·Transformer·Mamba 8종으로 벤치마크했다. nnU-Net 설정만 손봐도(좌우 mirroring 끄기, 네트워크 깊이 늘리기, 연결 성분 후처리) ResEnc의 평균 DSC가 74.16%에서 84.99%로 올랐다.

> ⚠ **데이터 라이선스 정정 (2026-12-10)**: 공식 다운로드 페이지([ditto.ing.unimore.it](https://ditto.ing.unimore.it/toothfairy2/))는 ToothFairy·ToothFairy2 데이터를 **CC BY-NC-SA 4.0(비상업)**으로 표기합니다. 논문과 챌린지 페이지의 CC BY-SA 표기와 다르므로, 이 리뷰의 라이선스 표기는 다운로드 페이지 기준으로 고쳤습니다. 상업적으로 쓰려면 별도 계약이 필요한지 법무 검토가 필요합니다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Federico Bolelli, Kevin Marchesini (공동 1저자), Niels van Nistelrooij, Luca Lumetti, Vittorio Pipoli, Elisa Ficarra, Shankeeth Vinayahalingam, Costantino Grana (총 8명) · University of Modena and Reggio Emilia(이탈리아), Radboud University Medical Center(네덜란드), Charité – Universitätsmedizin Berlin(독일) |
| 학회/저널 · 연도 | CVPR 2025 (Proceedings pp. 5238–5248) |
| 링크 | [Paper (CVF Open Access)](https://openaccess.thecvf.com/content/CVPR2025/papers/Bolelli_Segmenting_Maxillofacial_Structures_in_CBCT_Volumes_CVPR_2025_paper.pdf) · [CVF 페이지](https://openaccess.thecvf.com/content/CVPR2025/html/Bolelli_Segmenting_Maxillofacial_Structures_in_CBCT_Volumes_CVPR_2025_paper.html) · arXiv: 없음(확인 못 함) · [Code (챌린지 저장소, MIT)](https://github.com/AImageLab-zip/ToothFairy) · [Data](https://ditto.ing.unimore.it/toothfairy2/) · [Challenge](https://toothfairy2.grand-challenge.org/) |
| 태스크 | 42클래스 3D semantic segmentation(치아는 FDI 번호까지 클래스로 구분) + 데이터셋 벤치마크 |
| 대상 구조 | 상·하악골, 좌/우 하치조관(IAC), 좌/우 상악동, 인두, 상·하악 치아(사랑니 포함, FDI 11–48), 브리지·크라운·임플란트 |
| 데이터 | ToothFairy2 · 학습 480개(공개, Affidea, NewTom/NTVGiMK4, 3 mA·110 kV, 0.3 mm 등방성) + 테스트 50개(비공개, Radboud UMC, i-CAT, 0.4 mm를 학습 데이터 voxel 크기에 맞춰 리스케일) · CC BY-NC-SA 4.0(공식 다운로드 페이지 기준, 비상업. 사용자 등록 후 다운로드) · `.mha`, nnU-Net 데이터셋 형식 |
| 핵심 지표 | 기본 plan 최고 평균 DSC 85.05%(UMamba) · ResEnc 개선 plan과 후처리 적용 시 DSC 84.99%, HD95 8.57 mm · IAC 최고 DSC 85.26%(UMamba), 최저 IAC HD95 2.02 mm(Swin-UMamba) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#CBCT` `#dataset` `#multi-class-segmentation` `#inferior-alveolar-canal` `#FDI` `#nnU-Net` `#Mamba` `#benchmark`

---

## 1. 3줄 요약

1. **문제**: 공개 CBCT 데이터셋은 IAC만 있거나(ToothFairy) 치아만 있는(Cui et al.) 등 구조 범위가 좁았다. 치아 번호 라벨이 없거나 3D 라벨이 없는 경우도 많았다. 3D로 학습한 기존 방법은 대체로 50개 미만 CBCT로 학습했고, 데이터도 대부분 공개되지 않았다.
2. **방법**: 반자동 라벨링(nnU-Net 기반 모델 5개로 초안을 만들고 전문의가 수정, 새 볼륨이 20개 늘 때마다 재학습)과 concave α-shape 스무딩으로 42클래스 3D 라벨을 만들었다. 이어 CNN·Transformer·Mamba 8개 모델로 벤치마크하고, nnU-Net 설정(plan)을 이 도메인에 맞게 고쳤다.
3. **결과**: 기본 plan에서는 UMamba가 평균 DSC 85.05%로 가장 높았다. nnU-Net ResEnc는 좌우 mirroring 제거, 깊이 증가, 후처리를 더해 74.16%에서 84.99%로 10.8%p 올랐다.

## 2. 그림으로 보는 논문

> 논문의 Figure를 **읽는 순서대로** 정리했다. CVF PDF에는 그림별 앵커가 없어서 `#page=N` 링크로 해당 페이지를 연다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["학습 CBCT 480<br/>Affidea · NewTom · 0.3 mm"] --> C["반자동 라벨링<br/>nnU-Net 기반 모델 5개가 초안 생성"]
    B["테스트 CBCT 50<br/>Radboud · i-CAT · 0.4 mm에서 리스케일"] --> C
    C --> D["전문의 수정<br/>axial 후 sagittal/coronal 순으로 정제<br/>학습셋 5명 · 테스트셋 2명"]
    D -->|"20볼륨마다 재학습"| C
    D --> E["concave alpha-shape 스무딩<br/>jawbone 제외"]
    E --> F["ToothFairy2<br/>42 classes · nnU-Net 형식 · .mha"]
    F --> G["벤치마크 8종<br/>CNN · Transformer · Mamba"]
    G --> H["nnU-Net plan 개선<br/>L/R mirroring 제거 · 깊이 +1 · CC 후처리"]
    F --> I["Grand Challenge<br/>비공개 테스트셋 자동 평가"]
```

### 2.2 핵심 Figure 해설

#### Fig. 1: 완전 라벨링된 샘플 ([원문 보기](https://openaccess.thecvf.com/content/CVPR2025/papers/Bolelli_Segmenting_Maxillofacial_Structures_in_CBCT_Volumes_CVPR_2025_paper.pdf#page=1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 데이터셋의 3D 라벨 렌더링 샘플 1건 | 클래스마다 색이 다르다(치아는 FDI 번호별 색, 턱뼈·IAC·상악동·인두는 각각 별도 색) | 치아·뼈·신경관·공기 공간을 한 볼륨 안에서 동시에 라벨링한 공개 데이터라는 점이 이 데이터셋의 차별점이다 |

#### Table 1: 기존 데이터셋 비교 ([원문 보기](https://openaccess.thecvf.com/content/CVPR2025/papers/Bolelli_Segmenting_Maxillofacial_Structures_in_CBCT_Volumes_CVPR_2025_paper.pdf#page=2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| IAC·치아·IOS 관련 3D 데이터셋 목록(저자, 연도, 국가, 학습/테스트 수, 라벨 유형, 공개 여부) | "Public" 열과 "Label Type" 열을 함께 본다 | 'IAC + 치아 + 기타 구조'를 3D로 라벨링하고 공개한 데이터는 Ours(학습 480 / 테스트 50)뿐이다. Cui et al.(Nat. Commun. 2022) 데이터는 4,531개 중 148개만 공개되고, 그중 학습에 실제로 쓸 수 있는 것은 97개다 |

#### Fig. 2: 환자별 데이터 샘플 ([원문 보기](https://openaccess.thecvf.com/content/CVPR2025/papers/Bolelli_Segmenting_Maxillofacial_Structures_in_CBCT_Volumes_CVPR_2025_paper.pdf#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 한 줄에 환자 한 명씩, 좌·정면·우 시점의 원본 CBCT와 라벨 | 같은 행에서 원본과 라벨을 나란히 비교한다 | 결손치, 보철, FOV 차이 등 환자마다 해부 구조가 크게 다르다는 점을 보여 준다 |

#### Fig. 3 · Fig. 4: 라벨 후처리(α-shape) ([원문 보기](https://openaccess.thecvf.com/content/CVPR2025/papers/Bolelli_Segmenting_Maxillofacial_Structures_in_CBCT_Volumes_CVPR_2025_paper.pdf#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 3: 2D 슬라이스에서 라벨링한 결과의 들쭉날쭉한 점 집합(a)과 concave α-shape 후 voxel화한 결과(b). Fig. 4: 점 집합, Delaunay 삼각분할, α-complex, α-shape 순의 생성 과정 | (a)와 (b)의 표면 매끈함을 비교한다. Fig. 4는 α<0일 때 오목한 형상을 얻는다는 점을 보여 준다 | 2D 슬라이스 라벨링의 계단 현상을 메시 단계에서 다듬는다. jawbone은 라벨에 구멍이 많아 이 처리를 적용하지 않았다. 우리 자체 라벨링 파이프라인에도 쓸 수 있는 기법이다 |

#### Table 2: 기본 nnU-Net plan 벤치마크 ([원문 보기](https://openaccess.thecvf.com/content/CVPR2025/papers/Bolelli_Segmenting_Maxillofacial_Structures_in_CBCT_Volumes_CVPR_2025_paper.pdf#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 모델 8종의 구조 그룹별 DSC/HD95(IAC, Sinus, Teeth, Jawbones, Pharynx, Others) | 행은 모델 계열(CNN/Transformer/Mamba), 열은 해부 그룹이다. DSC는 높을수록, HD95는 낮을수록 좋다 | UMamba가 평균 DSC 85.05%로 1위다. 2D 슬라이스 모델인 Swin-UMamba는 평균 HD95가 2.94 mm로 가장 낮다. 모든 모델에서 "Others"(임플란트·크라운·브리지)가 가장 약하다(DSC 14.86–43.89%) |

#### Fig. 5: 정성 결과(Qualitative) ([원문 보기](https://openaccess.thecvf.com/content/CVPR2025/papers/Bolelli_Segmenting_Maxillofacial_Structures_in_CBCT_Volumes_CVPR_2025_paper.pdf#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 개선 plan(후처리 없음)으로 학습한 6개 모델과 GT의 3D 렌더링. 한 줄에 환자 한 명 | 빨간 사각형이 주요 오류 위치다. (a) GT, (b) nnU-Net ResEnc, (c) nnFormer, (d) UNETR++, (e) UMamba, (f) VMamba, (g) Swin-UMamba | 2D 모델(VMamba)은 IAC처럼 길쭉한 구조가 끊긴다(1행). Transformer 계열은 노이즈가 많다. 3D 모델은 모두 촬영용 플라스틱 턱받침을 크라운(노랑)과 인두(회색)로 오분할한다(2행) |

**실패 사례**:
- **턱받침 오인식**: 모든 3D 모델이 CBCT 촬영용 플라스틱 chin support를 artificial crown과 pharynx로 섞어 라벨링했다. 그 결과 "others"와 pharynx의 HD95가 크게 나빠졌다. 2D 모델은 국소 판별력이 강해서 이 오류를 피했고, HD95도 더 낮았다.
- **보철물**: 상악 첫 소구치 임플란트는 UNETR++를 뺀 모든 모델이 맞혔다. 하지만 같은 치아의 artificial crown은 어떤 모델도 crown으로 라벨링하지 못했다.
- **2D 모델의 IAC 단절**: VMamba는 3D 문맥이 없어서 IAC가 조각난다.
- 본문 4.4에 따르면 모델이 인공 치아와 자연 치아를 자주 혼동한다. 결손치, 크라운, 임플란트, 브리지 때문에 치아 클래스의 변동성이 크다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

**(a) Table 2: 기본 nnU-Net plan에서 모델별 평균 DSC (%)**

```mermaid
xychart-beta
    title "ToothFairy2 test - Average DSC, default plan (Table 2)"
    x-axis ["nnU-Net", "nnU-Net ResEnc", "TransU-Net", "nnFormer", "UNETR++", "UMamba", "VMamba", "Swin-UMamba"]
    y-axis "DSC (%)" 60 --> 90
    bar [70.92, 74.16, 70.32, 76.79, 71.43, 85.05, 73.13, 79.64]
```

**(b) Table 3: nnU-Net ResEnc 단계별 개선, 평균 DSC (%)**

```mermaid
xychart-beta
    title "nnU-Net ResEnc ablation (Table 3)"
    x-axis ["Default", "w/o L/R mirroring", "+ increased depth", "+ post-processing"]
    y-axis "DSC (%)" 70 --> 90
    bar [74.16, 80.79, 82.11, 84.99]
```

**(c) Table 2: 하치조관(L/R IAC) DSC (%), 기본 plan**

```mermaid
xychart-beta
    title "L/R IAC DSC, default plan (Table 2)"
    x-axis ["nnU-Net", "nnU-Net ResEnc", "TransU-Net", "nnFormer", "UNETR++", "UMamba", "VMamba", "Swin-UMamba"]
    y-axis "DSC (%)" 50 --> 90
    bar [71.34, 73.01, 81.96, 72.28, 68.87, 85.26, 60.62, 72.64]
```

### 3.2 핵심 수치 표

Table 2(기본 plan, 테스트셋 50개). 각 셀은 DSC(%) / HD95(mm)이고, 굵은 글씨는 열별 최고값이다(리뷰어 표기).

| 방법 | 평균 | L/R IAC | L/R Sinus | Teeth | Jawbones | Pharynx | Others | 비고 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nnU-Net | 70.92 / 17.86 | 71.34 / 29.11 | 64.81 / 28.39 | 73.17 / 18.32 | 90.31 / 12.53 | **95.66** / 19.23 | 29.50 / 20.95 | CNN |
| nnU-Net ResEnc | 74.16 / 14.48 | 73.01 / 27.81 | 65.71 / 29.99 | 76.48 / 14.26 | 91.77 / 12.53 | 95.26 / 17.75 | 37.10 / 16.32 | CNN |
| TransU-Net | 70.32 / 20.17 | 81.96 / 11.99 | 59.69 / 59.76 | 72.46 / 15.04 | 90.33 / 49.02 | 87.89 / 42.87 | 27.68 / 22.65 | Transformer |
| nnFormer | 76.79 / 5.45 | 72.28 / 10.06 | 75.11 / 8.22 | 79.37 / 2.94 | 91.50 / 20.09 | 90.85 / 24.53 | 18.95 / **13.67** | Transformer |
| UNETR++ | 71.43 / 17.23 | 68.87 / 15.10 | 74.51 / 15.48 | 73.70 / 17.91 | 92.38 / 5.44 | 91.60 / 18.96 | 26.21 / 19.70 | Transformer |
| **UMamba** | **85.05** / 5.28 | **85.26** / 16.23 | 77.02 / 4.35 | **86.58** / **2.23** | 90.05 / 22.17 | 92.18 / 25.25 | **43.89** / 13.97 | Mamba, 3D |
| VMamba | 73.13 / 5.17 | 60.62 / 9.94 | 73.20 / 9.89 | 75.99 / 3.39 | 90.75 / 7.17 | 88.23 / 23.95 | 14.86 / 14.63 | Mamba, 2D |
| Swin-UMamba | 79.64 / **2.94** | 72.64 / **2.02** | **87.75** / **2.38** | 80.71 / 2.59 | **94.29** / **4.25** | 93.05 / **2.79** | 25.30 / 14.93 | Mamba, 2D |

Table 4는 개선 plan(mirroring 제거와 깊이 증가, 후처리 없음)을 모든 모델에 적용한 결과다. 값은 평균 DSC / HD95다.

| 방법 | Default plan | Our plan | 변화 |
| --- | --- | --- | --- |
| nnU-Net | 70.92 / 17.86 | 78.24 / 13.36 | +7.32%p |
| nnU-Net ResEnc | 74.16 / 14.48 | 82.11 / 11.86 | +7.95%p |
| TransUNet | 70.32 / 20.17 | 75.12 / 7.17 | +4.80%p |
| nnFormer | 76.79 / 5.45 | 79.12 / 5.15 | +2.33%p |
| UNETR++ | 71.43 / 17.23 | 83.57 / 3.04 | +12.14%p |
| **UMamba** | 85.05 / 5.28 | **85.39** / 4.70 | +0.34%p |
| VMamba | 73.13 / 5.17 | 74.21 / 4.37 | +1.08%p |
| Swin-UMamba | 79.64 / 2.94 | 81.95 / **2.91** | +2.31%p |

Table 5는 치아 클래스만 남기고 나머지를 배경으로 바꾼 교차 데이터셋 비교다. 개선 plan을 쓰고 후처리는 하지 않았으며, 값은 DSC(%)다.

| 학습 데이터 | 모델 | Our (test) | Cui (all) | Cui (15 scans) |
| --- | --- | --- | --- | --- |
| Ours 480 | nnU-Net | 91.12 | 81.86 | 82.13 |
| Ours 480 | nnFormer | 85.16 | 79.19 | 80.25 |
| Ours 480 | UMamba | 90.97 | 87.60 | 87.90 |
| Ours 82 | nnU-Net | 90.04 | 79.67 | 81.12 |
| Ours 82 | nnFormer | 82.72 | 74.85 | 77.42 |
| Ours 82 | UMamba | 90.18 | 86.23 | 87.71 |
| Cui 82 | nnU-Net | 78.05 | – | 88.52 |
| Cui 82 | nnFormer | 70.63 | – | 74.35 |
| Cui 82 | UMamba | 79.95 | – | 89.74 |

Cui 82개로 학습한 모델은 학습 데이터와 겹치므로 Cui (all) 값이 원문에서도 "~"로 비어 있다. Cui 데이터로 학습한 모델을 ToothFairy2 테스트셋에 적용하면 자기 테스트셋보다 DSC가 최대 약 10%p 떨어진다(nnU-Net 88.52 → 78.05).

### 3.3 Ablation: 무엇이 효과가 있었나

| 제거·변경한 구성요소 | 성능 변화 (ResEnc, Table 3) | 해석 |
| --- | --- | --- |
| 좌우(L/R) mirroring augmentation 제거 | DSC 74.16 → 80.79 (+6.63%p), HD95 14.48 → 12.37 | 치아·IAC·상악동은 정중시상면 기준으로 좌우 대칭이고 라벨은 좌/우로 나뉜다. mirroring은 이 좌우 구분을 망가뜨린다. **가장 효과가 큰 단일 변경** |
| 네트워크 깊이 +1층 | 80.79 → 82.11 (+1.32%p), HD95 11.86 | bottleneck의 receptive field가 커져 장거리 구조 관계(예: 치아 번호)를 학습하는 데 유리하다 |
| 연결 성분(CC) 후처리 | 82.11 → 84.99 (+2.88%p), HD95 8.57 | 클래스별 최소 CC 부피 임계값(학습셋 통계)보다 작은 조각을 지우고, 같은 클래스에 객체가 여럿이면 작은 쪽을 지운다. 논문은 "DSC 2점 이상 추가 이득"이라고 적었다 |
| 같은 plan을 다른 모델에 적용 (Table 4) | 8개 모델 모두 DSC 상승(+0.34 ~ +12.14%p) | mirroring 제거와 깊이 증가는 특정 모델이 아니라 이 도메인 전반에 통한다 |
| 학습 데이터 480 → 82 (Table 5) | 자체 테스트셋에서 UMamba 90.97 → 90.18, nnU-Net 91.12 → 90.04 | 치아 분할 정확도에는 데이터 양의 영향이 작다. 저자들은 데이터 양이 인구집단 간 일반화에는 중요하다고 해석한다 |

## 4. 방법 핵심

- **입력/출력**: 0.3 mm 등방성 CBCT 전체 볼륨을 넣고 42클래스 label map을 얻는다. 3D 모델(nnU-Net, TransU-Net, nnFormer, UNETR++, UMamba)의 nnU-Net 계획 patch는 80×160×160, batch는 2다. ResEnc만 patch 122×224×256이다. 2D 슬라이스 모델(VMamba, Swin-UMamba)은 384×384 patch에 batch 19다.
- **백본**: 새 아키텍처는 없고 기존 8종(nnU-Net, nnU-Net ResEnc, TransU-Net, nnFormer, UNETR++, UMamba, VMamba, Swin-UMamba)을 비교했다.
- **핵심 아이디어**:
  1. **데이터셋**: 반자동 iterative 라벨링(nnU-Net 기반 모델 5개를 20볼륨마다 처음부터 재학습)으로 라벨을 만들었다. 학습셋 annotator 5명과 테스트셋 annotator 2명을 분리해 annotator 편향 학습을 막았다. jawbone·상악동·인두는 공개 데이터가 없어 처음 20볼륨을 처음부터 수작업으로 라벨링했고, IAC와 치아 초안 모델은 기존 공개 데이터(Cipriano et al. 2022, Cui et al. 2022)로 학습했다.
  2. **α-shape 라벨 스무딩**: jawbone을 뺀 모든 구조에 적용했다.
  3. **도메인 맞춤 nnU-Net plan**: L/R mirroring 제거, 깊이 +1, 클래스별 CC 크기 필터링.
- **손실 함수**: 원문에 명시된 값은 없다. nnU-Net planning과 framework를 그대로 썼다고만 적혀 있다.
- **학습 설정**: 사전학습 없이 scratch로 학습했다. nnU-Net 3-fold CV로 모델을 고르고, 1000 epoch 학습했다. 하드웨어는 NVIDIA A40 48 GB 1장, CUDA 11.8, PyTorch 2.1.2다. Cui 데이터는 0.3 mm로 리샘플링했다. 추론 시간은 원문 미확인이다.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 42클래스(IAC 좌/우, 턱뼈, 상악동, 인두, FDI 치아, 보철물) 3D 라벨을 갖춘 공개 CBCT 데이터 중 최대 규모(학습 480)다 | 학습 데이터가 **단일 기관·단일 장비**(Affidea, NewTom)에서 왔다. 테스트는 다른 기관(Radboud, i-CAT)이라 평가 편향은 줄었지만 학습 다양성은 낮다 |
| 학습셋과 테스트셋의 기관·장비·annotator가 서로 다르고, 테스트셋은 Grand Challenge에서만 평가된다. 테스트 누수가 없는 장기 벤치마크다 | 임플란트·크라운·브리지가 적게 들어 있어 "Others" DSC가 최고 43.89%에 그친다. 교정 장치와 bone plate는 아예 없다 |
| mirroring 제거, 깊이 증가, CC 후처리처럼 즉시 재현할 수 있는 실전 팁과 그 효과(ablation)를 수치로 제시한다 | 환자당 annotator가 1명이다(2차 전문가가 검증). annotator 간 일치도(inter-rater) 수치가 없다 |
| CNN·Transformer·Mamba(2D/3D)를 같은 nnU-Net planning 아래에서 공정하게 비교했다 | 새 방법론은 없고, 비교 모델 학습도 3-fold, 1000 epoch로 고정했다. 모델별 최적 튜닝은 하지 않았다 |

**재현성**: 코드 ☑ ([AImageLab-zip/ToothFairy](https://github.com/AImageLab-zip/ToothFairy), MIT. 챌린지 평가 코드와 참가팀 구현. 이 CVPR 논문의 벤치마크 학습 스크립트가 따로 공개됐는지는 원문 미확인) · 가중치 ☐ (CVPR 논문 자체는 언급하지 않는다. 챌린지 저장소에 참가팀 가중치가 있다는 점은 [MedIA 리뷰](../2026/2026_Bolelli_ToothFairy2Challenge.md) 참조) · 데이터 ☑ (학습 480개, CC BY-NC-SA, 사용자 등록 필요. 테스트 50개는 비공개로 Grand Challenge에서만 평가)

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**
  - **데이터**: ToothFairy2 학습 480개에는 우리에게 필요한 세 구조(치아 FDI, 상·하악골, 좌/우 IAC)가 모두 한 볼륨에 함께 라벨링되어 있다. 이것으로 베이스라인 모델을 바로 학습할 수 있다. 라이선스는 공식 다운로드 페이지 기준 **CC BY-NC-SA**라서 상업적 이용은 허용되지 않는다(논문·챌린지 페이지의 CC BY-SA 표기와 다름). 연구용으로 쓰더라도 ShareAlike 조건 때문에, 데이터를 가공·확장한 결과물(예: 자체 라벨을 추가한 파생 데이터셋)을 배포하면 같은 라이선스를 적용해야 할 수 있다. 학습된 가중치가 "파생물"에 해당하는지는 해석의 여지가 있으므로 제품 탑재 전에 **법무 검토가 필요하다**.
  - **학습 레시피**: nnU-Net(ResEnc) + **L/R mirroring 끄기** + 깊이 +1 + 클래스별 CC 크기 필터 조합이 가장 싸게 큰 이득을 준다(+10.8%p). 좌/우 IAC를 구분해야 하는 우리 과제에서는 mirroring 제거가 사실상 필수다.
  - **IAC 정확도 기준선**: 단일 모델의 IAC DSC는 85.26%(UMamba)이고 HD95는 최저 2.02 mm(Swin-UMamba)다. 챌린지 상위팀은 DSC 약 0.89, HD95 약 1.5 mm다(MedIA 리뷰 참조). 안전 마진 설계 시 "모델 경계 오차가 수 mm 수준까지 날 수 있다"는 전제로 출발해야 한다.
  - **라벨링 파이프라인**: 자체 데이터를 라벨링할 때 "nnU-Net 초안 → 전문의 수정 → 20건마다 재학습" 루프와 α-shape 스무딩을 그대로 차용할 수 있다.
- **주의할 점**
  - **장비 도메인 갭**: 학습은 NewTom 0.3 mm, 테스트는 i-CAT 0.4 mm(리스케일)다. 우리 장비가 다르면 반드시 자체 데이터로 검증하고, 필요하면 fine-tuning해야 한다.
  - **HD95의 한계**: HD95는 경계점의 95퍼센타일이라 나머지 5%의 극단 오차를 가린다. 로봇의 IAC 회피 마진은 HD95가 아니라 최대 오차와 연속성(단절 여부)을 따로 검증해야 한다. 2D 모델의 IAC 단절 사례(Fig. 5)가 그 예다.
  - **비해부 구조 오인식**: 촬영용 턱받침을 크라운이나 인두로 오인식한 사례가 있다. 로봇 환경의 바이트 블록, 마커, 지그도 같은 식으로 오분할될 수 있으니 CC 후처리와 ROI 크롭이 필요하다.
  - **보철·임플란트**: "Others" 성능이 낮다(DSC 최고 43.89%). 금속 보철이 많은 환자에서는 치아 라벨 신뢰도가 떨어진다.
- **다음 액션**
  - [ ] ToothFairy2 데이터 다운로드 등록 및 CC BY-NC-SA 조건의 제품 적용 가능 여부 법무 검토 (담당: 미정, 기한: 미정)
  - [ ] nnU-Net ResEnc(L/R mirroring off, 깊이 +1, CC 필터) 베이스라인 재현 후 IAC·jawbone·teeth 그룹별 DSC/HD95를 Table 2와 비교 (담당: 미정, 기한: 미정)
  - [ ] 우리 CBCT 장비로 소량(예: 10~20건) 촬영·라벨링해 도메인 갭 측정 (담당: 미정, 기한: 미정)
  - [ ] IAC 예측의 최대 오차·단절 여부를 측정하는 안전 평가 지표 정의 (담당: 미정, 기한: 미정)

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [ToothFairy Challenge (Bolelli et al., IEEE TMI 2024)](../2024/2024_Bolelli_ToothFairy.md) | 선행 연구. IAC 단일 클래스 챌린지와 데이터. ToothFairy2가 같은 기관 스캔을 확장해 42클래스로 키웠다 |
| [ToothFairy2 Challenge (Bolelli et al., MedIA 2026)](../2026/2026_Bolelli_ToothFairy2Challenge.md) | 후속 연구. 같은 데이터셋으로 연 MICCAI 2024 챌린지 결과 보고(26팀, 우승 DSC 0.925) |
| [Deep Label Propagation for IAN (Cipriano et al., CVPR 2022)](../2022/2022_Cipriano_IANLabelPropagation.md) | 선행 연구. IAC 공개 데이터. ToothFairy2 IAC 초안 모델의 학습 데이터로 쓰였다 |
| [Tooth & Alveolar Bone Segmentation (Cui et al., Nat. Commun. 2022)](../2022/2022_Cui_ToothAlveolarBone.md) | 비교 대상. Table 5 교차 데이터셋 실험의 상대 데이터셋(공개분 97개 중 82개 사용). 치아 초안 모델의 학습 데이터 |
| [Mandibular Canal Segmentation (Jaskari et al., 2020)](../2020/2020_Jaskari_MandibularCanal.md) | 선행 연구. Table 1과 2.3절에 인용된 초기 U-Net 기반 IAC 분할 |
| [ToothNet (Cui et al., CVPR 2019)](../2019/2019_Cui_ToothNet.md) | 선행 연구. 2.2절 instance segmentation(bounding box 검출 기반) 계열로 인용 |
| [Multi-class Tooth Segmentation (Shaheen et al., 2021)](../2021/2021_Shaheen_MultiClassTooth.md) | 선행 연구. 2.2절 multi-class(FDI) 치아 분할 계열로 인용 |
| [DentalSegmentator (Dot et al., 2024)](../2024/2024_Dot_DentalSegmentator.md) | 비교 대상. nnU-Net 기반 CBCT 다구조 분할 도구(이 논문에는 인용되지 않음, 비교 참고용) |
| [ToothSeg (2025)](./2025_ToothSeg.md) | 관련 연구. CBCT 치아 분할 (관계 세부는 해당 리뷰 참조) |
| [STSR 2025 Challenge](./2025_STSRChallenge.md) | 관련 벤치마크. 준지도 치아·치수강 분할. 이 논문의 ToothFairy2를 비교 데이터셋으로 인용 |
