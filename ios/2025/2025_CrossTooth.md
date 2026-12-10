# [CrossTooth] 3D Dental Model Segmentation with Geometrical Boundary Preserving

> **한 줄 요약**: IOS 분할에서 치아-잇몸 경계가 흐려지는 원인을 두 가지로 보고 각각 고쳤다. 첫째, 균일 다운샘플링이 경계 삼각형을 지운다. 그래서 곡률(음의 곡률 = 경계)에 가중치를 준 QEM "selective downsampling"을 만들었다. 둘째, 점 특징만으로는 경계가 약하다. 그래서 수직 평행광으로 렌더링한 96장 이미지의 PSPNet 특징을 점에 붙였다. 3DTeethSeg'22 데이터(무작위 1,440/360 분할)에서 mIoU 95.86, boundary IoU 82.06을 얻었고, 챌린지 1위 방법 ToothGroupNet보다 각각 +2.3, +5.7 포인트 높았다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Shufan Xi, Zexian Liu, Junlin Chang, Hongyu Wu(교신), Xiaogang Wang, Aimin Hao (6명) · Beihang University(State Key Lab of Virtual Reality Technology and Systems), Southwest University, Peng Cheng Laboratory |
| 학회/저널 · 연도 | CVPR 2025, pp. 10476–10485 (CVF Open Access) · arXiv v1 2025-03-31 · **폴더 2025가 맞다** |
| 링크 | [Paper (CVF)](https://openaccess.thecvf.com/content/CVPR2025/html/Xi_3D_Dental_Model_Segmentation_with_Geometrical_Boundary_Preserving_CVPR_2025_paper.html) · [CVF PDF](https://openaccess.thecvf.com/content/CVPR2025/papers/Xi_3D_Dental_Model_Segmentation_with_Geometrical_Boundary_Preserving_CVPR_2025_paper.pdf) · [arXiv](https://arxiv.org/abs/2503.23702) · [arXiv HTML](https://arxiv.org/html/2503.23702v1) · [Code](https://github.com/XiShuFan/CrossTooth_CVPR2025) · Data: [Teeth3DS / 3DTeethSeg'22 (OSF)](https://osf.io/xctdy/) |
| 태스크 | IOS 치아 **semantic** segmentation(잇몸 + T1–T16, 17 클래스) + 치아-잇몸 경계 분할. instance 분리나 FDI 사분면 구분은 하지 않는다 |
| 대상 구조 | 치아 crown 16종(상·하악 공통 라벨 T1–T16, 사랑니 포함), 잇몸(T0) |
| 데이터 | 3DTeethSeg'22(Teeth3DS) 1,800 스캔을 **무작위로 학습 1,440 / 테스트 360**으로 분할(공식 split 아님) · 16,000점으로 다운샘플 · 스캔당 96장 렌더링 · 보조 실험에 3D-IOSSeg(Li et al., CBM 2024) |
| 핵심 지표 | mIoU 95.860 · Boundary IoU 82.058 (ToothGroupNet 93.546 / 76.392) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#intraoral-scan` `#IOS` `#tooth-segmentation` `#boundary-preserving` `#mesh-simplification` `#QEM` `#multi-view-rendering` `#cross-modal-fusion` `#Point-Transformer` `#CVPR2025`

---

## 1. 3줄 요약

1. **문제**: 딥러닝 IOS 분할은 crown 내부는 잘 맞히지만 치아-잇몸 접합부 정확도는 평균보다 낮다. 원인은 두 가지다. 10만 점이 넘는 스캔을 16,000점으로 줄이는 QEM·FPS 같은 균일 다운샘플링이 경계 디테일을 지운다. 그리고 좌표·법선만으로는 경계 특징을 충분히 배우지 못한다.
2. **방법**: (1) **Selective downsampling**: QEM의 edge collapse 비용에 곡률 계수를 곱한다. 음의 곡률(치아-잇몸 경계)은 k=10, 양의 곡률은 k=1이다. 경계는 덜 줄이고 나머지는 많이 줄인다. (2) **Multi-view rendering**: 수직 하향 평행광으로 96장을 렌더링하면 경계 음영이 뚜렷해진다. 이 이미지를 PSPNet으로 분할한 결과를 점에 역투영해 Point Transformer 특징과 MLP로 합친다. (3) 경계 이진 분할 헤드와 CBL(contrastive boundary learning) 손실을 더한다.
3. **결과**: 3DTeethSeg'22에서 mIoU 95.860, Boundary IoU 82.058로 비교한 7개 방법 중 가장 높다. 다만 이미지 융합의 이득은 +0.74 mIoU로 작고, 보조 데이터셋(3D-IOSSeg)에서는 이미지를 붙인 다른 방법(DilatedNet)이 mIoU가 더 높다.

## 2. 그림으로 보는 논문

> 그림 링크는 CVF Open Access PDF 페이지(`#page=N`)와 arXiv HTML 앵커로 건다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["IOS mesh<br/>10만 점 이상"] --> B["Selective downsampling<br/>QEM 비용 x 곡률 계수<br/>음의 곡률 k=10, 양의 곡률 k=1<br/>반복마다 곡률 재계산"]
    B --> C["16,000점<br/>좌표 + 법선, 6차원"]
    C --> D["Point Transformer<br/>5 stage, 32-512 ch<br/>FPS 다운 · kNN 8/16"]
    A --> E["PCA 정렬<br/>상반구 96 카메라<br/>수직 평행광, Pyrender"]
    E --> F["PSPNet<br/>17 x 1024 x 1024"]
    F --> G["pixel-point 대응<br/>시점 평균 후 one-hot"]
    D --> H["마지막 decoder 특징과 concat<br/>MLP 융합"]
    G --> H
    H --> I["17 클래스 분할<br/>잇몸 + T1-T16"]
    H --> J["경계 이진 분할"]
    I --> K["Loss: CE 이미지 + 점<br/>+ CBL, 마지막 decoder"]
    J --> K
```

### 2.2 핵심 Figure 해설

#### Fig. 1: 문제 제기, 샘플 점 vs 렌더링 이미지 ([CVF PDF p.1](https://openaccess.thecvf.com/content/CVPR2025/papers/Xi_3D_Dental_Model_Segmentation_with_Geometrical_Boundary_Preserving_CVPR_2025_paper.pdf#page=1) · [HTML](https://arxiv.org/html/2503.23702v1#S1.F1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 원본 IOS, 평균 곡률 히스토그램 시각화, 샘플링된 점, 렌더링 이미지를 나란히 놓고 같은 경계 부위를 확대했다 | 색이 빨갈수록 곡률이 낮다(음의 곡률). 빨간 박스(점)와 파란 박스(이미지)를 비교한다 | **점 샘플에서는 경계가 흐리지만 렌더링 이미지에서는 치아 경계가 또렷하다.** 이 관찰이 두 모듈(곡률 기반 다운샘플링, 이미지 특징 융합)의 출발점이다 |

#### Fig. 2: CrossTooth 구조 ([CVF PDF p.3](https://openaccess.thecvf.com/content/CVPR2025/papers/Xi_3D_Dental_Model_Segmentation_with_Geometrical_Boundary_Preserving_CVPR_2025_paper.pdf#page=3) · [HTML](https://arxiv.org/html/2503.23702v1#S2.F2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 위는 점 네트워크(다운샘플 블록 a, transformer 블록 b, 업샘플 블록 c), 아래는 이미지 네트워크, 오른쪽은 이미지 특징을 점으로 역투영해 합치는 부분(d) | 두 흐름은 **마지막 단계에서만** 만난다. 중간 계층에서는 특징을 교환하지 않는다 | 구조 자체는 단순한 late fusion이다. 저자들도 5절에서 "MLP 하나로 마지막 단계에서만 합치는 것은 국소적으로 충분히 세밀하지 않다"고 한계로 인정했다 |

#### Fig. 3 · Table 1: QEM vs selective downsampling ([CVF PDF p.4–5](https://openaccess.thecvf.com/content/CVPR2025/papers/Xi_3D_Dental_Model_Segmentation_with_Geometrical_Boundary_Preserving_CVPR_2025_paper.pdf#page=4) · [Fig. 3](https://arxiv.org/html/2503.23702v1#S3.F3) · [Table 1](https://arxiv.org/html/2503.23702v1#S3.T1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 같은 스캔을 QEM과 selective downsampling으로 줄인 결과, 경계 밀도 히스토그램(d), 경계점 간 평균 거리(Table 1) | Table 1은 거리라서 낮을수록 경계 점이 촘촘하다. 상악 5.655e-3 → 5.029e-3, 하악 4.797e-3 → 4.052e-3 | 평균 거리가 상악 약 11%, 하악 약 16% 줄었다(리뷰어 계산). 본문 표현은 Fig. 3 캡션 "10–15% 더 높은 밀도", Table 1 캡션 "15% 높은 밀도", 결론 "10–15%"로 조금씩 다르다 |

#### Fig. 4: 정성 비교 ([CVF PDF p.6](https://openaccess.thecvf.com/content/CVPR2025/papers/Xi_3D_Dental_Model_Segmentation_with_Geometrical_Boundary_Preserving_CVPR_2025_paper.pdf#page=6) · [HTML](https://arxiv.org/html/2503.23702v1#S3.F4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 여러 IOS 케이스에서 GT와 8개 방법의 분할 결과. 중요 부위는 빨간 점선 원으로 표시 | 행이 케이스, 열이 방법이다. 원 안의 경계와 인접 치아 혼동을 본다 | MeshSegNet, TSegNet, UpToothSeg는 인접 치아를 섞는다. SimpSegNet, ToothGroupNet, DilatedSegNet은 낫지만 경계에 고립된 noise가 남는다. **3행(치열 중간 결손치)에서는 CrossTooth만 남은 치아 번호를 맞혔고, 4행에서는 치열 끝의 위축된 치아를 분할했다** |

#### Table 2: 3DTeethSeg'22 정량 비교 ([CVF PDF p.7](https://openaccess.thecvf.com/content/CVPR2025/papers/Xi_3D_Dental_Model_Segmentation_with_Geometrical_Boundary_Preserving_CVPR_2025_paper.pdf#page=7) · [HTML](https://arxiv.org/html/2503.23702v1#S4.T2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 7개 비교 방법과 CrossTooth의 mIoU, Boundary IoU, 배경(잇몸) IoU, 좌우 대칭 치아 쌍(T1/T9–T7/T15)별 IoU | 사랑니(T8/T16)는 드물어서 표에서 뺐다 | 모든 열에서 CrossTooth가 최고다. 가장 약한 열은 **T7/T15(제2대구치, 68.055)**로, 모든 방법이 이 열에서 크게 떨어진다. MeshSegNet(Boundary 0.900)과 TSegNet(Boundary 0.000, mIoU 57.239)은 비정상적으로 낮다. 원 논문의 학습 설정이 아니라 "같은 학습 조건(100 epoch, CE)"으로 다시 돌렸기 때문일 수 있다 |

#### Fig. 5 · Table 3: 이미지·점 특징 ablation ([CVF PDF p.7–8](https://openaccess.thecvf.com/content/CVPR2025/papers/Xi_3D_Dental_Model_Segmentation_with_Geometrical_Boundary_Preserving_CVPR_2025_paper.pdf#page=7) · [Fig. 5](https://arxiv.org/html/2503.23702v1#S4.F5) · [Table 3](https://arxiv.org/html/2503.23702v1#S4.T3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 점만 쓴 CrossTooth-point, 이미지만 쓴 CrossTooth-pixel, 둘을 합친 CrossTooth의 결과 비교 | 원 안은 point 단독이 틀렸는데 융합이 고친 부위다 | 융합 이득은 mIoU +0.741, Boundary IoU +0.486이다. **성능의 대부분은 점 네트워크(95.119)와 selective downsampling에서 나온다.** 이미지 단독은 89.488이다 |

#### Table 4 · Table 5: 렌더링 수와 selective downsampling ablation ([CVF PDF p.8](https://openaccess.thecvf.com/content/CVPR2025/papers/Xi_3D_Dental_Model_Segmentation_with_Geometrical_Boundary_Preserving_CVPR_2025_paper.pdf#page=8) · [Table 4](https://arxiv.org/html/2503.23702v1#S4.T4) · [Table 5](https://arxiv.org/html/2503.23702v1#S4.T5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Table 4는 3D-IOSSeg에서 6개 방법에 이미지를 0/32/96/128장 붙였을 때의 mIoU와 Boundary IoU, Table 5는 TSGCNet, HiCANet, CrossTooth에 selective downsampling(SD)을 켜고 끈 결과(두 데이터셋) | Table 4 각 칸은 "0장/32장/96장/128장" 순서다. Table 5 각 칸은 "SD 사용/미사용"이다 | **SD는 모델과 무관하게 효과가 있다.** 3DTeethSeg'22에서 TSGCNet +1.36, HiCANet +1.32, CrossTooth +1.98 mIoU다. 이미지도 모든 방법에서 mIoU를 올린다. 하지만 3D-IOSSeg에서 96장 기준 mIoU는 **DilatedNet 90.51 > CrossTooth 88.59**다. Boundary IoU도 ToothGroup 68.09가 CrossTooth 68.03보다 약간 높다. 이 역전은 본문에서 다루지 않는다 |

**실패 사례** (5절 Discussion, Fig. 4):
- **치아가 적은 구강**: 저자들이 직접 밝힌 한계다. 치아 수가 적으면 경계 예측이 틀린다. "치아 전체 형태와 경계의 연관이 약해지기 때문"으로 추정했다. 임플란트 대상 부분 무치악 환자에게 바로 해당하는 문제다.
- **사랑니**: 개수와 모양이 제각각이고 샘플이 적어서 오분류의 대부분을 차지한다. 사랑니를 포함해 학습했지만 정확도가 낮았다고 썼다(Table 2에는 T8/T16을 제외했다).
- **제2대구치(T7/T15)**: IoU 68.055로 다른 치아(약 91–95)보다 크게 낮다. 본문에서 원인을 분석하지는 않았다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

**(a) Table 2: 3DTeethSeg'22 mIoU (%)**

```mermaid
xychart-beta
    title "3DTeethSeg'22 (random 1440/360 split) - mIoU, Table 2"
    x-axis ["TSegNet", "MeshSegNet", "TeethGNN", "UpToothSeg", "SimpSegNet", "DilatedSegNet", "ToothGroupNet", "CrossTooth"]
    y-axis "mIoU (%)" 50 --> 100
    bar [57.239, 66.130, 74.631, 83.948, 88.450, 91.441, 93.546, 95.860]
```

**(b) Table 2: Boundary IoU (%) (MeshSegNet 0.900, TSegNet 0.000은 축 아래라 생략)**

```mermaid
xychart-beta
    title "Boundary IoU, Table 2"
    x-axis ["UpToothSeg", "SimpSegNet", "DilatedSegNet", "TeethGNN", "ToothGroupNet", "CrossTooth"]
    y-axis "Boundary IoU (%)" 55 --> 85
    bar [62.880, 74.703, 74.899, 76.015, 76.392, 82.058]
```

**(c) Table 5: Selective downsampling 효과, 3DTeethSeg'22 mIoU. 막대 = SD 사용, 선 = SD 미사용**

```mermaid
xychart-beta
    title "Selective downsampling on 3DTeethSeg'22: with SD (bar) vs without (line), Table 5"
    x-axis ["TSGCNet", "HiCANet", "CrossTooth"]
    y-axis "mIoU (%)" 85 --> 97
    bar [91.22, 91.47, 95.86]
    line [89.86, 90.15, 93.88]
```

### 3.2 핵심 수치 표

**Table 2: 3DTeethSeg'22 (무작위 1,440/360 분할, 16,000점, 100 epoch 동일 조건 재학습)**

| 방법 | mIoU ↑ | Boundary IoU ↑ | 잇몸 IoU ↑ | T1/T9 (중절치) | T7/T15 (제2대구치) | 비고 |
| --- | --- | --- | --- | --- | --- | --- |
| TSegNet | 57.239 | 0.000 | 80.694 | 53.274 | 27.043 | 2단계 방식, 재학습 조건에서 매우 낮음 |
| MeshSegNet | 66.130 | 0.900 | 86.812 | 62.779 | 40.132 |  |
| TeethGNN | 74.631 | 76.015 | 93.978 | 66.285 | 43.760 |  |
| UpToothSeg | 83.948 | 62.880 | 93.358 | 84.876 | 48.312 |  |
| SimpSegNet | 88.450 | 74.703 | 94.566 | 84.340 | 59.953 |  |
| DilatedSegNet | 91.441 | 74.899 | 95.558 | 92.562 | 62.699 |  |
| ToothGroupNet | 93.546 | 76.392 | 95.584 | 93.397 | 65.129 | 3DTeethSeg'22 1위(CGIP) 방법 |
| **CrossTooth** | **95.860** | **82.058** | **96.410** | **95.005** | **68.055** | +2.314 / +5.666 vs ToothGroupNet |

**Table 4: 3D-IOSSeg, 렌더링 이미지 수별 (0 / 32 / 96 / 128장)**

| 방법 | FLOPs | mIoU | Boundary IoU |
| --- | --- | --- | --- |
| SimpSegNet | 64.46G | 67.71 / 87.07 / 88.33 / 88.46 | 51.10 / 66.99 / 63.36 / 63.05 |
| ToothGroup | 8.53G | 84.62 / 89.64 / 87.46 / 89.76 | 63.57 / 67.62 / **68.09** / **68.44** |
| DilatedNet | 139.20G | 83.60 / **90.64** / **90.51** / **90.74** | 37.12 / 47.07 / 53.55 / 50.87 |
| TSGCNet | 174.85G | 76.45 / 84.75 / 85.63 / 85.94 | 59.92 / 64.09 / 65.30 / 64.82 |
| HiCANet | 97.11G | 78.77 / 86.26 / 87.92 / 88.05 | 64.78 / 66.01 / 67.17 / 66.57 |
| CrossTooth | **5.05G** | **86.11** / 87.88 / 88.59 / 88.79 | **65.30** / 66.21 / 68.03 / 66.65 |

이미지 특징 추출기 PSPNet은 7.08G FLOPs다. 렌더링 비용과 전체 추론 시간은 보고되지 않았다(원문 미확인).

### 3.3 Ablation: 무엇이 효과가 있었나

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| 이미지 특징 제거 (CrossTooth-point, Table 3) | mIoU 95.860 → 95.119 (−0.741), Boundary IoU 82.058 → 81.572 (−0.486) | 이미지 융합 이득은 1포인트도 안 된다. 저자들도 "단순한 융합 전략" 탓이라고 썼다 |
| 점 특징 제거 (CrossTooth-pixel, Table 3) | mIoU 89.488 | 2D만으로는 한계가 뚜렷하다. 3DTeethSeg'22에서 2D 다시점 방식(FiboSeg)의 TSA가 낮았던 것과 같은 경향이다 |
| Selective downsampling 제거 (Table 5, 3DTeethSeg'22) | CrossTooth mIoU 95.86 → 93.88, B-IoU 82.05 → 80.73 / TSGCNet 91.22 → 89.86 / HiCANet 91.47 → 90.15 | **가장 큰 단일 효과.** 다른 모델에 붙여도 +1.3 mIoU 안팎이다. SD 없이도 CrossTooth(93.88)는 ToothGroupNet(93.546)보다 약간 높다 |
| Selective downsampling 제거 (Table 5, 3D-IOSSeg) | CrossTooth B-IoU 65.30 → 62.07, TSGCNet B-IoU 59.92 → 52.49 | 경계 IoU에서 효과가 더 크다(최대 +7.4) |
| 렌더링 이미지 수 0 → 32 → 96 → 128 (Table 4) | 모든 방법에서 mIoU는 대체로 오르지만 Boundary IoU는 96장 이후 대부분 떨어진다 | 저자들이 96장을 고른 근거다. 다만 ToothGroup은 96장에서 mIoU가 오히려 떨어진다(89.64 → 87.46) |

**Table 4·5 사이의 불일치**: Table 4에서 "이미지 0장" CrossTooth의 3D-IOSSeg 값(86.11 / 65.30)이 Table 5의 "SD 사용" CrossTooth² 값과 같다. TSGCNet(76.45 / 59.92)과 HiCANet(78.77 / 64.78)도 마찬가지다. 그렇다면 Table 5의 3D-IOSSeg 실험은 이미지 없이 돌린 것으로 보인다. 반면 3DTeethSeg'22의 CrossTooth¹(95.86)은 이미지를 포함한 전체 모델 값이다. 두 데이터셋의 실험 조건이 같은지 본문에서 확인할 수 없다.

## 4. 방법 핵심

- **입력/출력**: 입력은 selective downsampling으로 줄인 16,000점(정규화 좌표 + 법선, 6차원)과 스캔당 96장 렌더링(1024×1024)이다. 출력은 점별 17 클래스(잇몸 T0 + 치아 T1–T16)와 경계 이진 마스크다. 상·하악은 방향을 고정해 같은 라벨 체계를 쓴다. 원본 메쉬 해상도로 라벨을 되돌리는 방법은 본문에 없다(원문 미확인).
- **백본**: 점 쪽은 Point Transformer(5 stage, 채널 32/64/128/256/512, 다운샘플 비율 1/4/4/4/4, kNN 8/16/16/16/16, BN + ReLU), 이미지 쪽은 PSPNet이다.
- **핵심 아이디어**:
  1. **Selective downsampling**: QEM edge collapse 비용에 두 끝점 평균 곡률로 정한 계수를 곱한다. 음의 곡률 edge는 k=10이라 잘 접히지 않고, 양의 곡률 edge는 k=1이다. 매 반복마다 곡률을 다시 계산한다(Algorithm 1).
  2. **경계 강조 렌더링**: crown 위에서 수직으로 내리쬐는 평행광이 경계 대비를 가장 크게 만든다는 것을 실험으로 찾았다. 상반구 위경도를 균등 분할한 위치에 카메라를 두고, 광축이 스캔 중심을 지나게 했다. Pyrender, 흰색 directional light, intensity 2를 썼다.
  3. **Cross-modal late fusion**: 시점별 픽셀 예측을 점에 대응시켜 평균하고 one-hot으로 인코딩한다. 이를 점 네트워크 마지막 decoder 특징과 concat한 뒤 MLP로 합친다(식 2).
- **손실 함수**: 이미지와 점 분할 모두 CE, 점에는 CBL을 더한다(식 5). 경계점 정의는 "k=8 최근접 이웃 중 절반 넘게 다른 클래스인 점"이고, 경계 손실은 마지막 decoder에서만 계산한다.
- **학습 설정**: RTX 3090, 100 epoch, Adam, batch 4, lr 1e-3에서 cosine으로 1e-6까지 감소. augmentation은 bounding box 크기 대비 [−0.1, 0.1] 균등 이동과 N(0,1)에서 뽑은 각도의 회전(단위 미기재)이다. 비감독 경계 품질 지표로 Table 1의 경계점 평균 거리를 썼다. 비교 방법 7개도 공식 구현을 같은 조건으로 다시 학습했다. 추론 시간은 보고되지 않았다(원문 미확인).

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 경계 문제를 **데이터 전처리(다운샘플링)** 수준에서 풀었다. selective downsampling은 모델에 독립적이라 TSGCNet, HiCANet에 붙여도 +1.3 mIoU 안팎을 얻는다 | **공식 split이 아닌 무작위 1,440/360 분할**이다. 챌린지 리더보드나 다른 논문 수치와 직접 비교할 수 없고, 분할 목록도 공개하지 않았다(원문 미확인) |
| Boundary IoU를 별도 지표로 보고해 경계 개선을 정량화했다 | semantic 분할(17 클래스)만 한다. instance 분리와 FDI 사분면 구분이 없다. 3DTeethSeg'22 공식 지표(TLA/TSA/TIR)로는 평가하지 않았다 |
| 점 네트워크 연산량이 5.05G FLOPs로 비교 방법 중 가장 가볍다(PSPNet 7.08G 별도) | 이미지 융합 이득이 +0.74 mIoU로 작다. 3D-IOSSeg에서는 이미지를 붙인 DilatedNet이 mIoU 우위인데 본문은 이를 다루지 않는다 |
| 7개 비교 방법을 공식 구현으로 같은 조건에서 다시 학습해 비교했다 | 비교 방법을 "같은 조건(100 epoch, CE)"으로 돌려 TSegNet(57.2), MeshSegNet(Boundary 0.9)처럼 원 논문보다 크게 낮은 값이 나왔다. 비교의 공정성에 의문이 있다. 반복 실행 편차나 통계 검정도 없다 |
|  | 치아가 적은 구강과 사랑니에서 실패한다(저자 인정). 런타임, 렌더링 비용, 원본 해상도 복원 방법이 없다 |

**재현성**: 코드 △ ([XiShuFan/CrossTooth_CVPR2025](https://github.com/XiShuFan/CrossTooth_CVPR2025). README에 따르면 **점 특징만 쓰는 추론 스크립트**, 비교 방법 코드(`compete`), 렌더링 스크립트(`prepare_data`)만 있고 "More details will be released later"라고 적혀 있다. 이미지 융합 전체 모델의 학습 코드는 확인하지 못했다. GitHub에 LICENSE 파일 없음) · 가중치 △ (점 단독 모델 `models/PTv1/point_best_model.pth`만 공개) · 데이터 ☑ (3DTeethSeg'22 = Teeth3DS, CC BY-NC-ND 4.0. 저자들의 1,440/360 분할 목록은 미확인)

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**
  - **Selective downsampling**: 가장 가져다 쓰기 쉬운 아이디어다. QEM 구현(예: Open3D, PyMeshLab의 quadric decimation)에 곡률 가중치만 더하면 된다. 어떤 IOS 분할 모델 앞에도 붙일 수 있고, 논문에서는 +1.3–2.0 mIoU, 경계 IoU 최대 +7.4를 얻었다. **잇몸 경계선이 로봇 경로 계획의 안전 영역 경계가 되는 우리 용도에 직접 맞는다.**
  - **Boundary IoU 지표**: TSA(치아별 F1)가 놓치는 경계 품질을 잰다. "k=8 이웃 중 절반 넘게 다른 클래스면 경계점"이라는 정의는 그대로 가져다 쓸 수 있다. 다만 로봇용으로는 경계선 사이 거리(mm)도 함께 재야 한다.
  - **점 단독 추론 코드**: 공개된 점 단독 가중치로 우리 IOS에서 바로 경계 품질을 확인해 볼 수 있다. 이 가중치가 Table 3의 CrossTooth-point(mIoU 95.119)와 같은 모델인지는 원문 미확인이다.
- **주의할 점**
  - **라벨 체계 차이**: 출력은 T1–T16(상·하악 공통)이고 FDI 번호나 instance ID가 아니다. 로봇 계획에서 "어느 치아인가"를 알려면 상·하악 정보와 좌우 판정을 더해 FDI로 바꾸는 후처리가 필요하다. 같은 번호의 치아가 둘 이상 붙어 있으면 분리할 방법이 없다.
  - **결손치 환자 약점**: 저자들이 직접 "치아가 적은 구강에서 경계 예측이 틀린다"고 밝혔다. 임플란트 대상(부분 무치악)이 주 사용처인 우리에게는 가장 큰 리스크다. 자체 데이터로 반드시 검증해야 한다.
  - **라이선스**: 코드 저장소에 LICENSE 파일이 없다. 기본적으로 재사용 권리가 없으므로 사내 제품 통합 전에 저자에게 문의해야 한다. 가중치는 Teeth3DS(CC BY-NC-ND 4.0)로 학습됐으므로 상업 사용에는 Udini 라이선스 문제도 따라온다.
  - **비교 수치 해석**: 무작위 분할에 비교 방법을 다시 학습한 결과라서 "ToothGroupNet 대비 +2.3"은 이 논문의 조건 안에서만 성립한다. 3D-IOSSeg에서는 우위가 뒤집히는 경우도 있다.
  - **실행 비용 미지수**: 스캔당 96장 렌더링 + PSPNet 96회 추론이 필요한데 시간을 보고하지 않았다. 수술 중 실시간 갱신이 필요한 용도라면 이미지 분기를 빼고 점 단독 + selective downsampling만 쓰는 것이 현실적이다. 이미지 분기의 이득은 +0.74 mIoU에 불과하다.
- **다음 액션**
  - [ ] selective downsampling(곡률 가중 QEM)을 구현해 ToothGroupNetwork 입력 전처리로 붙이고 Teeth3DS에서 boundary IoU 변화 측정 (담당: 미정, 기한: 미정)
  - [ ] 공개 점 단독 가중치로 자체 IOS(부분 무치악 포함) 10–20건 추론, 경계 거리(mm)와 결손치 케이스 실패율 확인 (담당: 미정, 기한: 미정)
  - [ ] T1–T16 → FDI 변환 및 instance 분리 후처리 설계 (담당: 미정, 기한: 미정)
  - [ ] 저자에게 코드 라이선스와 전체(이미지 융합) 학습 코드 공개 계획 문의 (담당: 미정, 기한: 미정)

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [3DTeethSeg'22 Challenge (Ben-Hamadou et al., 2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 선행 연구. 평가 데이터 출처이자 비교 대상 ToothGroupNet(1위 CGIP)의 출처 |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../2022/2022_BenHamadou_Teeth3DS.md) | 선행 연구. 데이터셋 논문(라이선스 CC BY-NC-ND 4.0) |
| [MeshSegNet (Lian et al., TMI 2020)](../2020/2020_Lian_MeshSegNet.md) | 비교 대상. Table 2에서 mIoU 66.130 |
| [TSegNet (Cui et al., MedIA 2021)](../2020/2020_Cui_TSegNet.md) | 비교 대상. Table 2에서 mIoU 57.239(재학습 조건) |
| [TSGCNet (Zhang et al., CVPR 2021)](../2021/2021_Zhang_TSGCNet.md) | 비교 대상. selective downsampling ablation(Table 5)의 베이스라인 |
| [TSegFormer (Xiong et al., MICCAI 2023)](../2023/2023_Xiong_TSegFormer.md) | 관련 연구. 2.2절에서 인용한 Transformer 기반 IOS 분할 |
| [Xu et al. 3D Tooth Segmentation and Labeling (TVCG)](../2018/2018_Xu_ToothSegLabeling.md) | 선행 연구. surface reduction 계열 전처리를 쓴 예로 인용 |
| [Mask-MCNet (Zanjani et al., 2021)](../2021/2021_Zanjani_MaskMCNet.md) | 관련 연구. 같은 1저자(Zanjani)의 Monte Carlo 비균일 재샘플링 계열(본문 [41]은 MIDL 2019 논문, 관계 세부는 해당 리뷰 참조) |
| [3DTeethSAM (Lu et al., 2025)](../2026/2026_Lu_3DTeethSAM.md) | 동시대 연구. SAM2 기반 IOS 치아 분할(관계 세부는 해당 리뷰 참조) |
| [BATISNet (2025)](../2025/2025_BATISNet.md) | 동시대 연구. 경계 인지 IOS 분할(관계 세부는 해당 리뷰 참조) |
| [TSegAgent (2026)](../2026/2026_TSegAgent.md) | 후속 연구(관계 세부는 해당 리뷰 참조) |
| [PointGroup (Jiang et al., CVPR 2020)](../2020/2020_Jiang_PointGroup.md) | 관련 연구. CrossTooth에 없는 instance 분리 단계를 붙일 때 참고할 offset + 군집 방식 |
| [OneFormer3D (Kolodiazhnyi et al., CVPR 2024)](../2024/2024_Kolodiazhnyi_OneFormer3D.md) | 관련 연구. semantic과 instance를 통합한 일반 3D 분할(관계 세부는 해당 리뷰 참조) |
| [STSR 2025 Challenge](../../cbct/2025/2025_STSRChallenge.md) | 관련 연구. CBCT-IOS 정합. IOS 경계 정확도가 정합 품질에 영향을 준다 |
| [ToothFairy2 Challenge (Bolelli et al., MedIA 2026)](../../cbct/2026/2026_Bolelli_ToothFairy2Challenge.md) | 관련 연구. CBCT 쪽 치아·턱뼈·하치조관 분할. IOS 결과와 융합할 대상 |
