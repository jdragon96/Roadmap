# [AnySplat] AnySplat: Feed-forward 3D Gaussian Splatting from Unconstrained Views

> **한 줄 요약**: VGGT(3D foundation model)의 geometry transformer 위에 Gaussian·깊이·카메라 head 세 개와 **미분 가능한 voxelization**을 얹어, 포즈도 내부 파라미터도 없는 이미지 몇 장~수백 장을 한 번의 forward pass로 3D Gaussian + 카메라 파라미터로 바꾸는 모델로, 3D 라벨 없이 VGGT pseudo-label 증류와 렌더링 손실만으로 학습해 Mip-NeRF360 16-view zero-shot PSNR 21.85(NoPoSplat 15.47)를 0.767 s에 내고, 32-view 이상에서는 10분 걸리는 3D-GS와 비슷한 품질을 수 초에 낸다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Lihan Jiang\*, Yucheng Mao, Linning Xu, Tao Lu, Kerui Ren, Yichen Jin, Xudong Xu, Mulin Yu, Jiangmiao Pang, Feng Zhao†(교신), Dahua Lin, Bo Dai (총 12명. arXiv HTML에는 Jiang 옆에만 "Equal Contribution, Alphabetical Order" 주석이 있어 동등 기여자 범위는 **원문 미확인**) · USTC, Shanghai AI Laboratory, CUHK, Brown University, SJTU, HKU |
| 학회/저널 · 연도 | ACM Transactions on Graphics 44(6), SIGGRAPH Asia 2025 (GitHub README·인용 정보, DOI 10.1145/3763326, Crossref 2025-12). arXiv v1 2025-05-29, v2 2025-09-15 |
| 링크 | [Paper (DOI)](https://doi.org/10.1145/3763326) · [arXiv](https://arxiv.org/abs/2505.23716) · [arXiv HTML v2](https://arxiv.org/html/2505.23716v2) · [Project](https://city-super.github.io/anysplat/) · [Code (MIT)](https://github.com/InternRobotics/AnySplat) · [Weights (HF lhjiang/anysplat, MIT 표기)](https://huggingface.co/lhjiang/anysplat) · Data: 공개 데이터셋 9종(아래) |
| 태스크 | Pose-free feed-forward NVS + 카메라 추정: 보정 안 된 다시점 이미지 → 3D Gaussian + 이미지별 내·외부 파라미터 |
| 대상 장면 | 물체 중심부터 실내·실외·도시 규모까지(Fig. 6: LLFF, DTU, MegaNeRF, LERF, VR-NeRF, Waymo 등). 정량 평가는 실내 위주(Mip-NeRF360 실내 4장면, VR-NeRF 4장면) + MatrixCity(200뷰) |
| 데이터 | 학습: Hypersim, ARKitScenes, BlendedMVS, ScanNet++, CO3Dv2, Objaverse, Unreal4K, WildRGBD, DL3DV (9종, Table 6, 이미지만 사용·3D 라벨 미사용) · 평가(zero-shot): Mip-NeRF360(bonsai, counter, kitchen, room), VR-NeRF(apartment, kitchen, raf_furnishedroom, workshop), MatrixCity, 포즈 평가 RealEstate10K(학습 미포함)·CO3Dv2 · 최대 448 px(긴 변) |
| 핵심 지표 | PSNR / SSIM / LPIPS (Table 1): Mip-NeRF360 16-view 21.85 / 0.670 / 0.250 (0.767 s), VR-NeRF 16-view 22.32 / 0.784 / 0.304, Mip-NeRF360 32-view 22.31 / 0.688 / 0.247 (1.4 s, 3D-GS 22.19는 10분) · 재구성 시간 0.171 s(3뷰) ~ 4.1 s(64뷰) · #Gaussians: voxelization으로 30–70% 제거, Hypersim ablation 3.45M(없으면 4.82M) · **포즈·내부 파라미터 불필요** · 모델 약 886M 파라미터 |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#feed-forward-3DGS` `#pose-free` `#uncalibrated` `#VGGT` `#3D-foundation-model` `#differentiable-voxelization` `#pseudo-label-distillation` `#sparse-to-dense` `#zero-shot`

---

## 1. 3줄 요약

1. **문제** — pixelSplat·MVSplat 같은 feed-forward 3DGS는 정확한 포즈가 필요하고, 포즈 없는 방법(NoPoSplat, FLARE)은 2–24장 수준의 sparse 입력에 묶여 있다. 픽셀마다 Gaussian을 하나씩 두면 뷰가 32장을 넘을 때 Gaussian 수와 메모리가 선형으로 폭증한다. 반대로 3D-GS 같은 최적화 방법은 장면당 10분이 걸리고 COLMAP이 sparse 입력에서 자주 실패한다.
2. **방법** — VGGT로 초기화한 24층 alternating-attention transformer 뒤에 카메라 head, 깊이 head, Gaussian head를 두고, 깊이를 예측 포즈로 역투영해 픽셀별 Gaussian을 만든 뒤, 신뢰도 softmax 가중으로 voxel(ε = 0.002) 안의 Gaussian을 합치는 **미분 가능한 voxelization**으로 개수를 줄인다. 학습은 입력 뷰 렌더링 손실 + 깊이-렌더 깊이 일관성 + VGGT pose/depth pseudo-label 증류로만 한다(3D GT 없음).
3. **결과** — sparse 16-view에서 Mip-NeRF360 PSNR 21.85(NoPoSplat 15.47, FLARE 13.21), VR-NeRF 22.32(17.66, 17.02). dense 32-view에서 3D-GS(VGGT 초기화, 10분)와 비슷하거나 나은 품질을 1.4 s에 낸다(Table 1). 포즈 AUC@30도 VGGT보다 소폭 높다(Table 4).

## 2. 그림으로 보는 논문

> 그림 링크는 arXiv HTML v2의 figure anchor다. 읽는 순서: Fig. 1(개요) → Fig. 2(파이프라인) → Fig. 3·9(정성 비교) → Fig. 5(Gaussian 수·메모리) → Fig. 4·7(post-optimization) → Fig. 8(다시점 일관성) → Fig. 6(장면 규모별 예시) → Fig. 10(실패 사례).

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 보정 안 된 이미지 N장<br/>학습 2-24장, 추론 수백 장까지<br/>긴 변 최대 448 px"] --> B["DINOv2 patchify<br/>p=14, d=1024<br/>뷰마다 camera token 1 + register 4"]
    B --> C["Geometry transformer<br/>24층 alternating attention<br/>frame attention 과 global attention 교대<br/>VGGT 가중치로 초기화"]
    C --> D["Camera head F_C<br/>self-attention 4층 + linear<br/>9차원 pose, 첫 카메라 = identity"]
    C --> E["Depth head F_D (DPT)<br/>깊이 D + 신뢰도 C_D"]
    C --> F["Gaussian head F_G<br/>DPT 특징 + 얕은 CNN 외관 특징<br/>opacity, rotation, scale, SH, 신뢰도 C_g"]
    D --> G["깊이를 예측 포즈로 역투영<br/>픽셀별 Gaussian 중심"]
    E --> G
    G --> H["Differentiable voxelization<br/>voxel 0.002, 신뢰도 softmax 가중 합<br/>Gaussian 30-70% 감소"]
    F --> H
    H --> I["3DGS rasterizer<br/>입력 뷰 이미지 + 깊이 렌더링"]
    I --> J["손실<br/>MSE + 0.05 perceptual<br/>+ 0.1 L_g 렌더 깊이 vs head 깊이, 신뢰도 상위 30%<br/>+ 10 L_p VGGT pose 증류 Huber<br/>+ 1 L_d VGGT depth 증류"]
    H -.-> K["선택: post-optimization<br/>opacity 0.01 미만 제거 후<br/>Gaussian + 포즈 1,000-3,000 step"]
```

학습 손실은 **입력(context) 뷰만** 다시 렌더링해서 계산한다. 새 시점 감독이 없으므로, 증류 손실이 없으면 모델이 입력 뷰에 과적합해 형상·포즈가 무너진다(Table 5: PSNR 18.25 → 7.28).

### 2.2 핵심 Figure 해설

#### Fig. 1 — 개요 ([원문 보기](https://arxiv.org/html/2505.23716v2#S0.F1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| sparse부터 dense까지 다양한 촬영을 수 초 만에 3D Gaussian 장면으로 변환 | 입력 이미지 묶음과 결과 3D 장면 | 보정·장면별 최적화 없이 "아무 사진이나" 넣는다는 것이 제목의 "Any" |

#### Fig. 2 — AnySplat 구조 ([원문 보기](https://arxiv.org/html/2505.23716v2#S3.F2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| geometry encoder → F_G, F_D, F_C 세 head → 픽셀별 Gaussian → voxelization → 렌더링, RGB 손실과 기하 손실(VGGT pseudo-geometry) | 왼쪽 입력, 가운데 head 세 개, 오른쪽 손실 | 구조는 사실상 **VGGT + Gaussian head + voxelization**. 3D GT 없이 VGGT를 선생으로 쓰는 증류 학습 |

#### Fig. 3 — 정성 비교, sparse·dense ([원문 보기](https://arxiv.org/html/2505.23716v2#S4.F3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| sparse에서 NoPoSplat·FLARE, dense에서 3D-GS·Mip-Splatting과 비교(Mip-NeRF360, VR-NeRF) | 방법별 새 시점 렌더링 | 날카로운 경계·세부 묘사가 좋다. 최적화 방법은 학습 뷰에 과적합해 새 시점에 아티팩트 |

#### Fig. 9 — 추가 정성 비교 ([원문 보기](https://arxiv.org/html/2505.23716v2#S5.F9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 3과 같은 비교의 추가 예시 | GT와 약간 어긋난 정렬은 추정 포즈 오차 때문이라고 캡션이 명시 | pose-free 방법은 **렌더링 자체보다 포즈 정합**이 지표를 좌우한다는 점을 보여준다 |

#### Fig. 5 — Gaussian 수와 GPU 메모리 증가 ([원문 보기](https://arxiv.org/html/2505.23716v2#S4.F5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 입력 뷰 수에 따른 Gaussian 수·렌더링 메모리, voxelization 유무 비교 | 없으면 대략 선형 증가, 있으면 sublinear로 늘다가 포화 | dense 입력을 받기 위한 핵심 장치. 구체 수치는 그래프에만 있고 본문 숫자는 **원문 미확인** |

#### Fig. 4 · Fig. 7 — InstantSplat-VGGT 비교와 post-optimization ([Fig. 4](https://arxiv.org/html/2505.23716v2#S4.F4) · [Fig. 7](https://arxiv.org/html/2505.23716v2#S5.F7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 4: Mip-NeRF360 room에서 VGGT 초기화 + 1,000 iteration 최적화(InstantSplat-VGGT)와 비교. Fig. 7: MatrixCity 200뷰에서 post-optimization 전후 | 같은 시점 렌더링 비교 | feed-forward 결과는 **좋은 초기값**이다. 1,000 step(약 2분) 추가 최적화로 16-view PSNR 21.85 → 25.51(Table 3) |

#### Fig. 8 — 다시점 깊이 일관성 개선 ([원문 보기](https://arxiv.org/html/2505.23716v2#S5.F8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 학습 0 → 10k step 동안 head 깊이와 Gaussian 렌더 깊이의 정합 변화(Hypersim) | 초기엔 층(layer)처럼 어긋나다가 점점 일치 | VGGT 단독은 뷰마다 깊이가 따로 놀아 점군에 겹층이 생기는데, 렌더링 감독이 이를 정리한다 |

#### Fig. 6 — 장면 규모·뷰 밀도별 예시 ([원문 보기](https://arxiv.org/html/2505.23716v2#S5.F6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 위에서 아래로 입력 수 증가(극 sparse → dense), 장면 규모 증가(LLFF·DTU 물체 → MegaNeRF·LERF·HorizonGS → VR-NeRF·Waymo) | 행마다 입력·Gaussian·GT·새 시점 | 물체 중심 근거리(DTU, LLFF)부터 도시 규모까지 한 모델로 처리한다는 범용성 시연(정량 지표는 없음) |

#### Fig. 10 — 실패 사례 ([원문 보기](https://arxiv.org/html/2505.23716v2#A1.F10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 조명 변화·일시적 가림(Brandenburg Gate), (b) 세단의 **정반사 하이라이트**(Ref-NeRF), (c) 움직이는 버스(DAVIS), (d) 자전거 바퀴살 같은 **얇은 구조**(Mip-NeRF360) | 각 경우의 아티팩트 | 하이라이트·움직임·얇은 구조 모두 구강 장면의 특성(타액 광택, 혀·볼 움직임, 얇은 기구·치간)과 겹친다 |

**실패 사례**: 하늘, 정반사 하이라이트, 얇은 구조에서 아티팩트가 남고, 렌더링 기반 손실은 동적 장면·조명 변화에서 불안정할 수 있다. Gaussian 수가 입력 수·voxel 해상도와 함께 늘어 매우 높은 해상도나 매우 많은 뷰에서는 느려진다(결론). 반복 텍스처에 대한 강건성도 향후 과제로 명시.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Sparse 16-view, Mip-NeRF360 PSNR (Table 1, zero-shot):

```mermaid
xychart-beta
    title "Table 1 Mip-NeRF360 16-view PSNR (dB)"
    x-axis ["NoPoSplat", "FLARE", "AnySplat"]
    y-axis "PSNR (dB)" 10 --> 24
    bar [15.47, 13.21, 21.85]
```

Sparse 16-view, VR-NeRF PSNR (Table 1):

```mermaid
xychart-beta
    title "Table 1 VR-NeRF 16-view PSNR (dB)"
    x-axis ["NoPoSplat", "FLARE", "AnySplat"]
    y-axis "PSNR (dB)" 10 --> 24
    bar [17.66, 17.02, 22.32]
```

Dense 32-view, Mip-NeRF360 PSNR (Table 1; 3D-GS 10분, Mip-Splatting 11분, AnySplat 1.4 s):

```mermaid
xychart-beta
    title "Table 1 Mip-NeRF360 32-view PSNR (dB)"
    x-axis ["3D-GS", "Mip-Splatting", "AnySplat"]
    y-axis "PSNR (dB)" 20 --> 23
    bar [22.19, 22.07, 22.31]
```

AnySplat 재구성 시간 vs 입력 뷰 수 (Table 1, Mip-NeRF360, 초):

```mermaid
xychart-beta
    title "Table 1 AnySplat reconstruction time (s)"
    x-axis ["3 views", "6 views", "16 views", "32 views", "48 views", "64 views"]
    y-axis "seconds" 0 --> 4.5
    bar [0.171, 0.297, 0.767, 1.4, 2.7, 4.1]
```

### 3.2 핵심 수치 표

Table 1 — Sparse (NoPoSplat, FLARE와 비교), PSNR / SSIM / LPIPS, 괄호는 재구성 시간(s):

| 데이터셋 | 방법 | 3 views | 6 views | 16 views |
| --- | --- | --- | --- | --- |
| Mip-NeRF360 | NoPoSplat | **16.36** / 0.430 / 0.453 (0.119) | 15.92 / 0.416 / 0.541 (0.290) | 15.47 / 0.361 / 0.606 (1.198) |
| Mip-NeRF360 | FLARE | 13.52 / 0.350 / 0.601 (0.271) | 15.35 / 0.407 / 0.573 (0.415) | 13.21 / 0.348 / 0.695 (1.201) |
| Mip-NeRF360 | **AnySplat** | 16.20 / **0.550** / **0.349** (0.171) | **18.32** / **0.524** / **0.329** (0.297) | **21.85** / **0.670** / **0.250** (0.767) |
| VR-NeRF | NoPoSplat | 18.37 / 0.707 / 0.437 | 17.57 / 0.704 / 0.466 | 17.66 / 0.720 / 0.472 |
| VR-NeRF | FLARE | 18.58 / 0.717 / 0.470 | 18.26 / 0.717 / 0.477 | 17.02 / 0.709 / 0.510 |
| VR-NeRF | **AnySplat** | **20.63** / **0.738** / **0.339** | **21.57** / **0.729** / **0.356** | **22.32** / **0.784** / **0.304** |

Table 1 — Dense (3D-GS, Mip-Splatting은 VGGT 포즈·점군 초기화, 30K iteration):

| 데이터셋 | 방법 | 32 views | 48 views | 64 views |
| --- | --- | --- | --- | --- |
| Mip-NeRF360 | 3D-GS | 22.19 / 0.640 / 0.248 (10 min) | 21.86 / 0.636 / 0.274 (10 min) | 21.71 / 0.626 / 0.300 (10 min) |
| Mip-NeRF360 | Mip-Splatting | 22.07 / 0.643 / 0.256 (11 min) | 21.79 / 0.625 / 0.275 (11 min) | **21.78** / **0.638** / 0.299 (11 min) |
| Mip-NeRF360 | **AnySplat** | **22.31** / **0.688** / **0.247** (1.4 s) | **21.90** / **0.652** / **0.273** (2.7 s) | 21.15 / 0.589 / **0.272** (4.1 s) |
| VR-NeRF | 3D-GS | 22.37 / 0.774 / 0.302 | **22.86** / 0.780 / 0.306 | 22.10 / 0.770 / 0.315 |
| VR-NeRF | Mip-Splatting | 22.41 / 0.768 / 0.316 | 22.55 / 0.772 / 0.314 | 21.75 / 0.760 / 0.326 |
| VR-NeRF | **AnySplat** | **23.09** / **0.781** / **0.230** | 22.58 / **0.785** / **0.238** | **22.13** / **0.779** / **0.250** |

- Mip-NeRF360 64-view는 PSNR·SSIM에서 3D-GS·Mip-Splatting이 앞선다. "dense에서 최적화 방법을 능가"는 모든 칸에서 성립하지는 않는다.
- 평가 시 포즈 정렬: AnySplat은 context/전체 집합 평균 스케일 비율로 스케일만 보정. 비교군은 첫 카메라 identity + 중앙값 거리로 평행이동 스케일 정렬.
- 시간 측정 GPU 종류는 **원문 미확인**. 시간은 "3D 장면 재구성 시간"이며, 이후 렌더링 속도(FPS)는 따로 보고되지 않았다.
- 본문 4.2절은 "입력 뷰가 늘수록 추론 시간이 빨라진다"고 쓰지만 표의 시간은 뷰 수와 함께 증가한다(본문-표 불일치).

Table 2·3 — Post-optimization:

| 설정 | 방법 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 시간 |
| --- | --- | --- | --- | --- | --- |
| MatrixCity 200뷰 | 3D-GS | 19.10 | 0.614 | 0.450 | 10 min |
| MatrixCity 200뷰 | Mip-Splatting | 18.20 | 0.556 | 0.485 | 11 min |
| MatrixCity 200뷰 | AnySplat | 19.46 | 0.574 | 0.446 | 33 s |
| MatrixCity 200뷰 | AnySplat + 1,000 step | 20.81 | 0.635 | 0.519 | 2 min |
| MatrixCity 200뷰 | AnySplat + 3,000 step | **21.64** | **0.671** | **0.421** | 7 min |
| Mip-NeRF360 16뷰 | InstantSplat-VGGT(1,000 iter) | 23.38 | 0.677 | 0.268 | 3 min |
| Mip-NeRF360 16뷰 | AnySplat | 21.85 | 0.670 | 0.250 | 0.767 s |
| Mip-NeRF360 16뷰 | AnySplat + 1,000 step | **25.51** | **0.813** | **0.115** | 2 min |

Table 4 — 카메라 포즈 추정 AUC (10프레임, RE10K는 두 모델 모두 학습 미포함):

| 방법 | RE10K AUC@30 / 20 / 10 / 5 | CO3Dv2 AUC@30 / 20 / 10 / 5 |
| --- | --- | --- |
| VGGT | 89.1 / 84.9 / 74.1 / 56.9 | 74.9 / 67.2 / 50.4 / 31.2 |
| **AnySplat** | **89.2 / 85.1 / 74.6 / 57.9** | **78.3 / 71.6 / 56.9 / 39.2** |

Table 7(부록) — 같은 테스트 뷰 고정, Mip-NeRF360 dense: AnySplat 32 / 48 / 64뷰 PSNR 16.59 / 18.72 / 19.57, 3D-GS 17.25 / 18.62 / 19.05, Mip-Splatting 16.95 / 18.39 / 18.94. 테스트 뷰를 고정하면 절대값이 Table 1보다 크게 낮아진다(뷰 선택에 따라 지표가 크게 흔들림).

### 3.3 Ablation — 무엇이 효과가 있었나

Table 5 (Hypersim):

| 제거·변경한 구성요소 | 성능 변화 (PSNR / SSIM / LPIPS · δ1 / AbsRel · #GS) | 해석 |
| --- | --- | --- |
| 전체 모델 | 18.25 / 0.648 / 0.279 · 96.3 / 5.9 · 3.45M | 기준 |
| 증류 손실 제거 | 7.28 / 0.217 / 0.832 · 75.5 / 14.7 · 4.80M | **붕괴**. 새 시점 감독이 없어 입력 뷰 과적합, 포즈·깊이 실패 |
| 기하 일관성 손실 제거 | 18.20 / 0.635 / 0.285 · 94.7 / 7.6 · 3.52M | 렌더링은 거의 같지만 깊이 일관성 악화(AbsRel 5.9 → 7.6) |
| 미분 가능 voxelization 제거 | 17.77 / 0.609 / 0.303 · 95.8 / 5.7 · 4.82M | Gaussian 약 40% 증가에 품질은 오히려 낮음(중복 primitive 아티팩트) |
| AA transformer 층 동결 | 17.90 / 0.616 / 0.306 · 96.5 / 5.3 · 3.51M | 깊이는 좋지만 렌더링 하락 |
| transformer 전체 동결 | 17.84 / 0.621 / 0.330 · 95.3 / 6.6 · 3.40M | 렌더링 하락 |

본문은 "vision tokenizer만 동결하고 AA 층은 학습"하는 설정이 가장 좋다고 서술(전체 동결 대비 +0.41 dB, AA 동결 대비 +0.35 dB). voxelization 절의 본문 문장("제거 시 약간 더 좋다"로 읽히는 서술)은 표와 어긋나 보여 표 수치를 기준으로 정리했다.

## 4. 방법 핵심

- **입력/출력**: 포즈·내부 파라미터 없는 이미지 N장(학습 2–24장, 추론 최대 수백 장) → voxel 단위 3D Gaussian + 이미지별 내·외부 파라미터 + 깊이 지도. 좌표계는 첫 카메라 기준, 스케일은 임의(metric 아님).
- **백본**: VGGT와 같은 DINOv2 patchify + 24층 alternating-attention transformer(VGGT 가중치 초기화, patch embedding 동결). 총 약 886M 파라미터. Gaussian head는 무작위 초기화.
- **핵심 아이디어**:
  1. 3D foundation model(VGGT)을 feed-forward 3DGS로 확장: Gaussian head(DPT 특징 + CNN 외관 특징) 추가.
  2. 미분 가능한 voxelization: Gaussian별 신뢰도 softmax로 voxel 내 속성을 가중 평균 → Gaussian 30–70% 감소, 뷰 수 증가에도 개수 포화.
  3. 3D 라벨 없는 학습: 렌더링 손실 + 렌더 깊이-head 깊이 일관성(신뢰도 상위 30%) + VGGT pose/depth pseudo-label 증류.
- **손실 함수**: L = (MSE + 0.05 Perceptual) + 0.1 L_g + 10 L_p(Huber) + 1 L_d. 학습 초기 1K 이후 총손실 0.2 초과 step은 건너뜀.
- **학습 설정**: NVIDIA A800 16장, 약 2일, 15K iteration, AdamW(peak 2e-4, warmup 1K, cosine, VGGT 초기화 층은 0.1배 LR), FlashAttention·bf16·gradient checkpointing, GPU당 24프레임. 증강: 종횡비 0.5–1.0, 77–100% center crop(내부 파라미터 증강), 좌우 뒤집기. 서론에는 "8–16 GPU로 1일 이내"라고 적혀 있어 본문(16장, 약 2일)과 불일치.
- **추론 시간**: 재구성 0.171 s(3뷰) ~ 4.1 s(64뷰), 200뷰 33 s. 선택적 post-optimization 1,000 step 약 2분.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| **포즈·내부 파라미터 불필요**. 카메라까지 함께 출력(포즈 AUC가 VGGT보다 소폭 높음) | 출력 좌표계가 첫 카메라 기준·임의 스케일. metric이 필요하면 외부 정합 필요 |
| 2장부터 수백 장까지 한 모델. voxelization으로 dense 입력에서도 Gaussian·메모리 포화 | 886M 파라미터 대형 모델. 학습 A800 16장 × 2일 |
| 3D GT 없이 이미지만으로 학습 → 라벨 없는 대규모 데이터로 확장 가능 | VGGT 증류 의존. 선생(VGGT)이 틀리는 도메인에서는 같이 틀릴 위험 |
| feed-forward 결과가 post-optimization의 좋은 초기값(16뷰 2분 만에 25.51 dB) | 하이라이트·얇은 구조·동적 장면·조명 변화에서 아티팩트(Fig. 10) |
| 코드·가중치 공개, MIT 표기, HF 한 줄 로딩 | 최대 448 px 입력. 정량 평가가 실내 8장면 + MatrixCity로 좁고, 뷰 선택에 따라 지표가 크게 변함(Table 1 vs Table 7). 본문-표 불일치 서술이 몇 군데 있음 |

**재현성**: 코드 ☑ (MIT) · 가중치 ☑ (HF lhjiang/anysplat, 모델 카드에 MIT 표기) · 데이터 ☑ (공개 데이터셋 9종, 각 데이터셋 라이선스는 개별 확인 필요). **라이선스 주의**: 백본을 VGGT로 초기화했는데, VGGT 저장소에 따르면 원래 VGGT-1B 체크포인트는 비상업 라이선스이고 상업 사용은 별도 VGGT-1B-Commercial만 허용된다. AnySplat이 어느 VGGT 체크포인트에서 출발했는지, 그 조건이 파생 가중치에 승계되는지는 **원문 미확인** — 상용 제품에 쓰기 전 법무 확인이 필요하다.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **캘리브레이션 없는 빠른 재구성**: 구강 카메라 내부 파라미터가 불확실하거나, 로봇 포즈가 없는 과거 영상(진료 중 촬영본 등)에서도 이미지만으로 3D Gaussian과 카메라를 0.2–1 s 안에 얻을 수 있다. 데이터 수집 초기 "이 영상들로 3D가 나오기는 하나"를 빠르게 판별하는 도구로 쓸 만하다.
  - **로봇 포즈를 검증 신호로 활용**: AnySplat이 추정한 카메라 궤적을 로봇 기구학 궤적과 Sim(3) 정합(스케일 포함)하면, (a) 출력 Gaussian을 metric 로봇 좌표계로 옮길 수 있고 (b) 정합 잔차로 hand-eye calibration 이상이나 재구성 실패를 감지할 수 있다.
  - **우리 데이터로 fine-tuning이 구조적으로 쉽다**: 학습에 3D GT가 필요 없고 이미지만 쓴다. 게다가 pose 증류 손실 L_p의 pseudo-label(VGGT 포즈)을 **로봇 기구학 포즈(실제 GT)**로 바꾸면 구강 도메인에서 더 정확한 감독을 줄 수 있다 — 구체적인 개조 후보.
  - **VLA 데이터 증강**: 한 에피소드의 손목 카메라 프레임 수십 장을 넣으면 수 초 안에 에피소드 단위 장면 Gaussian이 나온다. voxelization 덕분에 프레임이 많아도 메모리가 포화된다. 여기서 시점을 흔든 관측을 렌더링해 VLA 관측 증강에 쓸 수 있다. 품질이 부족하면 post-optimization 1,000 step(약 2분)을 오프라인으로 추가한다.
- **주의할 점**:
  - **도메인 갭**: 학습 9종은 실내·물체·도시 장면이며 의료·구강 데이터가 없다. Fig. 6에 DTU·LLFF 같은 근거리 물체 예시가 있지만 정량 지표는 없다. 구강 근거리(수 cm), 좁은 시야, 반복적인 치아 형상, 무텍스처 점막에서 VGGT 선생 자체가 틀릴 가능성이 높고, 그러면 증류가 오히려 독이 된다.
  - **Fig. 10의 실패 유형이 구강 특성과 정확히 겹친다**: 정반사 하이라이트(타액·법랑질·금속), 움직임(혀·볼), 얇은 구조(기구 끝, 치간). zero-shot 품질은 기대치를 낮게 잡는다.
  - **스케일·좌표계**: 출력은 임의 스케일이다. 로봇 제어·충돌 판정에 쓰려면 반드시 로봇 포즈로 metric 정합 후 써야 한다.
  - **실시간 제약**: 886M 모델이라 로봇 탑재 엣지 GPU에서 0.17 s가 나올지는 미지수(측정 GPU **원문 미확인**). 입력 448 px 제한도 미세 구조 관찰에는 낮다.
  - **라이선스**: 코드·가중치는 MIT 표기지만 VGGT 파생 문제(위 재현성 항목)를 상용화 전에 확인한다.
- **다음 액션**:
  - [ ] 치아 모형을 로봇 카메라로 3 / 6 / 16뷰 촬영해 AnySplat zero-shot 렌더링 품질 + 추정 포즈 vs 로봇 포즈 오차(Sim(3) 정합 후) 측정 — 담당자 미정 — 기한 미정
  - [ ] 같은 데이터로 MVSplat(로봇 포즈 입력)과 비교해 "포즈를 아는 경우 pose-free 모델이 필요한가" 판단 — 담당자 미정 — 기한 미정
  - [ ] L_p를 로봇 기구학 포즈로 대체한 소규모 fine-tuning 실험 설계(필요 GPU·데이터량 추정 포함) — 담당자 미정 — 기한 미정
  - [ ] VGGT 원 체크포인트 라이선스 승계 여부 법무 확인 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [pixelSplat (Charatan et al., CVPR 2024)](../2024/2024_Charatan_pixelSplat.md) | 선행: feed-forward 3DGS의 출발점. 결론에서 "포즈 요구 제거"를 향후 과제로 제시 → AnySplat이 해결 |
| [MVSplat (Chen et al., ECCV 2024)](../2024/2024_Chen_MVSplat.md) | 대조: 포즈가 있을 때의 cost volume 기반 feed-forward 3DGS. 우리처럼 포즈를 아는 환경의 비교 기준 |
| [3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023)](../2023/2023_Kerbl_3DGS.md) | 비교 대상(dense 설정)·기반 표현. AnySplat은 10분 최적화를 수 초 feed-forward로 대체 |
| [Mip-Splatting (Yu et al., CVPR 2024)](../2024/2024_Yu_MipSplatting.md) | 비교 대상(dense 설정) |
| [LGTM (Lao et al., ICLR 2026)](../2026/2026_LGTM.md) | 후속 활용: LGTM의 multi-view 실험이 "AnySplat을 따라" VGGT 위 Gaussian head를 baseline으로 구현하고 textured Gaussian을 붙임 |
| [LVSM (Jin et al., 2025)](../2025/2025_Jin_LVSM.md) | 대조: 3D 표현 없는 대규모 transformer NVS |
| [CAT3D (Gao et al., NeurIPS 2024)](../2024/2024_Gao_CAT3D.md) | 대조: 보이지 않는 영역 생성(diffusion). AnySplat은 관측 영역 재구성만 |
| [2DGS (Huang et al., SIGGRAPH 2024)](../2024/2024_Huang_2DGS.md) | 관련: 형상 정확도 중심 primitive |
| [DentalSplat (2025)](../2025/2025_DentalSplat.md) · [DentalGS (2026)](../2026/2026_DentalGS.md) | 치과 도메인 적용 사례. 적은 시점·포즈 추정 문제를 구강에서 다룬 방식과 비교 |
| [EndoNeRF (Wang et al., MICCAI 2022)](../2022/2022_Wang_EndoNeRF.md) · [Deform3DGS (Yang et al., MICCAI 2024)](../2024/2024_Yang_Deform3DGS.md) | 의료 확장: 변형 조직. AnySplat의 동적 장면 실패(Fig. 10c)를 보완하는 계열 |
