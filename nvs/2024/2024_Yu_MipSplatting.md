# [Mip-Splatting] Mip-Splatting: Alias-free 3D Gaussian Splatting

> **한 줄 요약**: 3DGS가 학습 때와 다른 샘플링 비율(초점거리·카메라 거리 변화, 즉 줌 인·아웃)에서 erosion·dilation·aliasing 아티팩트를 내는 원인을 "3D 주파수 제약 부재 + 2D dilation 필터"로 진단하고, 학습 뷰의 최대 샘플링 주파수로 가우시안 크기를 제한하는 **3D smoothing filter**와 픽셀 box filter를 근사하는 **2D Mip filter**를 넣어, 단일 스케일 학습 → 다중 스케일 테스트에서 Mip-NeRF 360 줌 인 평균 PSNR 27.37 dB(3DGS 23.25 dB)을 달성했다(Table 3).

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Zehao Yu 외 4명 (Anpei Chen†, Binbin Huang, Torsten Sattler, Andreas Geiger; †교신저자) · University of Tübingen, Tübingen AI Center, ShanghaiTech University, Czech Technical University in Prague |
| 학회/저널 · 연도 | CVPR 2024 (pp. 19447–19456), [CVPR 2024 가상 사이트에 oral로 등재](https://cvpr.thecvf.com/virtual/2024/oral/32014). arXiv v1 2023-11-27 (버전 1개뿐) |
| 링크 | [Paper (CVF)](https://openaccess.thecvf.com/content/CVPR2024/html/Yu_Mip-Splatting_Alias-free_3D_Gaussian_Splatting_CVPR_2024_paper.html) · [PDF (CVF)](https://openaccess.thecvf.com/content/CVPR2024/papers/Yu_Mip-Splatting_Alias-free_3D_Gaussian_Splatting_CVPR_2024_paper.pdf) · [Supplementary (CVF)](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Yu_Mip-Splatting_Alias-free_3D_CVPR_2024_supplemental.pdf) · [arXiv](https://arxiv.org/abs/2311.16493) · [arXiv HTML](https://arxiv.org/html/2311.16493v1) · [Project](https://niujinshuchong.github.io/mip-splatting) · [Code](https://github.com/autonomousvision/mip-splatting) (**Gaussian-Splatting License = Inria 3DGS와 같은 비상업 연구·평가 전용**) · Data: NeRF-Synthetic(Blender) · Mip-NeRF 360 (기존 공개 데이터셋) |
| 태스크 | 정적 장면 novel view synthesis, 특히 **학습과 다른 샘플링 비율(해상도·초점거리·거리)에서의 alias-free 렌더링** |
| 대상 구조 | NeRF-Synthetic 합성 객체 8개(줌 아웃 시나리오), Mip-NeRF 360 실내·실외 unbounded 장면 9개(줌 인 시나리오). 둘 다 정적 장면 |
| 데이터 | ① Blender: 다중 스케일 학습·테스트(Full, 1/2, 1/4, 1/8), 단일 스케일(Full) 학습 → 1/2·1/4·1/8 테스트(줌 아웃) ② Mip-NeRF 360: 1/8 다운샘플로 학습 → 1×·2×·4×·8× 테스트(줌 인), 표준 설정(실내 1/2, 실외 1/4 동일 스케일), 보충자료에서 1/4 학습 → 1/4×~4× 테스트(줌 인·아웃 동시) |
| 핵심 지표 | Mip-NeRF 360 줌 인 평균 PSNR 27.37 · SSIM 0.803 · LPIPS 0.252 (Table 3). Blender 줌 아웃 평균 31.97 · 0.974 · 0.024 (Table 2). Mip-NeRF 360 동일 스케일 27.79 · 0.827 · 0.203 (Table 4, 3DGS 재학습 27.70과 동급). **학습 시간·렌더 FPS·메모리는 수치로 보고하지 않음**(렌더 오버헤드 없음, 학습은 "약간" 증가라고만 서술, Sec. 6.4) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#3DGS` `#anti-aliasing` `#mip` `#Nyquist` `#3D-smoothing-filter` `#2D-Mip-filter` `#zoom` `#out-of-distribution-camera` `#CVPR2024`

---

## 1. 3줄 요약

1. **문제** — 3DGS는 학습과 같은 해상도·거리에서는 잘 되지만, 카메라가 가까워지면(줌 인) 가우시안이 실제보다 얇게 수축해 있어 **erosion·고주파 아티팩트**가, 멀어지면(줌 아웃) 화면 공간 dilation(고정 크기 저역통과) 때문에 **밝아짐·두꺼워짐(dilation) + aliasing**이 생긴다. 원 3DGS 논문에 적혀 있지 않은 2D dilation 연산과 3D 가우시안 크기에 주파수 제약이 없는 것이 원인이다.
2. **방법** — (1) **3D smoothing filter**: 각 가우시안이 보이는 학습 카메라들 중 최대 샘플링 주파수 ν̂_k = max(f_n / d_n)를 구해(Nyquist), 그보다 높은 주파수를 못 갖도록 3D 공분산에 저역통과 가우시안을 더한다(학습 후 표현에 고정). (2) **2D Mip filter**: 화면 공간 dilation을 실제 센서 픽셀 적분(box filter)을 근사하는, 에너지가 정규화된 2D 가우시안 필터로 바꾼다.
3. **결과** — 학습 스케일에서는 3DGS와 동급(Mip-NeRF 360 1×: 29.39 vs 29.19 dB), 스케일이 달라지면 큰 차이: Mip-NeRF 360 8× 줌 인 26.22 vs 3DGS 19.59 dB(Table 3), Blender 1/8 줌 아웃 28.67 vs 17.69 dB(Table 2). 코드 변경은 3DGS 대비 몇 줄 수준.

## 2. 그림으로 보는 논문

> CVF 논문 PDF·보충자료 PDF의 페이지(`#page=N`)와 arXiv HTML figure anchor를 같이 걸었다. CVPR 본문은 arXiv v1과 표·그림·수치가 같다(문장 일부만 다름). **보충자료 번호가 다르다**: CVF 보충자료 Table 1/2/3, Fig. 1/2 = arXiv v1의 Table 5/6/7, Fig. 6/7.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 이미지 + 카메라<br/>3DGS와 동일, 30K iteration"] --> B["3D 가우시안 집합<br/>위치 p_k, 공분산 Sigma_k, alpha_k, SH"]
    B --> S["샘플링 주파수 계산, 100 iter마다<br/>nu_k = max over 보이는 카메라 n of f_n / d_n<br/>d_n = 가우시안 중심 깊이, 가림은 무시"]
    S --> F3["3D smoothing filter<br/>Sigma_k에 nu_k로 정해지는 등방 분산 추가, 분산 0.2<br/>alpha를 행렬식 비로 보정, 식 9"]
    F3 --> P["카메라 좌표 변환 + 로컬 affine 투영<br/>2D 공분산 Sigma2D_k"]
    P --> F2["2D Mip filter<br/>Sigma2D_k + sI, 분산 0.1 = 픽셀 1개<br/>행렬식 비로 정규화, 식 10"]
    F2 --> R["깊이순 alpha-blending<br/>3DGS 타일 래스터라이저"]
    R --> O["렌더 이미지<br/>임의 해상도·초점거리·거리"]
    O --> L["3DGS와 같은 loss·밀도 제어·스케줄"]
    L -->|backprop| B
```

3D 필터 분산 0.2 + 2D 필터 분산 0.1 = 0.3으로, 3DGS의 dilation(0.3)과 총량을 맞춰 공정하게 비교했다(Sec. 6.1). 학습 후 3D 필터는 가우시안 파라미터에 합쳐(식 9) 렌더 오버헤드가 없다(Sec. 6.4).

### 2.2 핵심 Figure 해설

#### Fig. 1 — 왜 3DGS가 줌에 약한가 ([HTML](https://arxiv.org/html/2311.16493v1#S0.F1) · [CVF PDF p.1](https://openaccess.thecvf.com/content/CVPR2024/papers/Yu_Mip-Splatting_Alias-free_3D_Gaussian_Splatting_CVPR_2024_paper.pdf#page=1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 픽셀 5개짜리 센서 예시: (a) 충실한 표현, (b) 퇴화된(δ 함수처럼 얇은) 표현. 둘 다 dilation 덕에 학습 해상도에서는 같은 이미지. (c) 줌 아웃 시 dilation으로 자전거 바퀴살이 두꺼워짐·밝아짐, (d) 줌 인 시 얇은 가우시안이 erosion·고주파 아티팩트(브레이크 케이블이 너무 가늘어짐) | 위는 3D 개념도, 아래는 실제 렌더 크롭 | 3DGS 최적화는 스케일이 제대로 제약되지 않아 가우시안을 체계적으로 작게 추정한다(shrinkage bias). 학습 해상도에서는 안 보이고 **샘플링 비율이 바뀌어야 드러나는** 문제 |

#### Fig. 2 — 단일 스케일 학습, 다른 해상도 렌더 ([HTML](https://arxiv.org/html/2311.16493v1#S1.F2) · [CVF PDF p.2](https://openaccess.thecvf.com/content/CVPR2024/papers/Yu_Mip-Splatting_Alias-free_3D_Gaussian_Splatting_CVPR_2024_paper.pdf#page=2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Full 해상도로 학습한 3DGS / 3DGS + EWA / Mip-Splatting을 8× 해상도, Full, 1/4 해상도로 렌더 | 열 = 해상도, 행 = 방법, 마지막이 Reference | 학습 해상도에서는 셋 다 비슷. 8×에서 3DGS·EWA는 고주파 아티팩트, 1/4에서 3DGS는 dilation, EWA는 과도한 blur. Mip-Splatting만 모든 스케일에서 충실 |

#### Fig. 3 — 샘플링 한계 ([HTML](https://arxiv.org/html/2311.16493v1#S5.F3) · [CVF PDF p.5](https://openaccess.thecvf.com/content/CVPR2024/papers/Yu_Mip-Splatting_Alias-free_3D_Gaussian_Splatting_CVPR_2024_paper.pdf#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 초점거리 f와 거리 d가 다른 카메라 5대가 한 물체를 볼 때 world-space 샘플링 간격 T̂ = d / f | 카메라 3(초점거리가 큰 것)이 가장 작은 T̂, 즉 최대 샘플링 비율을 결정 | 가우시안마다 "가장 자세히 본 카메라" 기준으로 주파수 상한을 정한다. **학습 데이터가 본 것보다 더 세밀한 디테일은 만들지 않는다**는 원칙 |

#### Fig. 4 — Blender 줌 아웃 정성 비교 ([HTML](https://arxiv.org/html/2311.16493v1#S6.F4) · [CVF PDF p.7](https://openaccess.thecvf.com/content/CVPR2024/papers/Yu_Mip-Splatting_Alias-free_3D_Gaussian_Splatting_CVPR_2024_paper.pdf#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Full 학습 후 Full, 1/2, 1/4, 1/8 렌더: Mip-NeRF, Tri-MipRF, 3DGS, 3DGS + EWA, Mip-Splatting, GT | 해상도가 작아질수록(오른쪽) 아티팩트 비교 | 3DGS 계열은 학습 해상도에서 NeRF 계열보다 디테일이 좋지만, 3DGS는 저해상도에서 dilation, EWA는 oversmoothing. Mip-Splatting이 저해상도에서도 GT에 가장 가깝다 |

#### Fig. 5 — Mip-NeRF 360 줌 인 정성 비교 ([HTML](https://arxiv.org/html/2311.16493v1#S6.F5) · [CVF PDF p.8](https://openaccess.thecvf.com/content/CVPR2024/papers/Yu_Mip-Splatting_Alias-free_3D_Gaussian_Splatting_CVPR_2024_paper.pdf#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 1/8 다운샘플로 학습 후 Full 해상도 렌더: Mip-NeRF 360, Zip-NeRF, 3DGS, 3DGS + EWA, Mip-Splatting, GT | 확대 크롭에서 고주파 노이즈·erosion 비교 | Mip-NeRF 360·Zip-NeRF는 MLP가 분포 밖 주파수로 외삽하지 못해 성능 저하, 3DGS는 erosion, EWA도 고주파 아티팩트가 뚜렷. 저자는 줌 인 렌더가 사실상 초해상도 문제이며 **없는 디테일을 환각하면 안 된다**고 강조 |

#### 보충 Fig. 1 / Fig. 2 — 필터별 ablation 시각화 ([Supp PDF p.2](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Yu_Mip-Splatting_Alias-free_3D_CVPR_2024_supplemental.pdf#page=2) · [Supp PDF p.3](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Yu_Mip-Splatting_Alias-free_3D_CVPR_2024_supplemental.pdf#page=3) · arXiv [Fig. 6](https://arxiv.org/html/2311.16493v1#S8.F6), [Fig. 7](https://arxiv.org/html/2311.16493v1#S8.F7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 3D smoothing 제거 / 2D Mip 제거 / 전체를 줌 인(Fig. 1), 그리고 1/4×~4× 줌 인·아웃 동시(Fig. 2) | 열 = 스케일, 행 = 변형 | **3D 필터는 줌 인 담당**(빼면 고주파 아티팩트), **2D 필터는 줌 아웃 담당**(빼면 aliasing). 역할이 깔끔하게 나뉜다 |

**실패 사례·한계**: (1) box filter를 가우시안으로 근사해서, 화면에서 가우시안이 아주 작아지는(강한 줌 아웃) 경우 오차가 커진다. Table 2에서 Mip-Splatting도 1/8 해상도는 28.67 dB로 MipNeRF(27.97 dB)보다는 높지만 자기 Full 해상도(33.36 dB)보다 4.7 dB 낮다(Sec. 6.4는 줌 아웃이 커질수록 오차가 커진다고 서술). (2) 100 iteration마다 샘플링 비율을 PyTorch로 재계산해 학습 오버헤드가 약간 늘어난다(수치 미보고). (3) 두 필터를 모두 빼면 밀도 제어가 작은 가우시안을 과도하게 만들어 **A100 40 GB에서도 OOM**(보충 Sec. 1.1). (4) 깊이를 가우시안 중심으로 근사하고 가림(occlusion)을 무시하므로, 가려진 카메라가 ν̂_k를 결정할 수 있다(방법상 가정, 실패 사례로 제시되지는 않음).

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Mip-NeRF 360, 1/8 학습 → 1×·2×·4×·8× 테스트(줌 인) 평균 PSNR (Table 3):

```mermaid
xychart-beta
    title "Table 3 Mip-NeRF 360 줌 인 평균 PSNR (dB)"
    x-axis ["Instant-NGP", "mip-NeRF 360", "zip-NeRF", "3DGS", "3DGS+EWA", "Mip-Splatting"]
    y-axis "PSNR (dB)" 20 --> 28
    bar [25.02, 25.67, 23.52, 23.25, 25.43, 27.37]
```

같은 설정에서 8× 해상도(가장 강한 줌 인)만 본 PSNR (Table 3):

```mermaid
xychart-beta
    title "Table 3 Mip-NeRF 360 8x 해상도 PSNR (dB)"
    x-axis ["Instant-NGP", "mip-NeRF 360", "zip-NeRF", "3DGS", "3DGS+EWA", "Mip-Splatting"]
    y-axis "PSNR (dB)" 18 --> 28
    bar [24.27, 24.10, 20.27, 19.59, 22.81, 26.22]
```

Blender, Full 학습 → Full·1/2·1/4·1/8 테스트(줌 아웃) 평균 PSNR (Table 2):

```mermaid
xychart-beta
    title "Table 2 Blender 줌 아웃 평균 PSNR (dB)"
    x-axis ["NeRF", "MipNeRF", "TensoRF", "Instant-NGP", "Tri-MipRF", "3DGS", "3DGS+EWA", "Mip-Splatting"]
    y-axis "PSNR (dB)" 22 --> 33
    bar [30.23, 31.31, 30.48, 30.57, 29.47, 24.84, 29.40, 31.97]
```

스케일별 열화 곡선: 3DGS (Table 3, 1× → 8×):

```mermaid
xychart-beta
    title "Table 3 3DGS 스케일별 PSNR (dB)"
    x-axis ["1x", "2x", "4x", "8x"]
    y-axis "PSNR (dB)" 18 --> 30
    line [29.19, 23.50, 20.71, 19.59]
```

같은 축의 Mip-Splatting (Table 3):

```mermaid
xychart-beta
    title "Table 3 Mip-Splatting 스케일별 PSNR (dB)"
    x-axis ["1x", "2x", "4x", "8x"]
    y-axis "PSNR (dB)" 18 --> 30
    line [29.39, 27.39, 26.47, 26.22]
```

**속도–품질 trade-off 차트는 그릴 수 없다**: 이 논문은 학습 시간·렌더 FPS·메모리를 수치로 보고하지 않는다(원문 미확인). 구조상 렌더 비용은 3DGS와 같고(3D 필터는 학습 후 파라미터에 합쳐짐), 학습은 샘플링 비율 재계산만큼 약간 늘어난다는 서술만 있다(Sec. 6.4).

### 3.2 핵심 수치 표

Table 3 — Mip-NeRF 360, 단일 스케일(1/8) 학습 → 다중 스케일 테스트(줌 인). 모든 기준선을 저자가 직접 학습(Zip-NeRF는 커뮤니티 재구현):

| 방법 | PSNR 1× | 2× | 4× | 8× | **평균 ↑** | SSIM 평균 ↑ | LPIPS 평균 ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Instant-NGP | 26.79 | 24.76 | 24.27 | 24.27 | 25.02 | 0.677 | 0.382 |
| mip-NeRF 360 | 29.26 | 25.18 | 24.16 | 24.10 | 25.67 | 0.741 | 0.295 |
| zip-NeRF | **29.66** | 23.27 | 20.87 | 20.27 | 23.52 | 0.674 | 0.318 |
| 3DGS | 29.19 | 23.50 | 20.71 | 19.59 | 23.25 | 0.715 | 0.305 |
| 3DGS + EWA | 29.30 | 25.90 | 23.70 | 22.81 | 25.43 | 0.741 | 0.292 |
| **Mip-Splatting** | 29.39 | **27.39** | **26.47** | **26.22** | **27.37** | **0.803** | **0.252** |

Table 2 — Blender, 단일 스케일(Full) 학습 → 다중 스케일 테스트(줌 아웃). NeRF·Instant-NGP·TensoRF는 NeRFAcc 구현, 나머지는 공식 구현:

| 방법 | PSNR Full | 1/2 | 1/4 | 1/8 | **평균 ↑** | SSIM 평균 ↑ | LPIPS 평균 ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NeRF | 31.48 | 32.43 | 30.29 | 26.70 | 30.23 | 0.956 | 0.053 |
| MipNeRF | 33.08 | 33.31 | 30.91 | 27.97 | 31.31 | 0.965 | 0.041 |
| TensoRF | 32.53 | 32.91 | 30.01 | 26.45 | 30.48 | 0.961 | 0.048 |
| Instant-NGP | 33.09 | 33.00 | 29.84 | 26.33 | 30.57 | 0.961 | 0.049 |
| Tri-MipRF | 32.89 | 32.84 | 28.29 | 23.87 | 29.47 | 0.947 | 0.050 |
| 3DGS | 33.33 | 26.95 | 21.38 | 17.69 | 24.84 | 0.890 | 0.063 |
| 3DGS + EWA | **33.51** | 31.66 | 27.82 | 24.63 | 29.40 | 0.960 | 0.034 |
| **Mip-Splatting** | 33.36 | **34.00** | **31.85** | **28.67** | **31.97** | **0.974** | **0.024** |

Table 1 — Blender, 다중 스케일 학습 → 다중 스케일 테스트(기존 Mip-NeRF 설정, 평균): Mip-Splatting PSNR 34.56 · SSIM 0.979 · LPIPS 0.019. MipNeRF 34.51 · 0.973 · 0.026, Tri-MipRF(재학습) 34.36 · 0.974 · 0.026, 3DGS 29.77 · 0.960 · 0.040, 3DGS + EWA 33.01 · 0.974 · 0.027, Instant-NGP 31.20 · 0.959 · 0.047.

Table 4 — Mip-NeRF 360 표준 설정(동일 스케일, 실내 1/2·실외 1/4):

| 방법 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | --- | --- | --- |
| NeRF | 23.85 | 0.605 | 0.451 |
| mip-NeRF | 24.04 | 0.616 | 0.441 |
| NeRF++ | 25.11 | 0.676 | 0.375 |
| Plenoxels | 23.08 | 0.626 | 0.463 |
| Instant NGP | 25.68 | 0.705 | 0.302 |
| mip-NeRF 360 | 27.57 | 0.793 | 0.234 |
| Zip-NeRF | **28.54** | **0.828** | **0.189** |
| 3DGS (원 논문) | 27.21 | 0.815 | 0.214 |
| 3DGS (재학습) | 27.70 | 0.826 | 0.202 |
| 3DGS + EWA | 27.77 | 0.826 | 0.206 |
| **Mip-Splatting** | 27.79 | 0.827 | 0.203 |

분포 내(in-distribution) 평가에서는 3DGS와 동급이고 Zip-NeRF보다 0.75 dB 낮다. **이 논문의 가치는 분포 밖 카메라에서 나온다.**

### 3.3 Ablation — 무엇이 효과가 있었나

CVF 보충자료 Table 1–3 (= arXiv v1 Table 5–7):

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| 3D smoothing filter 제거 (Mip-NeRF 360 줌 인, Supp Table 1) | 평균 PSNR 27.37 → 26.93, 8×: 26.22 → 25.38 | 줌 인 고주파 아티팩트 담당 |
| 2D Mip filter 제거 (Mip-NeRF 360 줌 인, Supp Table 1) | 27.37 → 27.23 (소폭) | 줌 인에서는 역할이 작다 |
| 두 필터 모두 제거 | A100 40 GB에서 OOM, 결과 미보고 | 작은 가우시안이 폭증. dilation이 사실상 이 폭증을 막고 있었음 |
| 2D Mip filter 제거 (Blender 줌 아웃, Supp Table 2) | 평균 31.97 → 30.76, 1/8: 28.67 → 26.28 | 줌 아웃 anti-aliasing 담당 |
| 3D smoothing filter 제거 (Blender 줌 아웃, Supp Table 2) | 31.97 → 31.90 (거의 같음) | 줌 아웃에는 영향 작음 |
| 3DGS에서 dilation만 제거 (Blender 줌 아웃, Supp Table 2) | 3DGS 24.84 → 30.58 | dilation 아티팩트는 사라지지만 anti-aliasing이 없어 aliasing |
| 줌 인·아웃 동시 (Mip-NeRF 360, 1/4 학습, Supp Table 3) | 평균: Mip-Splatting 28.06, 3D 제거 27.87, 2D 제거 27.29, 3DGS 24.39, EWA 27.12. 1/4×에서 2D 제거 시 28.98 → 26.09 | 두 필터가 서로 보완 |

## 4. 방법 핵심

- **입력/출력**: 3DGS와 같음(이미지 + 카메라 → 장면별 3D 가우시안). 출력은 학습과 다른 해상도·초점거리·거리에서도 alias-free 렌더.
- **백본**: 공식 3DGS 코드베이스 위에 구현. 같은 loss, 밀도 제어, 스케줄, 하이퍼파라미터, 30K iteration.
- **핵심 아이디어**:
  1. **다중 시점 주파수 상한**: 가우시안 k의 최대 샘플링 비율 ν̂_k = max_n (1_n(p_k) · f_n / d_n). 시야(frustum) 안에 있는 카메라 중 최대값(식 7). 100 iteration마다 재계산.
  2. **3D smoothing filter**: 3D 가우시안에 ν̂_k로 크기가 정해지는 등방 저역통과 가우시안을 합성곱(가우시안끼리 합성곱 = 공분산 합) → 학습 후에도 표현의 일부로 남아 시점과 무관하게 고정(식 8–9).
  3. **2D Mip filter**: 화면 공간에서 픽셀 1개 크기의 가우시안(분산 0.1)으로 box filter를 근사하고 행렬식 비로 에너지를 정규화(식 10). EWA 필터(경험적 크기, 약 3×3 픽셀)와 달리 "한 픽셀의 물리적 적분"을 목표로 한다.
- **손실 함수**: 3DGS와 동일(L1 + D-SSIM).
- **학습 설정**: 30K iteration, m = 100, 2D 필터 분산 0.1 + 3D 필터 분산 0.2. Blender 다중 스케일 학습 시 Full 해상도 이미지 40%, 나머지 해상도 각 20% 샘플링. GPU 종류·학습 시간·FPS는 **원문 미확인**(OOM 언급에서 A100 40 GB만 등장).

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 원인 진단이 명확(Nyquist + dilation)하고, 해결이 닫힌 형태의 두 필터로 단순 | 학습 시간·FPS·메모리 수치 미보고 → 실시간성은 3DGS와 같다는 구조적 추론만 가능 |
| 단일 스케일 학습만으로 다른 스케일 일반화(다중 스케일 학습 데이터 불필요) | 가우시안으로 box filter 근사 → 강한 줌 아웃에서 오차 증가 |
| 동일 스케일 성능 손해 없음(Table 4) | 분포 내 품질은 Zip-NeRF보다 낮음(27.79 vs 28.54) |
| 렌더 시 추가 비용 없음(3D 필터가 파라미터에 합쳐짐) | 3DGS의 다른 한계(SfM 의존, 희소 시점, 정적 장면, 반사, 형상 부정확)는 그대로 |
| 3DGS 코드에 몇 줄 수정이라 다른 3DGS 변형에 이식 쉬움. gsplat에 `rasterize_mode="antialiased"`로 2D Mip filter 계열 보정이 들어가 있음 | 공식 코드가 Inria 라이선스를 물려받아 상업 사용 불가 |

**재현성**: 코드 ☑ ([autonomousvision/mip-splatting](https://github.com/autonomousvision/mip-splatting), LICENSE.md = "Gaussian-Splatting License": 비상업 연구·평가 전용, 상업적 사용·배포는 Inria·MPII 사전 동의 필요) · 가중치: 장면별 최적화라 해당 없음 · 데이터 ☑ (Blender, Mip-NeRF 360 공개). Apache-2.0인 [gsplat](https://docs.gsplat.studio/main/apis/rasterization.html)의 `rasterize_mode="antialiased"`는 문서상 Mip-Splatting에서 제안된 view-dependent opacity 보정을 적용한다(= 2D Mip filter 쪽). **3D smoothing filter가 gsplat에 있는지는 이 리뷰에서 확인하지 못함**.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **로봇 접근에 따른 거리 변화 대응**: 구강 내 로봇은 치아에 다가가고 물러나는 동작이 기본이라, 학습 영상과 렌더 시점의 카메라–치아 거리가 크게 달라진다. 이건 이 논문의 "샘플링 비율 변화" 문제 그대로다. 3DGS로 만든 디지털 트윈을 근접 시점에서 보면 erosion·고주파 노이즈가 생길 가능성이 높으므로, 재구성 파이프라인 기본값을 Mip-Splatting식 필터로 두는 것이 안전하다.
  - **다른 카메라로 렌더하는 시뮬레이터·VLA 데이터 증강**: 예를 들어 구강 내 카메라 영상으로 재구성하고, 해상도·화각이 다른 로봇 손목 카메라나 VLA 입력 해상도(보통 저해상도)로 렌더할 때, 2D Mip filter가 저해상도 aliasing을 막아 준다(Blender 1/8: 28.67 vs 3DGS 17.69 dB). 학습 데이터 해상도를 낮춰 렌더할 일이 많은 VLA 용도에 직접 관련된다.
  - **"없는 디테일은 만들지 않는다"는 성질**: 3D 필터는 학습 카메라가 실제로 분해한 수준까지만 디테일을 허용한다. 임상 시각화에서 환각 디테일보다 정직한 blur가 낫다는 점에서 바람직한 기본값이다. 대신 근접 디테일이 필요하면 **근접 촬영을 데이터에 포함**해야 한다(설계 원칙으로 가져갈 것).
  - **구현 비용이 작음**: 3DGS 계열 파이프라인에 몇 줄로 넣을 수 있고, gsplat(Apache-2.0)은 antialiased 모드가 있다.
- **주의할 점**:
  - **라이선스**: 공식 저장소는 Inria 3DGS와 같은 비상업 라이선스. 제품에는 gsplat 같은 독립 구현 + 논문 수식(식 7–10)을 직접 구현하는 경로가 현실적이며, 법무 검토가 필요하다.
  - **치과 특유 문제는 해결하지 않음**: 젖은 표면 specular, 희소·좁은 시점, 침·혀 움직임(비정적), 형상 정확도는 3DGS 한계 그대로다. 근접 시점의 반사 하이라이트는 샘플링 문제가 아니라 view-dependent 외형 문제라서 이 방법으로 좋아지지 않는다.
  - **ν̂_k 계산이 가림을 무시**: 구강 내는 치아·뺨·혀에 의한 가림이 많아, 실제로는 가려진 근접 카메라가 ν̂_k를 크게 만들어 필터를 너무 작게 잡을 수 있다(우리 데이터에서 확인 필요한 가설).
  - **수치 근거의 한계**: 실험은 Blender·Mip-NeRF 360뿐이고 FPS·학습 시간이 없다. 우리 장비에서 속도·메모리를 직접 측정해야 한다. 두 필터를 다 빼면 OOM이 난 것처럼 필터 설정이 가우시안 개수(메모리)에 영향을 준다.
- **다음 액션**:
  - [ ] 구강 모형을 원거리로 촬영해 학습하고 근접 시점(2×, 4× 상당)으로 렌더해 3DGS vs Mip-Splatting(또는 gsplat antialiased) 비교 — 담당자 미정 — 기한 미정
  - [ ] VLA 입력 해상도로 다운샘플 렌더 시 aliasing 정량 비교(PSNR/SSIM/LPIPS, 우리 데이터) — 담당자 미정 — 기한 미정
  - [ ] gsplat에 3D smoothing filter(식 7–9)를 직접 구현할지 범위 결정 및 라이선스 검토 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [3D Gaussian Splatting (Kerbl et al., 2023)](../2023/2023_Kerbl_3DGS.md) | 선행 연구·베이스 코드: 이 논문이 고친 대상. 원 논문에 없는 2D dilation이 문제의 한 원인 |
| [Mip-NeRF (Barron et al., 2021)](../2021/2021_Barron_MipNeRF.md) | 선행 연구: NeRF의 cone tracing + integrated positional encoding anti-aliasing. 다중 스케일 학습 데이터가 필요하다는 점이 대비 |
| [Zip-NeRF (Barron et al., 2023)](../2023/2023_Barron_ZipNeRF.md) | 비교 대상: grid 기반 anti-aliased NeRF. 분포 내 품질 최고(Table 4)지만 줌 인에서 크게 떨어짐(Table 3) |
| [Instant-NGP (Müller et al., 2022)](../2022/2022_Muller_InstantNGP.md) | 비교 대상: Table 1–4 모두 포함 |
| [NeRF (Mildenhall et al., 2020)](../2020/2020_Mildenhall_NeRF.md) | 비교 대상: Blender 데이터셋 원 논문 |
| [2DGS (Huang et al., 2024)](../2024/2024_Huang_2DGS.md) | 관련 연구: 같은 시기 가우시안 표현 개선(형상 정확도) 쪽 |
| [pixelSplat (Charatan et al., 2024)](../2024/2024_Charatan_pixelSplat.md) · [MVSplat (Chen et al., 2024)](../2024/2024_Chen_MVSplat.md) · [AnySplat (2025)](../2025/2025_AnySplat.md) | 대조: 희소 시점 feed-forward 가우시안. 샘플링 비율 문제는 이쪽에도 동일하게 적용될 수 있음 |
| [Deform3DGS (Yang et al., 2024)](../2024/2024_Yang_Deform3DGS.md) · [EndoNeRF (Wang et al., 2022)](../2022/2022_Wang_EndoNeRF.md) | 응용: 내시경 변형 장면. 내시경도 근접·원거리 변화가 큼 |
| [DentalSplat (2025)](../2025/2025_DentalSplat.md) · [DentalGS (2026)](../2026/2026_DentalGS.md) | 응용: 치과 도메인 가우시안. 이 리뷰에서 내용은 확인하지 않았으므로 해당 리뷰 참고 |
