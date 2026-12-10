# [Zip-NeRF] Zip-NeRF: Anti-Aliased Grid-Based Neural Radiance Fields

> **한 줄 요약**: 빠르지만 aliasing이 있는 Instant-NGP의 hash grid를 Mip-NeRF 360의 anti-aliasing 틀에 넣기 위해, 원뿔 구간을 6개 점(hexagonal multisample)으로 근사하고 grid 해상도별로 feature를 줄이는 downweighting과 ray 방향 z-aliasing을 막는 anti-aliased interlevel loss를 만들었다. 그 결과 Mip-NeRF 360 데이터셋에서 PSNR 28.54(Mip-NeRF 360 27.57)를 학습 0.89 h로(24배 빠름) 달성했고, multiscale 벤치마크에서는 오차를 최대 77% 줄였다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan, Peter Hedman · Google Research |
| 학회/저널 · 연도 | ICCV 2023, pp. 19697–19705 (CVF Open Access 기준). arXiv v1 2023-04-13, v3 2023-10-26 |
| 링크 | [Paper (CVF)](https://openaccess.thecvf.com/content/ICCV2023/html/Barron_Zip-NeRF_Anti-Aliased_Grid-Based_Neural_Radiance_Fields_ICCV_2023_paper.html) · [CVF PDF](https://openaccess.thecvf.com/content/ICCV2023/papers/Barron_Zip-NeRF_Anti-Aliased_Grid-Based_Neural_Radiance_Fields_ICCV_2023_paper.pdf) · [Supp](https://openaccess.thecvf.com/content/ICCV2023/supplemental/Barron_Zip-NeRF_Anti-Aliased_Grid-Based_ICCV_2023_supplemental.pdf) · [arXiv](https://arxiv.org/abs/2304.06706) · [arXiv HTML](https://arxiv.org/html/2304.06706v3) · [Project](https://jonbarron.info/zipnerf/) · [Code (JAX, Apache-2.0, CamP와 공동 저장소)](https://github.com/jonbarron/camp_zipnerf) · [Data: Mip-NeRF 360](https://jonbarron.info/mipnerf360/) |
| 태스크 | Novel View Synthesis: unbounded 실제 장면의 고품질·anti-aliased 렌더링을 grid 기반으로 빠르게 학습 |
| 대상 장면 | 360° unbounded 실제 장면(물체를 중심으로 둘러 찍은 실외 5개·실내 4개). 부록에서 Blender 합성 물체 |
| 데이터 | ① **Mip-NeRF 360 데이터셋**: bicycle, flowers, garden, stump, treehill(실외), room, counter, kitchen, bonsai(실내) 9장면. 장면당 이미지 수·해상도는 이 논문에 없음(**원문 미확인**, Mip-NeRF 360 논문 참조) ② **Multiscale 360(이 논문이 제안)**: 각 이미지를 1·2·4·8배 bicubic downsample, 학습 시 데이터 항에 스케일 배수를 곱함 ③ Blender(부록 Table 5) |
| 핵심 지표 | 360 (Table 2) PSNR / SSIM / LPIPS = 28.54 / 0.828 / 0.189, 학습 0.89 h(8× V100) · Multiscale 360 (Table 1) PSNR 1×/2×/4×/8× = 28.25 / 30.00 / 31.57 / 32.52 · 렌더링 0.9 s(Mip-NeRF 360 7.4 s, 단위는 "render time"으로만 표기, 프레임당으로 추정) · FPS 표 없음 |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#Zip-NeRF` `#anti-aliasing` `#Instant-NGP` `#hash-grid` `#Mip-NeRF-360` `#multisampling` `#z-aliasing` `#proposal-network` `#unbounded-scenes`

---

## 1. 3줄 요약

1. **문제** — Mip-NeRF 360은 품질 최고지만 학습이 약 22시간이고, Instant-NGP(iNGP)는 수 분이지만 grid를 점 하나에서 trilinear 보간하므로 스케일 개념이 없어 aliasing(jaggies, 장면 일부 사라짐)이 생긴다. Mip-NeRF의 IPE는 positional encoding 전용이라 grid에 그대로 쓸 수 없다. 둘을 단순히 합치면 iNGP의 빠른 학습 때문에 proposal network의 **z-aliasing**(카메라가 앞뒤로 움직일 때 물체가 깜빡이며 사라짐)이 두드러진다.
2. **방법** — (a) 공간 aliasing: 원뿔 구간을 평균·분산이 같은 6개 점(hexagonal 패턴)으로 multisample하고, 각 점을 등방 가우시안으로 보고 grid 칸보다 큰 경우 해당 해상도 feature를 erf로 줄인 뒤 평균한다. (b) z-aliasing: NeRF 히스토그램을 사각 펄스로 blur하고 proposal 구간에 재표본화해서 거리 방향으로 매끄러운 interlevel loss를 만든다. (c) 정규화된 weight decay, 거리 정규화용 power transformation 등 보조 장치.
3. **결과** — 360 데이터셋 PSNR 28.54(Mip-NeRF 360 27.57, iNGP 25.68). RMSE·DSSIM·LPIPS를 Mip-NeRF 360 대비 11·17·19% 줄이고 학습은 24배 빠름. Multiscale 360에서 "Mip-NeRF 360 + iNGP" 대비 가장 거친 스케일 DSSIM·LPIPS 77% 감소.

## 2. 그림으로 보는 논문

> 그림 링크는 arXiv HTML(v3)의 figure anchor다. 읽는 순서: Fig. 1(결과 한눈에) → Fig. 2(1D grid prefiltering 직관) → Fig. 3(hexagonal multisample) → Fig. 4(z-aliasing 문제) → Fig. 5·6(anti-aliased interlevel loss) → Fig. 7(거리 정규화) → Fig. 8(multiscale 정성) → Fig. 9(샘플 수 vs 품질).

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 포즈가 있는 이미지<br/>(unbounded 360 장면)"] --> B["픽셀마다 원뿔<br/>반경 r·t"]
    B --> P1["Proposal 1라운드 64구간<br/>proposal iNGP(최대 512) + MLP<br/>밀도만"]
    P1 --> P2["Proposal 2라운드 64구간<br/>proposal iNGP(최대 2048) + MLP"]
    P2 --> N["NeRF 라운드 32구간"]
    N --> M["구간마다 hexagonal 6점 multisample<br/>학습: 무작위 회전·뒤집기<br/>렌더링: 결정적 패턴"]
    M --> C["Mip-NeRF 360 contraction<br/>(unbounded → 유한 영역)"]
    C --> G["iNGP grid 10단계 16 → 8192<br/>trilinear 보간 x downweight<br/>w = erf(1/sqrt(8 sigma^2 n^2))"]
    G --> F["6점 평균 feature + 스케일 w 특징<br/>→ NeRF MLP + 큰 view-dependent MLP"]
    F --> R["Volume rendering → 픽셀 색"]
    R --> L1["재구성 손실"]
    P1 -.-> L2["anti-aliased interlevel loss<br/>NeRF 히스토그램 blur 후 재표본화<br/>r = 0.03 / 0.003, x0.01"]
    P2 -.-> L2
    G -.-> L3["정규화 weight decay<br/>sum mean(V^2), x0.1"]
    R -.-> L4["distortion loss<br/>power transform 거리 기준, x0.005"]
```

Proposal 구조(2라운드 + 최종 NeRF 라운드)와 distortion loss는 Mip-NeRF 360에서 물려받았고, 이 논문의 새 요소는 multisample + downweighting, anti-aliased interlevel loss, 정규화 weight decay, power transformation이다.

### 2.2 핵심 Figure 해설

#### Fig. 1 — 360 데이터셋 정성 비교 ([원문 보기](https://arxiv.org/html/2304.06706v3#S0.F1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 테스트 뷰 patch에서 (a) GT, (b) Zip-NeRF, (c) Mip-NeRF 360, (d) iNGP, (e) Mip-NeRF 360 + iNGP | patch마다 PSNR inset | Zip-NeRF만 얇은 구조와 잎을 정확히 복원. Mip-NeRF 360은 과평활, iNGP 계열은 jaggies·누락 |

#### Fig. 2 — 1D iNGP로 본 prefiltering 전략 ([원문 보기](https://arxiv.org/html/2304.06706v3#S0.F2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 가우시안 하나를 x축으로 움직이며 iNGP feature를 조회하는 5가지 방법: (a) 평균점 조회 14.6 dB, (b) 정답(가우시안 convolution), (c) downweighting만 24.3 dB, (d) multisampling만 25.2 dB, (e) 둘 다 26.5 dB | 색 = grid 스케일, 선 = 각 스케일 feature. 배경 색 띠 = downweight 정도 | downweighting만 쓰면 거친 스케일에 불연속, multisampling만 쓰면 미세 스케일이 불안정. **둘을 합쳐야** 정답에 가장 가깝다. 방법 설계의 근거 그림 |

#### Fig. 3 — hexagonal multisample 패턴 ([원문 보기](https://arxiv.org/html/2304.06706v3#S2.F3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 픽셀 폭을 과장한 광선을 4개 frustum(색)으로 나누고 각각 6점 hexagonal 패턴으로 샘플링. (a) 학습, (b) 테스트 | (a)는 패턴을 무작위 회전·뒤집기, (b)는 하나 걸러 30° 회전하는 결정적 패턴 | 6점의 평균·분산이 원뿔 구간과 정확히 일치하도록 설계(식 2, 3). 학습 시 무작위성으로 편향을 줄임 |

#### Fig. 4 — z-aliasing 문제 ([원문 보기](https://arxiv.org/html/2304.06706v3#S2.F4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 회색 벽 앞의 좁은 빨간 의자를 두 학습 카메라가 보는 장면. 두 카메라 사이로 테스트 카메라를 옮기며 렌더링 | 위 = 기준선(Mip-NeRF 360 loss), 아래 = Zip-NeRF. 오른쪽은 proposal 분포 | 기준선은 거리에 따라 의자를 "맞혔다 놓쳤다" 하며 찢어짐. proposal 분포가 매끄럽지 않기 때문. 단일 이미지 지표로는 잘 안 잡히는 **비디오 artifact** |

#### Fig. 5·6 — anti-aliased interlevel loss 계산과 비교 ([Fig. 5](https://arxiv.org/html/2304.06706v3#S3.F5) · [Fig. 6](https://arxiv.org/html/2304.06706v3#S3.F6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 5: NeRF 히스토그램 → PDF → 사각 펄스 convolution(구간 선형) → 적분해 CDF → proposal 경계에서 보간 → 재표본화 가중치. Fig. 6: 좁은 NeRF 히스토그램(파랑)이 coarse proposal(주황)에 대해 이동할 때의 loss | Fig. 6 (a) Mip-NeRF 360 loss는 계단형, (b) Zip-NeRF loss는 매끄러움(초록 = blur된 spline) | 기존 loss는 구간이 "완전히 안 겹칠 때만" 벌을 줘서 불연속. blur로 거리 방향 연속 loss가 되어 proposal이 anti-aliased 분포를 학습 |

#### Fig. 7 — 거리 정규화 power transformation ([원문 보기](https://arxiv.org/html/2304.06706v3#S3.F7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| P(x, λ)가 λ에 따라 선형·로그·역수 곡선 사이를 보간. 실제 사용 곡선 g(x) = P(2x, −1.5) | 왼쪽: λ별 곡선, 오른쪽: 원점 근처 선형 → 먼 곳 역수~역제곱 | 원점 기울기 1이라 **카메라 바로 앞 내용도 지원**하고 near plane 튜닝이 필요 없다. 새 loss는 거리 정규화에 민감해서 Mip-NeRF 360의 g를 쓰면 "catastrophic failure" |

#### Fig. 8 — Multiscale 360 정성 비교 ([원문 보기](https://arxiv.org/html/2304.06706v3#S4.F8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 한 테스트 뷰를 4개 스케일로, (a) GT, (b) Mip-NeRF 360, (c) Zip-NeRF, (d) Mip-NeRF 360 + iNGP | PSNR inset | grid 기반 단순 결합(d)은 거친 스케일에서 극심한 aliasing. Zip-NeRF는 얇은 구조에서 Mip-NeRF 360보다도 좋다 |

#### Fig. 9 — 샘플 수 감소에 따른 PSNR ([원문 보기](https://arxiv.org/html/2304.06706v3#S4.F9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| NeRF 샘플 수를 32 → 2로 2배씩 줄일 때 multiscale 테스트 PSNR(평균 + IQR). 빨강 = Zip-NeRF loss, 파랑 = Mip-NeRF 360 loss | x = 샘플 수(줄일 때 r과 학습 iter는 2배), y = PSNR | Mip-NeRF 360 loss는 **16개 미만에서 붕괴**, Zip-NeRF loss는 완만하게 감소. 렌더링 비용을 줄이려 샘플을 줄일 때 중요한 **속도–품질 trade-off 그림** |

부록 Fig. 10([원문 보기](https://arxiv.org/html/2304.06706v3#A6.F10))은 거리 곡선 P(10000x, −0.25)를 distortion loss에 적용하면 카메라 근처 floater를 제대로 벌한다는 것을 보여준다(테스트 지표 영향은 작고 비디오 품질 개선용).

**실패 사례·한계**: (1) Blender 합성에서는 PSNR이 Mip-NeRF 360(512 hidden) 33.24보다 낮은 33.10(SSIM 0.971·LPIPS 0.031은 최고, 부록 Table 5). (2) iNGP보다 약 6배 느리게 학습하고, 단순 결합 기준선(0.30 h)보다 약 3배 느리다. (3) 렌더링 0.9 s로 실시간이 아니다(저자도 "렌더링 속도는 이 연구의 초점이 아님"이라고 명시). (4) 새 interlevel loss는 still-image 지표 개선이 작다(ablation J). 효과는 주로 비디오의 z-aliasing 제거로 나타나 정량 검증이 제한적. (5) 정적 장면 가정. 노출·조명 변화용 affine GLO는 비디오 결과에만 쓰고 정량 실험에는 쓰지 않음(부록 A).

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Mip-NeRF 360 데이터셋 평균 PSNR (Table 2):

```mermaid
xychart-beta
    title "Table 2 Mip-NeRF 360 데이터셋 PSNR (dB)"
    x-axis ["NeRF", "Mip-NeRF", "NeRF++", "iNGP", "mip360+iNGP", "Mip-NeRF 360", "Zip-NeRF"]
    y-axis "PSNR (dB)" 22 --> 30
    bar [23.85, 24.04, 25.11, 25.68, 26.43, 27.57, 28.54]
```

학습 시간 (Table 2, 시간 단위, 낮을수록 좋음. Zip-NeRF·Mip-NeRF 360·결합 기준선은 8× V100 실측, 나머지는 다른 하드웨어에서 환산한 근사치):

```mermaid
xychart-beta
    title "Table 2 학습 시간 (h, 낮을수록 좋음)"
    x-axis ["NeRF", "Mip-NeRF", "NeRF++", "iNGP", "mip360+iNGP", "Mip-NeRF 360", "Zip-NeRF"]
    y-axis "학습 시간 (h)" 0 --> 30
    bar [12.65, 9.64, 28.73, 0.15, 0.30, 21.69, 0.89]
```

Multiscale 360, 가장 거친 8× 스케일 PSNR (Table 1):

```mermaid
xychart-beta
    title "Table 1 Multiscale 360 8x 스케일 PSNR (dB)"
    x-axis ["mip360+iNGP", "iNGP", "Mip-NeRF 360", "Zip-NeRF"]
    y-axis "PSNR (dB)" 24 --> 34
    bar [25.58, 28.42, 30.86, 32.52]
```

렌더링 속도는 본문에 세 값만 있다: Zip-NeRF 0.9 s, Mip-NeRF 360 7.4 s, Mip-NeRF 360 + iNGP 0.2 s. FPS로 환산하면 약 1.1 / 0.14 / 5 FPS지만, 원문이 "render time"의 단위(프레임당 여부·해상도)를 명시하지 않아 환산값은 참고용이다.

### 3.2 핵심 수치 표

Table 2 — Mip-NeRF 360 데이터셋 (단일 스케일, 9장면 평균):

| 방법 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 학습 (h) | 렌더링 | 비고 |
| --- | --- | --- | --- | --- | --- | --- |
| NeRF | 23.85 | 0.605 | 0.451 | 12.65 | – | TPU, 환산 시간 |
| Mip-NeRF | 24.04 | 0.616 | 0.441 | 9.64 | – | TPU, 환산 시간 |
| NeRF++ | 25.11 | 0.676 | 0.375 | 28.73 | – | TPU, 환산 시간 |
| Instant NGP | 25.68 | 0.705 | 0.302 | 0.15 | – | RTX 3090 1장, 환산 시간, 튜닝된 하이퍼파라미터 사용 |
| Mip-NeRF 360 | 27.57 | 0.793 | 0.234 | 21.69 | 7.4 s | 8× V100 |
| Mip-NeRF 360 + iNGP | 26.43 | 0.786 | 0.225 | 0.30 | 0.2 s | 8× V100, 이 논문의 단순 결합 기준선 |
| **Zip-NeRF** | **28.54** | **0.828** | **0.189** | 0.89 | 0.9 s | 8× V100 |

Table 1 — Multiscale 360 (PSNR / SSIM / LPIPS, 스케일 1× / 2× / 4× / 8×):

| 방법 | 1× | 2× | 4× | 8× | 학습 (h) |
| --- | --- | --- | --- | --- | --- |
| Instant NGP | 24.36 / 0.642 / 0.366 | 25.23 / 0.712 / 0.251 | 26.84 / 0.809 / 0.142 | 28.42 / 0.877 / 0.092 | 0.15 |
| Mip-NeRF 360 | 27.51 / 0.779 / 0.254 | 29.19 / 0.864 / 0.136 | 30.45 / 0.912 / 0.077 | 30.86 / 0.931 / 0.058 | 21.86 |
| Mip-NeRF 360 + iNGP | 26.46 / 0.773 / 0.253 | 27.92 / 0.855 / 0.141 | 27.67 / 0.866 / 0.116 | 25.58 / 0.804 / 0.160 | 0.31 |
| **Zip-NeRF** | **28.25 / 0.822 / 0.198** | **30.00 / 0.892 / 0.099** | **31.57 / 0.933 / 0.056** | **32.52 / 0.954 / 0.037** | 0.90 |

장면별 PSNR (부록 Table 3, 단일 스케일): Zip-NeRF bicycle 25.80, flowers 22.40, garden 28.20, stump 27.55, treehill 23.89, room 32.65, counter 29.38, kitchen 32.50, bonsai 34.46. counter만 Mip-NeRF 360(29.44)보다 약간 낮다.

Blender (부록 Table 5, 평균 PSNR / SSIM / LPIPS): NeRF 31.74 / 0.953 / 0.050, Mip-NeRF 33.09 / 0.961 / 0.043, Mip-NeRF 360(512 hidden) 33.24 / 0.961 / 0.042, **Zip-NeRF 33.10 / 0.971 / 0.031**.

**수치 불일치·주의 메모**: (1) 본문 ablation 설명에서 unscented multisampling을 "(G)"라고 적었지만 Table 1에서는 (I) 행이다(G는 "No Appended Scale ω"). (2) Mip-NeRF 360 학습 시간이 Table 1은 21.86 h, Table 2는 21.69 h(데이터셋이 달라 모순은 아님). "24배"는 두 표 모두와 맞는다(21.69 / 0.89 ≈ 24.4). (3) 기준선 학습 시간 일부는 다른 하드웨어 측정값을 환산한 근사치(원문 회색 표시). (4) 렌더링 0.9 s의 단위·해상도 미표기.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 1 하단 (Multiscale 360, PSNR 1× / 8× 및 학습 시간. 전체 모델 28.25 / 32.52, 0.90 h):

| 제거·변경한 구성요소 | 성능 변화 (PSNR 1× / 8×, 학습 h) | 해석 |
| --- | --- | --- |
| A) Naive sampling (multisample·downweight 모두 끔 = NeRF/iNGP 방식) | 27.93 / 26.53, 0.53 | 거친 스케일에서 −6 dB. 핵심 기여 확인 |
| B) Naive supersampling 6× | 27.48 / 25.97, 2.54 | 같은 샘플 예산의 supersampling은 효과 없음 + 느림 |
| C) Jittered | 27.91 / 27.58, 0.55 | 거친 스케일 약간 개선 |
| D) Jittered supersampling 6× | 27.50 / 27.65, 3.04 | 마찬가지로 비효율 |
| E) No multisampling | 28.15 / 32.12, 0.54 | downweighting만 써도 대부분 회복 |
| F) No downweighting | 28.22 / 31.67, 0.88 | E와 F가 비슷하게 기여 |
| G) No appended scale ω | 28.23 / 32.19, 0.89 | 소폭 하락 |
| H) Random multisampling (6점) | 28.09 / 32.03, 0.95 | 비슷하지만 조금 나쁨 |
| I) Unscented multisampling (7점) | 28.27 / 32.46, 1.11 | 정확도 비슷, 더 느림 |
| J) No new interlevel loss | 28.12 / 32.23, 0.86 | 정지 이미지 지표 영향은 작음. 비디오에서 z-aliasing 발생 |
| K) No weight decay | 27.34 / 31.23, 0.90 | **큰 하락**. 정규화 weight decay는 단순하지만 매우 효과적 |
| L) Un-normalized weight decay | 27.99 / 32.09, 0.91 | 정규화(스케일별 평균)가 중요 |
| M) Small view-dependent MLP (iNGP 방식) | 27.41 / 31.11, 0.63 | 큰 view-dependent MLP가 반짝이는 표면과 floater 억제에 중요(부록 G) |

## 4. 방법 핵심

- **입력/출력**: 포즈가 있는 이미지(unbounded 장면) → 장면별 grid + MLP 모델 → 임의 시점·임의 스케일 anti-aliased 렌더링.
- **백본**: Mip-NeRF 360 구조(proposal 2라운드 + NeRF 라운드)에서 큰 MLP를 iNGP식 grid/hash 피라미드로 교체. NeRF grid: 10단계(16 → 8192, 2배 간격), 단계당 4채널, 128³ 초과는 hash. Proposal grid는 최대 512, 2048에서 자르고 1채널. View-dependent branch: bottleneck 256, 3층 × 256 MLP. JAX 구현.
- **핵심 아이디어**:
  1. Multisampling: 원뿔 구간마다 평균·분산이 일치하는 6점 hexagonal 패턴, 각 점은 σ = 0.5 · ṙt/√2인 등방 가우시안.
  2. Downweighting: grid 단계 ℓ마다 ω = erf(1/√(8σ²n²))로 feature를 줄임(grid 값이 0 평균이라는 가정 → weight decay로 유도). ω 자체도 feature로 추가.
  3. Anti-aliased interlevel loss: NeRF 히스토그램을 사각 펄스로 blur 후 proposal 구간에 재표본화, max(0, w − ŵ)²/ŵ.
  4. Power transformation P(x, λ)로 거리 정규화(g(x) = P(2x, −1.5)).
- **손실 함수**: 재구성 손실 + interlevel loss(×0.01, r = 0.03 / 0.003) + 정규화 weight decay Σ mean(V²)(×0.1) + distortion loss(×0.005).
- **학습 설정**: 25k iter, 배치 2^16 rays, Adam(β1 0.9, β2 0.99, ε 1e-15), lr 1e-2 → 1e-3 로그 감소, 처음 5k iter cosine warm-up, 8× NVIDIA V100-SXM2-16GB, 약 0.9 h. 공식 코드는 RTX 3080 1장에서 배치·lr을 1/8, iter를 8배로 돌려 비슷한 결과를 얻었다고 README에 기재.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 품질(Mip-NeRF 360 계열)과 속도(iNGP 계열)라는 두 흐름을 신호처리 원리로 통합. 2023년 기준 360 벤치마크 최고 수준 | 8× V100으로 약 1시간. 단일 소비자 GPU에서는 몇 배 더 걸림(README의 8배 iter 설정) |
| 공간 aliasing과 z-aliasing을 분리해 원인을 명확히 설명. ablation이 촘촘함(A–M 13개) | 렌더링 0.9 s로 실시간 불가. 3DGS 계열(실시간)과 비교 없음(논문 시점상) |
| 카메라 근처 내용 지원(power transformation), 근거리 floater 억제(distortion loss 곡선) | z-aliasing 개선은 주로 비디오에서 보여 정량 근거가 약함 |
| Apache-2.0 공식 코드 공개 | 정적 장면 가정. 메시·표면 추출, 변형, 조명 변화는 범위 밖 |
| multiscale 360 벤치마크 제안으로 스케일 일반화를 평가 가능하게 함 | multiscale 벤치마크는 downsample 기반 대리 실험(실제 줌·거리 변화 아님) |

**재현성**: 코드 ☑ ([camp_zipnerf](https://github.com/jonbarron/camp_zipnerf), JAX, **Apache-2.0** — 상업적 사용 가능. README에 "research code"라고 명시) · 가중치 ☐ (사전학습 모델 배포는 **원문 미확인**) · 데이터 ☑ (Mip-NeRF 360 데이터셋 공개, 이용 조건은 **원문 미확인**). 커뮤니티 PyTorch 재구현(zipnerf-pytorch, Apache-2.0)도 있으나 공식 수치 재현 여부는 확인하지 않음.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **진료실·로봇 작업공간 디지털 트윈**: 360 데이터셋의 실내 장면(room, counter, kitchen, bonsai)에서 PSNR 29–34 dB를 낸다. 치과 진료실, 유닛 체어, 로봇 베이스 주변을 오프라인으로 고품질 재구성해 시뮬레이션 배경이나 VLA 학습용 새 시점 이미지 생성(데이터 증강)에 쓸 수 있다. 렌더링이 0.9 s/장 수준이라 오프라인 데이터셋 생성에는 충분하다.
  - **근접 촬영 지원**: power transformation이 카메라 바로 앞 내용을 near plane 튜닝 없이 다루고, distortion loss 곡선이 카메라 근처 floater를 벌한다(Fig. 7, 10). 구강 카메라처럼 렌즈 몇 mm 앞에 대상이 있고 렌즈 앞 floater가 자주 생기는 상황과 맞는다.
  - **z-aliasing = 로봇 접근 동작**: z-aliasing은 카메라가 광축 방향으로 움직일 때 두드러진다(Fig. 4). 로봇 카메라가 치아로 다가가는 접근 궤적이 바로 이 경우다. 접근 궤적 렌더링 비디오로 데이터를 만든다면 이 loss가 깜빡임·사라짐을 막는다.
  - **반사 표면**: 큰 view-dependent MLP가 반짝이는 표면 품질과 floater에 중요했다(ablation M, −0.84 dB). 법랑질·금속 보철·타액 하이라이트가 있는 장면에서 iNGP 기본 설정보다 낫다.
  - 코드 **Apache-2.0** → 사내·상용 사용 가능(Inria 3DGS 같은 비상업 라이선스 제약 없음).
- **주의할 점**:
  - **실시간 아님**: 로봇 제어 루프·술중 시각화에는 쓸 수 없다. 실시간이 필요하면 3DGS/Mip-Splatting 계열을 쓰고, 이 모델은 품질 상한(teacher)이나 오프라인 생성기로 쓴다.
  - **동축 조명·자동 노출**: 구강 카메라는 광원이 같이 움직이고 자동 노출이 바뀐다. 정적 조명 가정을 깨므로 노출 변화용 affine GLO(부록 A, 비디오 전용)를 켜고, 이동 하이라이트 마스킹을 검토해야 한다.
  - **변형·타액**: 정적 장면 전용이다. 혀·볼 움직임, 타액 흐름이 있으면 floater가 생긴다. 구강 내 장면은 변형 모델(EndoNeRF, Deform3DGS 계열)이 필요하다.
  - **적은 시점**: 360 데이터셋은 장면을 크게 둘러 찍은 조밀한 촬영이다. 구강처럼 시점 범위가 좁고 적으면 품질이 크게 떨어질 수 있으며, 이 논문은 sparse-view 실험이 없다.
  - **계산 자원**: 논문 수치는 8× V100. 우리 GPU 1장에서 학습 시간과 품질을 먼저 확인해야 한다.
  - **형상 정확도 미보장**: 표면 추출·mm 정확도 평가가 없다. 치아 형상은 IOS·CBCT를 기준으로 하고 Zip-NeRF는 외관 표현용으로 본다.
- **다음 액션**:
  - [ ] 로봇 작업공간(진료 유닛 + 로봇) 360° 촬영으로 Zip-NeRF 학습, GPU 1장 기준 학습 시간·PSNR 측정 — 담당자 미정 — 기한 미정
  - [ ] 같은 데이터를 3DGS/Mip-Splatting으로도 학습해 품질–속도–라이선스 비교표 작성 — 담당자 미정 — 기한 미정
  - [ ] typodont 근접 촬영에서 power transformation 효과(near plane 없이 학습)와 접근 궤적 렌더링의 깜빡임 확인 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [NeRF (Mildenhall et al., ECCV 2020)](../2020/2020_Mildenhall_NeRF.md) | 선행 연구: 기본 틀. 360 데이터셋에서 23.85 dB(Table 2) |
| [Mip-NeRF (Barron et al., ICCV 2021)](../2021/2021_Barron_MipNeRF.md) | 선행 연구: cone tracing + IPE. 이 논문은 IPE를 grid에 쓰기 위해 multisampling + downweighting으로 대체 |
| [Instant-NGP (Müller et al., SIGGRAPH 2022)](../2022/2022_Muller_InstantNGP.md) | 선행 연구: 이 논문이 가져온 multiresolution hash grid. 0.15 h로 빠르지만 25.68 dB |
| Mip-NeRF 360 (Barron et al., CVPR 2022) | 선행 연구: proposal network, contraction, distortion loss, 360 데이터셋의 출처. 별도 리뷰 없음 |
| [3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023)](../2023/2023_Kerbl_3DGS.md) | 경쟁·대체: 실시간 렌더링. 같은 해에 나온 다른 방향(명시적 가우시안). 라이선스는 해당 리뷰 참조 |
| [Mip-Splatting (Yu et al., CVPR 2024)](../2024/2024_Yu_MipSplatting.md) | 후속(다른 표현): 3DGS의 스케일 aliasing을 해결. "실시간 + anti-aliasing"이 필요할 때의 대안 |
| [2DGS (Huang et al., SIGGRAPH 2024)](../2024/2024_Huang_2DGS.md) | 대조: 형상(표면) 정확도 중심 |
| [CAT3D (Gao et al., NeurIPS 2024)](../2024/2024_Gao_CAT3D.md) | 후속 활용: 생성 모델로 만든 다시점 이미지를 Zip-NeRF 계열로 3D 재구성. 적은 시점 문제의 보완책 |
| [pixelSplat](../2024/2024_Charatan_pixelSplat.md) · [MVSplat](../2024/2024_Chen_MVSplat.md) · [AnySplat](../2025/2025_AnySplat.md) · [LVSM](../2025/2025_Jin_LVSM.md) · [LGTM](../2026/2026_LGTM.md) | 대조: 장면별 최적화 없는 feed-forward NVS |
| [EndoNeRF](../2022/2022_Wang_EndoNeRF.md) · [Deform3DGS](../2024/2024_Yang_Deform3DGS.md) | 의료 확장: 변형 조직 재구성. 구강 내 연조직에 필요 |
| [DentalSplat (2025)](../2025/2025_DentalSplat.md) · [DentalGS (2026)](../2026/2026_DentalGS.md) | 치과 도메인 적용 사례 |
