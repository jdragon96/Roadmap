# [3DGS] 3D Gaussian Splatting for Real-Time Radiance Field Rendering

> **한 줄 요약**: 장면을 수백만 개의 이방성 3D 가우시안(위치·공분산·불투명도·SH 색)으로 표현하고, SfM 점에서 시작해 clone/split/prune로 밀도를 조절하며 최적화한 뒤, 타일 기반 GPU 래스터라이저로 정렬·α-blending해서, Mip-NeRF 360 데이터셋에서 Mip-NeRF360과 같은 급의 품질(PSNR 27.21 vs 27.69)을 **1080p 134 FPS**·학습 41분으로 처음 달성했다(Table 1).

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Bernhard Kerbl\*, Georgios Kopanas\* (공동 1저자), Thomas Leimkühler, George Drettakis · Inria, Université Côte d'Azur (France), Max-Planck-Institut für Informatik (Germany) |
| 학회/저널 · 연도 | ACM Transactions on Graphics 42(4), SIGGRAPH 2023 · DOI [10.1145/3592433](https://doi.org/10.1145/3592433). arXiv journal-ref는 "July 2023", 저자 PDF 표기는 "Article 1 (August 2023)". arXiv v1 2023-08-08. [SIGGRAPH 2023 보도자료](https://s2023.siggraph.org/siggraph-2023-conference-commemorates-50-years-of-innovations-with-growth-in-contributed-works-and-in-person-attendees/)에 Technical Papers Best Paper Award로 소개 |
| 링크 | [Paper (DOI)](https://doi.org/10.1145/3592433) · [arXiv](https://arxiv.org/abs/2308.04079) · [arXiv HTML](https://arxiv.org/html/2308.04079v1) · [Project](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [Code](https://github.com/graphdeco-inria/gaussian-splatting) (Gaussian-Splatting License, **비상업 연구·평가 전용**) · Data: Mip-NeRF 360 · Tanks&Temples · Deep Blending · NeRF-Synthetic(모두 기존 공개 데이터셋. 저자 렌더 결과는 프로젝트 페이지에 공개) |
| 태스크 | 정적 장면의 novel view synthesis (장면별 최적화) + 실시간 렌더링 |
| 대상 구조 | 실내·실외, bounded·unbounded 실제 장면 13개(Mip-NeRF 360 전체 9개, T&T 2개, Deep Blending 2개)와 합성 객체 8개(NeRF-Synthetic) |
| 데이터 | Mip-NeRF 360 (bicycle, flowers, garden, stump, treehill, room, counter, kitchen, bonsai) · Tanks&Temples (Truck, Train) · Deep Blending (Playroom, DrJohnson) · NeRF-Synthetic 8장면(흰 배경, 랜덤 초기화). 8번째 사진마다 test로 분리(Mip-NeRF360 방식). 입력 해상도는 데이터셋 원래 해상도 유지 |
| 핵심 지표 | Mip-NeRF 360: PSNR 27.21 · SSIM 0.815 · LPIPS 0.214 · 학습 41m33s · **134 FPS** · 734 MB (Ours-30K, Table 1, A6000). T&T: 23.14 · 0.841 · 0.183 · 26m54s · 154 FPS · 411 MB. Deep Blending: 29.41 · 0.903 · 0.243 · 36m2s · 137 FPS · 676 MB. NeRF-Synthetic 평균 PSNR 33.32 (Table 2), 180–300 FPS |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#3DGS` `#gaussian-splatting` `#novel-view-synthesis` `#real-time-rendering` `#tile-rasterizer` `#adaptive-density-control` `#SfM` `#Inria`

---

## 1. 3줄 요약

1. **문제** — 품질 최고인 Mip-NeRF360은 학습 최대 48시간·렌더 10초/프레임이고, 빠른 방법(Instant-NGP, Plenoxels)은 품질을 희생하며 렌더도 10–15 FPS 수준이다. unbounded 실제 장면을 1080p로 실시간(≥30 FPS) 렌더하는 방법이 없었다.
2. **방법** — (1) SfM 희소 점에서 시작하는 **이방성 3D 가우시안** 표현, (2) 최적화와 번갈아 하는 **적응적 밀도 제어**(작은 것은 clone, 큰 것은 split, 투명한 것은 prune), (3) 16×16 타일 + 한 번의 GPU radix sort로 깊이 정렬 후 α-blending 하는 **미분 가능한 타일 래스터라이저**. 신경망이 전혀 없다.
3. **결과** — Mip-NeRF 360에서 PSNR 27.21 / LPIPS 0.214로 Mip-NeRF360(27.69 / 0.237, 원 논문 수치)과 동급 품질을 134 FPS로 렌더. 7K iteration(약 6분)만 돌려도 Instant-NGP와 비슷한 품질(25.60 dB, 160 FPS)이다(Table 1).

## 2. 그림으로 보는 논문

> arXiv HTML figure anchor(`#S2.F2` 등)와 arXiv PDF 페이지(`#page=N`)를 같이 걸었다. 그림·표 번호는 원문 그대로다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 이미지 + SfM 카메라<br/>COLMAP 희소 점군"] --> B["초기화: 점마다 3D 가우시안<br/>공분산 = 가까운 3점 평균거리의 등방형<br/>SH는 0차만 시작"]
    B --> C["파라미터: 위치 p, 스케일 s + 쿼터니언 q<br/>Sigma = R S S^T R^T<br/>불투명도 alpha sigmoid, SH degree 3"]
    C --> D["투영: Sigma' = J W Sigma W^T J^T<br/>2D 가우시안 splat"]
    D --> E["타일 래스터라이저<br/>16x16 타일, 99% 신뢰구간 frustum culling<br/>키 = 타일 ID + 깊이, GPU radix sort 1회"]
    E --> F["타일별 front-to-back alpha-blending<br/>alpha 포화 시 픽셀 종료"]
    F --> G["렌더 이미지"]
    G --> H["Loss = 0.8 L1 + 0.2 D-SSIM"]
    H -->|"backward: 타일 리스트를 back-to-front 재순회<br/>gradient 받는 splat 수 제한 없음"| C
    C --> I["적응적 밀도 제어, 100 iter마다<br/>view-space 위치 gradient 0.0002 초과 시<br/>작은 것 clone / 큰 것 split, 스케일 1/1.6<br/>alpha 낮은 것 prune, 3000 iter마다 alpha 리셋"]
    I --> C
```

학습은 30K iteration. 안정화를 위해 1/4 해상도로 시작해 250, 500 iteration에서 두 번 업샘플하고, SH는 1000 iteration마다 한 band씩 늘린다(Sec. 7.1).

### 2.2 핵심 Figure 해설

#### Fig. 1 — 속도·품질 한눈에 보기 ([HTML](https://arxiv.org/html/2308.04079v1#S0.F1) · [PDF p.1](https://arxiv.org/pdf/2308.04079v1#page=1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 실외 장면 하나(캡션에 장면 이름 없음)에서 Instant-NGP, Plenoxels, Mip-NeRF360, Ours 2개 설정의 렌더 결과와 FPS·학습 시간·PSNR | 각 패널 라벨: InstantNGP 9.2 fps / 7분 / 22.1 dB, Plenoxels 8.2 fps / 26분 / 21.9 dB, Mip-NeRF360 0.071 fps / 48시간 / 24.3 dB, Ours 135 fps / 6분 / 23.6 dB, Ours 93 fps / 51분 / 25.2 dB | **속도–품질 trade-off 그림**. 같은 학습 시간이면 Instant-NGP와 비슷한 품질, 더 오래 학습하면 Mip-NeRF360을 넘고 렌더는 3자릿수 FPS |

#### Fig. 2 — 최적화 파이프라인 ([HTML](https://arxiv.org/html/2308.04079v1#S2.F2) · [PDF p.5](https://arxiv.org/pdf/2308.04079v1#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| SfM Points → Initialization → 3D Gaussians → Projection → Differentiable Tile Rasterizer → Image, 그리고 Adaptive Density Control | 검은 화살표 = 연산 흐름, 파란(gradient) 화살표 = 역전파 흐름 | 학습과 렌더에 **같은 래스터라이저**를 쓴다. 학습이 빠른 이유도 렌더러가 빠르기 때문 |

#### Fig. 3 / Fig. 10 — 이방성 가우시안 ([Fig. 3](https://arxiv.org/html/2308.04079v1#S4.F3) · [Fig. 10](https://arxiv.org/html/2308.04079v1#S7.F10) · [PDF p.5, p.11](https://arxiv.org/pdf/2308.04079v1#page=11))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 3: 최적화된 가우시안을 60% 축소해 보여 줌. Fig. 10: 이방성 끄기(Isotropic) vs 켜기(Full) | Fig. 3 오른쪽 끝이 축소 시각화. Fig. 10의 Ficus는 두 설정 모두 가우시안 5k개로 제한 | 길쭉한 가우시안이 얇은 구조·표면을 적은 개수로 덮는다. 같은 개수에서 이방성이 품질을 크게 올린다 |

#### Fig. 4 — 적응적 밀도 제어 ([HTML](https://arxiv.org/html/2308.04079v1#S5.F4) · [PDF p.6](https://arxiv.org/pdf/2308.04079v1#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 위: under-reconstruction(작은 형상을 덮지 못함) → clone. 아래: over-reconstruction(큰 splat 하나가 작은 형상을 덮음) → split | 검은 윤곽 = 실제 형상, 타원 = 가우시안 | 두 경우 모두 view-space 위치 gradient가 커지는 것을 신호로 쓴다. clone은 부피·개수 증가, split은 부피 보존·개수 증가 |

#### Fig. 5 — 정성 비교 ([HTML](https://arxiv.org/html/2308.04079v1#S6.F5) · [PDF p.7](https://arxiv.org/pdf/2308.04079v1#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Bicycle, Garden, Stump, Counter, Room(Mip-NeRF 360), Playroom, DrJohnson(Deep Blending), Truck, Train(T&T)의 held-out 뷰에서 GT / Ours / Mip-NeRF360 / InstantNGP / Plenoxels | 행 = 장면, 열 = 방법. 화살표·inset이 차이 부분 | Mip-NeRF360도 식생(Bicycle, Stump)이나 벽(Room)이 흐린데 3DGS는 선명하다(Sec. 7.2) |

#### Fig. 6 — 7K vs 30K iteration ([HTML](https://arxiv.org/html/2308.04079v1#S6.F6) · [PDF p.8](https://arxiv.org/pdf/2308.04079v1#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Train 장면 등에서 7K(약 5–8분)와 30K(약 35분) 결과 | 위 장면은 배경 아티팩트 차이가 크고, 아래 장면은 거의 차이 없음 | 빠른 미리보기는 7K로 충분한 경우가 많다. 배경이 넓은 장면은 30K가 필요 |

#### Fig. 7 / Fig. 8 / Fig. 9 — ablation 시각화 ([Fig. 7](https://arxiv.org/html/2308.04079v1#S7.F7) · [Fig. 8](https://arxiv.org/html/2308.04079v1#S7.F8) · [Fig. 9](https://arxiv.org/html/2308.04079v1#S7.F9) · [PDF p.10](https://arxiv.org/pdf/2308.04079v1#page=10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 7: SfM 초기화 vs 랜덤 초기화. Fig. 8: clone/split 제거. Fig. 9: gradient 받는 가우시안 10개로 제한(Pulsar 방식) | 위·아래 또는 좌·우 비교 | 랜덤 초기화는 주로 **배경**과 시점이 덜 덮인 영역에서 floater가 남는다. split이 없으면 배경이 무너진다. gradient 제한은 Truck에서 11 dB 하락 |

#### Fig. 11 / Fig. 12 — 실패 사례 ([Fig. 11](https://arxiv.org/html/2308.04079v1#S7.F11) · [Fig. 12](https://arxiv.org/html/2308.04079v1#S7.F12) · [PDF p.11](https://arxiv.org/pdf/2308.04079v1#page=11))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 11(Train): Mip-NeRF360은 floater·grainy, 3DGS는 거친 이방성 가우시안으로 배경 디테일 손실. Fig. 12(DrJohnson): 학습 뷰와 겹침이 적은 시점의 아티팩트 | 왼쪽 Mip-NeRF360, 오른쪽 3DGS | 관측이 부족한 영역에서는 두 계열 모두 실패한다. 3DGS 특유의 실패는 "길쭉한/얼룩진(splotchy) 가우시안"과 popping |

**실패 사례**: (1) 관측이 부족한 영역의 아티팩트(Fig. 11, 12). (2) 길쭉하거나 얼룩진 가우시안. (3) **popping**: 큰 가우시안이 생기는 view-dependent 영역에서 잘 생기며, 원인은 guard band에 의한 단순 culling과 픽셀별 정렬 없이 타일 단위로만 정렬하는 근사 가시성(가우시안의 깊이·블렌딩 순서가 갑자기 바뀜) (Sec. 7.4). (4) 정규화가 전혀 없어 unseen 영역에 취약. (5) 매우 큰 장면(도시 규모)은 위치 learning rate를 낮춰야 수렴. (6) 메모리: 대형 장면 학습 시 GPU 피크 메모리 20 GB 초과 가능, 렌더에도 모델 수백 MB + 래스터라이저 30–500 MB 필요.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Mip-NeRF 360 데이터셋, PSNR (Table 1. M-NeRF360 값은 원 논문 수치 †):

```mermaid
xychart-beta
    title "Table 1 Mip-NeRF 360 PSNR (dB)"
    x-axis ["Plenoxels", "INGP-Base", "INGP-Big", "M-NeRF360", "Ours-7K", "Ours-30K"]
    y-axis "PSNR (dB)" 20 --> 29
    bar [23.08, 25.30, 25.59, 27.69, 25.60, 27.21]
```

Mip-NeRF 360 데이터셋, 렌더 FPS (Table 1, A6000):

```mermaid
xychart-beta
    title "Table 1 Mip-NeRF 360 렌더 FPS"
    x-axis ["Plenoxels", "INGP-Base", "INGP-Big", "M-NeRF360", "Ours-7K", "Ours-30K"]
    y-axis "FPS" 0 --> 180
    bar [6.79, 11.7, 9.43, 0.06, 160, 134]
```

Mip-NeRF 360 데이터셋, 학습 시간 (Table 1, 분으로 환산. M-NeRF360은 48시간 = 2,880분이라 축 밖이어서 제외):

```mermaid
xychart-beta
    title "Table 1 Mip-NeRF 360 학습 시간 (분)"
    x-axis ["Plenoxels", "INGP-Base", "INGP-Big", "Ours-7K", "Ours-30K"]
    y-axis "학습 시간 (min)" 0 --> 45
    bar [25.8, 5.6, 7.5, 6.4, 41.6]
```

Mip-NeRF 360 데이터셋, 저장 메모리 (Table 1, MB 환산):

```mermaid
xychart-beta
    title "Table 1 Mip-NeRF 360 모델 메모리 (MB)"
    x-axis ["Plenoxels", "INGP-Base", "INGP-Big", "M-NeRF360", "Ours-7K", "Ours-30K"]
    y-axis "Memory (MB)" 0 --> 2200
    bar [2100, 13, 48, 8.6, 523, 734]
```

읽는 법: 3DGS는 렌더 속도에서 다른 방법보다 한 자릿수 이상 빠르지만 **메모리는 NeRF 계열보다 수십 배 크다**(734 MB vs Instant-NGP 13–48 MB). 디지털 트윈·임베디드 탑재를 생각하면 이 메모리가 실제 제약이 된다.

### 3.2 핵심 수치 표

Table 1 — 세 실제 데이터셋 (†: 원 논문 수치 인용, 나머지는 저자 재실행. 학습·렌더 A6000. Mip-NeRF360 학습은 A100 4장 12시간 = 단일 GPU 48시간 환산):

| 데이터셋 | 방법 | SSIM ↑ | PSNR ↑ | LPIPS ↓ | Train | FPS ↑ | Mem |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mip-NeRF 360 | Plenoxels | 0.626 | 23.08 | 0.463 | 25m49s | 6.79 | 2.1 GB |
| | INGP-Base | 0.671 | 25.30 | 0.371 | 5m37s | 11.7 | 13 MB |
| | INGP-Big | 0.699 | 25.59 | 0.331 | 7m30s | 9.43 | 48 MB |
| | M-NeRF360 | 0.792† | **27.69†** | 0.237† | 48h | 0.06 | 8.6 MB |
| | Ours-7K | 0.770 | 25.60 | 0.279 | 6m25s | **160** | 523 MB |
| | **Ours-30K** | **0.815** | 27.21 | **0.214** | 41m33s | 134 | 734 MB |
| Tanks&Temples | Plenoxels | 0.719 | 21.08 | 0.379 | 25m5s | 13.0 | 2.3 GB |
| | INGP-Base | 0.723 | 21.72 | 0.330 | 5m26s | 17.1 | 13 MB |
| | INGP-Big | 0.745 | 21.92 | 0.305 | 6m59s | 14.4 | 48 MB |
| | M-NeRF360 | 0.759 | 22.22 | 0.257 | 48h | 0.14 | 8.6 MB |
| | Ours-7K | 0.767 | 21.20 | 0.280 | 6m55s | **197** | 270 MB |
| | **Ours-30K** | **0.841** | **23.14** | **0.183** | 26m54s | 154 | 411 MB |
| Deep Blending | Plenoxels | 0.795 | 23.06 | 0.510 | 27m49s | 11.2 | 2.7 GB |
| | INGP-Base | 0.797 | 23.62 | 0.423 | 6m31s | 3.26 | 13 MB |
| | INGP-Big | 0.817 | 24.96 | 0.390 | 8m | 2.79 | 48 MB |
| | M-NeRF360 | 0.901 | 29.40 | 0.245 | 48h | 0.09 | 8.6 MB |
| | Ours-7K | 0.875 | 27.78 | 0.317 | 4m35s | **172** | 386 MB |
| | **Ours-30K** | **0.903** | **29.41** | **0.243** | 36m2s | 137 | 676 MB |

Table 2 — NeRF-Synthetic PSNR (100K 랜덤 초기화, 흰 배경. 경쟁 방법은 각 원 논문 수치):

| 방법 | Mic | Chair | Ship | Materials | Lego | Drums | Ficus | Hotdog | 평균 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Plenoxels | 33.26 | 33.98 | 29.62 | 29.14 | 34.10 | 25.35 | 31.83 | 36.81 | 31.76 |
| INGP-Base | 36.22 | 35.00 | **31.10** | 29.78 | **36.39** | 26.02 | 33.51 | 37.40 | 33.18 |
| Mip-NeRF | **36.51** | 35.14 | 30.41 | **30.71** | 35.70 | 25.48 | 33.29 | 37.48 | 33.09 |
| Point-NeRF | 35.95 | 35.40 | 30.97 | 29.61 | 35.04 | 26.06 | **36.13** | 37.30 | 33.30 |
| **Ours-30K** | 35.36 | **35.83** | 30.80 | 30.00 | 35.78 | **26.15** | 34.87 | **37.72** | **33.32** |

합성 장면은 100K 랜덤 가우시안에서 시작해 6–10K개로 빠르게 pruning된 뒤 30K iteration 후 200–500K개가 되고, 180–300 FPS로 렌더된다. Zhang et al. 2022의 점 기반 모델과 비교하면 점 개수 약 1/4, 모델 크기 3.8 MB(상대 9 MB)로 그 PSNR을 넘는다(SH 2 degree만 사용, Sec. 7.2 Compactness).

Appendix D(Table 4–9)에 장면별 SSIM·PSNR·LPIPS가 있다. 저자 재실행 Mip-NeRF360의 Mip-NeRF 360 평균은 PSNR 27.58 · SSIM 0.790 · LPIPS 0.240이다.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 3 — PSNR, Truck·Garden·Bicycle 3장면(고해상도 원본을 직접 다운샘플해 JPEG 아티팩트 제거), 5K / 30K iteration 평균:

| 제거·변경한 구성요소 | 평균 PSNR 5K / 30K (Full 23.90 / 26.05) | 해석 |
| --- | --- | --- |
| Limited-BW (gradient 받는 가우시안 앞 10개로 제한) | 19.16 / 19.19 | 최악. 근사 gradient로 최적화 불안정, Truck은 30K에서 13.84 dB(Full 24.81 대비 약 11 dB 하락) |
| Random Init (SfM 대신 카메라 bbox 3배 큐브 균일 샘플) | 19.17 / 20.42 | 완전 실패는 아니지만 배경·저관측 영역 floater. Truck 30K 18.02 dB |
| No-Split | 21.50 / 23.90 | 큰 가우시안을 못 쪼개 배경 재구성 실패(Fig. 8) |
| No-SH (view-dependent 색 제거) | 23.48 / 25.35 | SH가 view-dependent 효과를 보정 |
| No-Clone | 23.35 / 25.91 | 얇은 구조에서 수렴이 느림 |
| Isotropic (스칼라 반경 1개) | 23.56 / 25.23 | 표면 정렬 능력 저하(Fig. 10) |
| **Full** | **23.90 / 26.05** | |

## 4. 방법 핵심

- **입력/출력**: 정적 장면 다중 이미지 + SfM(COLMAP) 카메라·희소 점군 → 장면별 3D 가우시안 집합(장면당 100만–500만 개) → 임의 시점 실시간 렌더.
- **백본**: 신경망 없음. 가우시안별 파라미터(위치, 스케일 3 + 쿼터니언 4, 불투명도, SH 계수 degree 3)를 PyTorch에서 직접 최적화. 래스터라이저만 CUDA(NVIDIA CUB radix sort). 모든 파라미터의 gradient를 수식으로 직접 유도(Appendix A).
- **핵심 아이디어**:
  1. 공분산을 R S Sᵀ Rᵀ로 분해해 항상 유효한 이방성 가우시안을 gradient descent로 최적화.
  2. 위치 gradient 기반 clone/split + α 기반 prune + 주기적 α 리셋으로 floater와 개수 폭증 제어.
  3. 화면 전체를 타일별 키(상위 비트 타일 ID, 하위 32비트 깊이)로 한 번만 radix sort → 타일별 front-to-back α-blending. backward는 per-pixel 리스트를 저장하지 않고 타일 리스트를 다시 back-to-front로 순회(메모리 상수 오버헤드). α < 1/255는 skip, α는 0.99로 clamp, 누적 0.9999 전에 중단.
- **손실 함수**: L = (1 − λ)L1 + λ·D-SSIM, λ = 0.2.
- **학습 설정**: 30K iteration(7K 설정도 보고), 위치만 exponential decay lr, 100 iteration마다 densify(warm-up 후), view-space 위치 gradient 임계 0.0002, split 스케일 1/1.6, 3,000 iteration마다 α 리셋. 1/4 해상도 warm-up(250, 500에서 업샘플). 모든 실험 같은 하이퍼파라미터. A6000. 학습 시간의 약 80%가 Python 코드에서 소요(Sec. 8)라 CUDA로 옮기면 더 빨라질 여지.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 1080p에서 100 FPS 이상 실시간 렌더 + SOTA급 품질. 실제 장면 3종에서 검증 | 저장 메모리가 NeRF 계열보다 훨씬 큼(411–734 MB vs INGP 13–48 MB). 학습 피크 GPU 메모리 20 GB 초과 가능 |
| 7K iteration(5–7분)으로도 Instant-NGP급 품질. 학습 시간 대비 품질 곡선이 좋음 | SfM 초기화 의존. 랜덤 초기화 시 Table 3 평균 30K에서 −5.6 dB |
| 명시적 표현이라 편집·합성·외부 렌더러 이식이 쉬움(후속 연구가 폭발적으로 많음) | 정규화가 없어 관측이 부족한 영역·희소 시점에 취약, popping 아티팩트 |
| 하이퍼파라미터를 모든 장면에 고정해도 동작 | 형상(표면)이 명시적으로 정의되지 않음. 메시 추출은 future work로 남김 |
| 코드·뷰어·전체 테스트 렌더 공개로 재현성 높음 | 학습·테스트를 같은 해상도·거리에서만 평가. 줌 인·아웃 시 aliasing·erosion 문제는 [Mip-Splatting](../2024/2024_Yu_MipSplatting.md)이 지적 |

**재현성**: 코드 ☑ ([graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting), Gaussian-Splatting License: "non-commercially, i.e., for research and/or evaluation purposes only", 상업적 사용·배포는 Inria·MPII의 사전 명시적 동의 필요, 문의처 Inria 기술이전 창구 stip-sophia.transfert@inria.fr. `utils/loss_utils.py`만 MIT) · 가중치: 장면별 최적화라 해당 없음 · 데이터 ☑ (모두 기존 공개 데이터셋, 각 데이터셋 이용 조건은 별도 확인). Apache-2.0으로 독립 구현된 [gsplat](https://github.com/nerfstudio-project/gsplat)(nerfstudio)이 있다. README는 "원 논문에서 영감을 받았다"고만 적고 있어, 제품에 쓰기 전 코드 출처·라이선스를 법무가 검토해야 한다.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **디지털 트윈·시뮬레이터용 실시간 렌더러**: 로봇 카메라로 찍은 구강 모형·작업 환경을 재구성하면 100 FPS 이상으로 임의 시점을 렌더할 수 있다. 원격 조작 UI의 자유 시점 시각화나 로봇 시뮬레이터 안의 사실적 배경으로 쓸 수 있다.
  - **VLA 학습 데이터 증강**: 실제 수집한 에피소드의 정적 장면을 재구성한 뒤, 카메라 포즈를 조금씩 흔든 새 시점 영상을 렌더해 시점 변화에 강건한 정책을 학습시키는 용도. 렌더가 빨라서 대량 생성이 현실적이다.
  - **초기화를 IOS·CBCT로 대체하는 실험**: 3DGS는 SfM 점이 없으면 크게 나빠진다(랜덤 초기화 30K 평균 20.42 vs 26.05 dB). 구강 내는 무늬 없는 법랑질·침 때문에 COLMAP 점이 부족할 가능성이 큰데, 우리는 **IOS 스캔(조밀하고 정확한 표면 점군)** 이 있다. 로봇 포즈로 카메라를 맞추고 IOS 점군을 정합해 초기 가우시안으로 쓰면 SfM 의존을 줄일 수 있다(논문에 없는 우리 아이디어, 검증 필요).
  - **7K iteration 미리보기**: 수집 직후 5–7분 안에 재구성 품질을 확인하는 QA 루프로 쓰기 좋다.
- **주의할 점**:
  - **라이선스가 가장 큰 제약**: 공식 코드는 연구·평가 전용이다. 회사 제품·사내 서비스·고객 배포에는 Inria 상업 라이선스를 받거나 독립 구현(gsplat, Apache-2.0)을 써야 한다. gsplat도 출처·특허 리스크를 법무와 확인한다. Inria 코드에서 파생된 후속 저장소는 같은 라이선스를 물려받는 경우가 있다(Mip-Splatting 저장소는 같은 Gaussian-Splatting License임을 확인).
  - **젖은 표면 반사**: SH degree 3으로만 view-dependent 색을 표현하고, popping은 view-dependent 영역의 큰 가우시안에서 잘 생긴다(Sec. 7.4). 침·법랑질 하이라이트는 floater·popping 위험이 크다. 교차 편광 촬영 등 데이터 쪽 대응을 검토한다.
  - **희소 시점·좁은 시야**: 평가 데이터는 모두 조밀한 캡처다. 학습 뷰와 겹침이 적은 시점에서 깨진다(Fig. 12). 구강 내 카메라 궤적이 제한적이면 렌더 가능한 시점 범위도 좁다는 점을 VLA 증강 범위 설계에 반영해야 한다. 희소 시점은 [pixelSplat](../2024/2024_Charatan_pixelSplat.md), [MVSplat](../2024/2024_Chen_MVSplat.md), [AnySplat](../2025/2025_AnySplat.md) 계열을 함께 본다.
  - **형상 정확도는 보장되지 않음**: 가우시안은 표면이 아니다. 로봇 경로 계획·충돌 검사용 형상은 IOS/CBCT 또는 [2DGS](../2024/2024_Huang_2DGS.md)를 쓰고, 3DGS는 "보이는 모습" 용도로 한정한다.
  - **정적 장면 가정**: 혀·뺨·침·로봇 도구 움직임이 있으면 깨진다. 변형 장면은 [Deform3DGS](../2024/2024_Yang_Deform3DGS.md), [EndoNeRF](../2022/2022_Wang_EndoNeRF.md) 참고.
  - **카메라 거리 변화**: 로봇이 치아에 접근하면 학습 때와 샘플링 비율이 달라져 erosion·aliasing이 생긴다. 이 문제는 [Mip-Splatting](../2024/2024_Yu_MipSplatting.md)이 다룬다.
  - **메모리**: 장면당 수백 MB, 학습 피크 20 GB 이상 가능. 엣지 장비 탑재 시 압축 기법 검토가 필요하다.
- **다음 액션**:
  - [ ] 구강 모형 + 로봇 장착 카메라 데이터로 gsplat(Apache-2.0) 기반 재구성 파이프라인 구축, 7K/30K 품질·FPS·메모리 측정 — 담당자 미정 — 기한 미정
  - [ ] SfM 초기화 vs IOS 점군 초기화(로봇 포즈로 정합) 비교 — 담당자 미정 — 기한 미정
  - [ ] VLA 데이터 증강: 재구성 장면에서 카메라 포즈를 ±일정 범위로 흔들어 렌더한 영상의 품질 한계(어느 각도부터 깨지는지) 측정 — 담당자 미정 — 기한 미정
  - [ ] Inria 공식 코드 상업 라이선스 필요 여부와 gsplat 사용 조건 법무 검토 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [NeRF (Mildenhall et al., 2020)](../2020/2020_Mildenhall_NeRF.md) | 선행 연구: 같은 이미지 형성 모델(α-blending ≡ 볼륨 렌더링, 식 1–3)을 공유 |
| [Mip-NeRF (Barron et al., 2021)](../2021/2021_Barron_MipNeRF.md) | 비교 대상: NeRF-Synthetic Table 2 기준선 |
| [Instant-NGP (Müller et al., 2022)](../2022/2022_Muller_InstantNGP.md) | 비교 대상: 빠른 NeRF 대표. INGP-Base/Big로 Table 1에서 비교 |
| [Zip-NeRF (Barron et al., 2023)](../2023/2023_Barron_ZipNeRF.md) | 동시대 비교: NeRF 계열 품질 최고 방법. Mip-Splatting이 3DGS와 함께 비교 |
| [Mip-Splatting (Yu et al., 2024)](../2024/2024_Yu_MipSplatting.md) | 후속 연구: 3DGS의 줌 인·아웃 aliasing·erosion을 3D smoothing + 2D Mip 필터로 해결 |
| [2DGS (Huang et al., 2024)](../2024/2024_Huang_2DGS.md) | 후속 연구: 가우시안을 2D 디스크로 바꿔 형상 정확도 개선 |
| [pixelSplat (Charatan et al., 2024)](../2024/2024_Charatan_pixelSplat.md) · [MVSplat (Chen et al., 2024)](../2024/2024_Chen_MVSplat.md) · [AnySplat (2025)](../2025/2025_AnySplat.md) | 후속 연구: 장면별 최적화 없이 소수 이미지에서 가우시안을 feed-forward로 예측 |
| [CAT3D (Gao et al., 2024)](../2024/2024_Gao_CAT3D.md) · [LVSM (Jin et al., 2025)](../2025/2025_Jin_LVSM.md) · [LGTM (2026)](../2026/2026_LGTM.md) | 대조: 생성 모델·대형 모델 기반 NVS. 희소 시점 보완 |
| [EndoNeRF (Wang et al., 2022)](../2022/2022_Wang_EndoNeRF.md) · [Deform3DGS (Yang et al., 2024)](../2024/2024_Yang_Deform3DGS.md) | 응용: 수술 내시경 변형 장면 재구성 |
| [DentalSplat (2025)](../2025/2025_DentalSplat.md) · [DentalGS (2026)](../2026/2026_DentalGS.md) | 응용: 치과 도메인 가우시안 스플래팅. 이 리뷰에서 내용은 확인하지 않았으므로 해당 리뷰 참고 |
