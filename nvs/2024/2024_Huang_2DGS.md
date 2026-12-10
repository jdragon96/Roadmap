# [2DGS] 2D Gaussian Splatting for Geometrically Accurate Radiance Fields

> **한 줄 요약**: 3DGS의 3D Gaussian "덩어리"를 표면에 붙는 2D 원판(surfel)으로 납작하게 만들고, ray-splat 교차로 원근이 정확한 splatting을 하며 depth distortion·normal consistency 정규화를 더해서, DTU 평균 Chamfer distance를 3DGS 1.96 → 0.80으로 줄였다(Table 1). NeRF·SDF 계열보다 약 100배 빠르고, 새 시점 렌더링 품질은 3DGS와 비슷하게 유지한다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Binbin Huang 외 4명 (Zehao Yu, Anpei Chen, Andreas Geiger, Shenghua Gao) · ShanghaiTech University, University of Tübingen / Tübingen AI Center |
| 학회/저널 · 연도 | SIGGRAPH 2024 Conference Papers (2024-07-27 ~ 08-01, Denver), DOI 10.1145/3641519.3657428. arXiv v1 2024-03-26, v3 2025-02-22(식 7 수정) |
| 링크 | [Paper (ACM DOI)](https://doi.org/10.1145/3641519.3657428) · [arXiv](https://arxiv.org/abs/2403.17888) · [arXiv HTML v3](https://arxiv.org/html/2403.17888v3) · [Project](https://surfsplatting.github.io/) · [Code](https://github.com/hbb1/2d-gaussian-splatting) · [CUDA rasterizer](https://github.com/hbb1/diff-surfel-rasterization) · [Data: DTU + COLMAP (Google Drive)](https://drive.google.com/drive/folders/1SJFgt8qhQomHX55Q4xSvYE2C6-8tFll9) |
| 태스크 | 다시점 RGB(카메라 포즈 기지) → scene별 최적화로 radiance field + 정확한 표면(mesh) 복원, 실시간 새 시점 렌더링 |
| 대상 장면 | 물체 중심 장면(DTU), 대규모 실내외 장면(Tanks and Temples), unbounded 실내외 장면(Mip-NeRF 360), 합성 물체(NeRF Synthetic) |
| 데이터 | DTU 15 scene(49 또는 69장, 1600×1200 → 800×600으로 축소, COLMAP sparse point로 초기화) · Tanks and Temples 6 scene · Mip-NeRF 360 9 scene · NeRF Synthetic 8 scene. 모두 공개 벤치마크 |
| 핵심 지표 | 기하: DTU Chamfer distance 0.80 (3DGS 1.96, SuGaR 1.33, NeuS 0.84) · TnT F1 0.32 (3DGS 0.09, Neuralangelo 0.50). 외관: Mip-NeRF 360 평균 PSNR 27.03 / SSIM 0.805 / LPIPS 0.223 (3DGS 27.20 / 0.815 / 0.214). 속도: DTU 1 scene 10.9분(30k iter), 15k iter는 5.5분, 모델 52 MB |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#novel-view-synthesis` `#gaussian-splatting` `#surfel` `#surface-reconstruction` `#mesh-extraction` `#TSDF` `#DTU` `#chamfer-distance` `#SIGGRAPH2024`

---

## 1. 3줄 요약

1. **문제** — 3DGS는 새 시점 렌더링은 빠르고 좋지만, 부피를 가진 3D Gaussian이 보는 방향마다 다른 평면에서 평가되어(multi-view inconsistent) depth가 시점마다 달라지고, 법선(normal)도 정의되지 않아 표면·mesh가 노이즈투성이다(DTU Chamfer 1.96).
2. **방법** — 장면을 "방향을 가진 2D Gaussian 원판(surfel)" 집합으로 표현한다. 원판은 법선이 자연스럽게 정의되고, 픽셀 광선과 원판의 **정확한 교차점**(ray-splat intersection)에서 값을 평가해 어느 시점에서 봐도 같은 depth를 준다. 여기에 depth distortion(광선 위 원판들을 한곳에 모음)과 normal consistency(원판 법선 = depth gradient 법선)를 더하고, 학습 후 depth map을 TSDF로 합쳐 mesh를 뽑는다.
3. **결과** — DTU Chamfer 0.80으로 비교한 모든 방법(암묵적 SDF 포함) 중 최저, 학습 시간은 SDF 계열(12시간 이상)의 약 1/100(10.9분). Mip-NeRF 360 PSNR은 3DGS보다 0.17 dB 낮은 수준(27.03 vs 27.20)으로 렌더링 품질 손실이 작다.

## 2. 그림으로 보는 논문

> arXiv HTML v3의 figure anchor와 arXiv PDF 페이지(`#page=N`)로 링크했다. Figure·Table 번호는 PDF와 HTML이 같다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 포즈가 있는 다시점 RGB<br/>+ COLMAP sparse point cloud"] --> B["2D Gaussian surfel 초기화<br/>중심 p_k, 접선 t_u·t_v, 스케일 s_u·s_v<br/>opacity, SH 색"]
    B --> C["Ray-splat 교차<br/>픽셀 광선 = x-평면 ∩ y-평면<br/>(WH)^T로 uv 좌표계에 변환, 역행렬 없음"]
    C --> D["Object-space low-pass filter<br/>옆에서 본 원판이 선으로 퇴화하는 경우 보정<br/>sigma = sqrt2/2"]
    D --> E["Tile 기반 정렬 + 앞→뒤 alpha blending<br/>RGB, depth, normal, distortion map 렌더"]
    E --> F["손실: L_c(L1 + D-SSIM)<br/>+ alpha x depth distortion<br/>+ beta x normal consistency"]
    F --> G["3DGS식 adaptive densification<br/>gradient 임계 0.0002, opacity 0.05 미만 제거"]
    G --> B
    E --> H["학습 후: 학습 시점 median depth 렌더"]
    H --> I["TSDF fusion (Open3D)<br/>voxel 0.004, truncation 0.02"]
    I --> J["출력: triangle mesh<br/>+ 실시간 렌더 가능한 surfel 장면"]
```

손실 가중치: bounded 장면 alpha = 1000, unbounded 장면 alpha = 100, beta = 0.05 (식 16). 학습은 RTX 3090 1장.

### 2.2 핵심 Figure 해설

#### Fig. 2 — 3DGS vs 2DGS 평가 평면 비교 ([원문 보기](https://arxiv.org/html/2403.17888v3#S1.F2), [PDF p.2](https://arxiv.org/pdf/2403.17888v3#page=2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 같은 primitive를 두 시점에서 볼 때 값이 평가되는 위치 | (a) 3DGS: 시점마다 광선과 만나는 "교차 평면"이 달라진다. (b) 2DGS: 항상 원판 자체 위의 같은 점에서 평가 | 3DGS의 depth가 시점마다 흔들리는 근본 원인이 여기 있다. 2DGS는 표현 자체가 "표면"이라 다시점 일관 depth를 준다 |

#### Fig. 3 — 2D Gaussian splat 정의 ([원문 보기](https://arxiv.org/html/2403.17888v3#S4.F3), [PDF p.4](https://arxiv.org/pdf/2403.17888v3#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 원판의 매개변수(중심 p_k, 접선 t_u·t_v, 스케일 s_u·s_v)와 화면 투영 | 타원 원판이 ray-splat 교차로 샘플링되고 이미지 공간에서 alpha blending된다 | 법선 t_w = t_u × t_v가 **매개변수에서 바로** 나온다. 3DGS에 법선을 별도 속성으로 붙이는 방법들과 다른 점 |

#### Fig. 1 — 결과 개요 ([원문 보기](https://arxiv.org/html/2403.17888v3#S0.F1), [PDF p.1](https://arxiv.org/pdf/2403.17888v3#page=1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 최적화된 2D 원판, (b) 새 시점 RGB·normal·depth, (c) 추출 mesh | 왼쪽에서 오른쪽으로 표현 → 렌더 → mesh | 원판이 표면에 딱 붙어 있어 렌더된 normal map이 깨끗하고 그대로 mesh 품질로 이어진다 |

#### Fig. 4 — Mip-NeRF 360 정성 비교 ([원문 보기](https://arxiv.org/html/2403.17888v3#S4.F4), [PDF p.6](https://arxiv.org/pdf/2403.17888v3#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 테스트 시점에서 3DGS, SuGaR, 2DGS의 렌더링·normal·mesh | 같은 장면을 방법별로 나란히 비교 | 2DGS가 날카로운 모서리와 세부 구조를 가장 잘 잡는다. 렌더 RGB는 3DGS와 육안 차이가 작다 |

#### Fig. 5 — DTU 정성 비교 ([원문 보기](https://arxiv.org/html/2403.17888v3#S6.F5), [PDF p.7](https://arxiv.org/pdf/2403.17888v3#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| DTU 물체 mesh: 3DGS, SuGaR, 2DGS 비교 | 3DGS(TSDF)는 표면에 구멍·노이즈, SuGaR는 울퉁불퉁, 2DGS는 매끈하고 세부가 살아 있음 | 표 1의 Chamfer 차이(1.96 / 1.33 / 0.80)가 눈으로도 보인다 |

#### Fig. 6 — 정규화 ablation ([원문 보기](https://arxiv.org/html/2403.17888v3#S6.F6), [PDF p.7](https://arxiv.org/pdf/2403.17888v3#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 입력 이미지, normal consistency 없음, depth distortion 없음, 전체 모델의 surface normal | 왼쪽에서 오른쪽 | normal consistency가 없으면 방향이 엉망(노이즈 normal), depth distortion이 없으면 normal이 뭉개진다. 둘 다 있어야 평평한 면과 날카로운 모서리가 동시에 산다 |

#### Fig. 7·8 — 원근 정확성과 depth 품질 (부록, [Fig. 7 원문](https://arxiv.org/html/2403.17888v3#A1.F7), [Fig. 8 원문](https://arxiv.org/html/2403.17888v3#A2.F8), [PDF p.10–11](https://arxiv.org/pdf/2403.17888v3#page=10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 7: 평면을 2D Gaussian으로 타일링했을 때 affine 근사(3DGS 방식)의 원근 왜곡. Fig. 8: MipNeRF360·3DGS·2DGS의 depth map과 depth gradient 법선 | Fig. 8 depth 렌더 SSIM: MipNeRF360 0.813, 3DGS 0.834, 2DGS 0.845 | 3DGS depth는 depth gradient로 법선을 구하면 노이즈가 심하다. 2DGS depth는 렌더 normal과 일치해 TSDF fusion이 잘 된다 |

#### Fig. 12 — 한계 사례 ([원문 보기](https://arxiv.org/html/2403.17888v3#A4.F12), [PDF p.13](https://arxiv.org/pdf/2403.17888v3#page=13))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (A) 유리 같은 반투명 표면, (B) 빛이 강한(밝은 하이라이트) 영역 | 복원 mesh에서 유리가 제대로 안 나오고, 하이라이트 영역에 구멍이 뚫림 | **젖은 치아·타액의 specular 하이라이트**에 그대로 해당하는 실패 유형이다(6절 참고) |

**실패 사례**: (1) 반투명 표면(유리)은 "불투명 표면" 가정과 depth map 기반 meshing 때문에 복원이 안 된다(Fig. 12A). (2) 빛이 강한 영역에 구멍이 생긴다(Fig. 12B). (3) densification이 텍스처가 풍부한 곳을 선호해 텍스처는 단순하지만 기하가 복잡한 부분이 덜 정확하다(7절 Limitations). (4) 정규화 때문에 영상 품질과 기하 사이에 trade-off가 있고 일부 영역이 과하게 매끈해진다(over-smoothing). (5) TnT에서는 Neuralangelo(0.50)·NeuS(0.38)보다 F1이 낮다(0.32, Table 2).

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

DTU 15 scene 평균 Chamfer distance (Table 1, **낮을수록 좋음**):

```mermaid
xychart-beta
    title "Table 1 DTU mean Chamfer distance (lower is better)"
    x-axis ["NeRF", "VolSDF", "NeuS", "3DGS", "SuGaR", "2DGS-15k", "2DGS-30k"]
    y-axis "Chamfer distance" 0 --> 2.2
    bar [1.49, 0.86, 0.84, 1.96, 1.33, 0.83, 0.80]
```

DTU 1 scene 학습 시간, 분 (Table 1·3, NeRF·VolSDF·NeuS는 "12시간 이상"이라 차트에서 제외):

```mermaid
xychart-beta
    title "Table 3 DTU reconstruction time (minutes, lower is better)"
    x-axis ["3DGS", "SuGaR (~1h)", "2DGS-15k", "2DGS-30k"]
    y-axis "minutes" 0 --> 65
    bar [11.2, 60, 5.5, 10.9]
```

Tanks and Temples 평균 F1 (Table 2, 높을수록 좋음):

```mermaid
xychart-beta
    title "Table 2 Tanks and Temples mean F1 (higher is better)"
    x-axis ["NeuS", "Geo-Neus", "Neuralangelo", "SuGaR", "3DGS", "2DGS"]
    y-axis "F1" 0 --> 0.6
    bar [0.38, 0.35, 0.50, 0.19, 0.09, 0.32]
```

Mip-NeRF 360 9 scene 평균 PSNR (Table 9):

```mermaid
xychart-beta
    title "Table 9 Mip-NeRF 360 mean PSNR (dB)"
    x-axis ["SuGaR", "3DGS", "2DGS"]
    y-axis "PSNR (dB)" 24 --> 28
    bar [25.82, 27.20, 27.03]
```

### 3.2 핵심 수치 표

Chamfer distance는 DTU 공식 평가 방식으로 계산(논문 본문에 단위 표기는 없음, DTU 평가 관례는 mm). TnT는 F1 score. "Time"은 1 scene 복원 시간.

Table 1·3 — DTU (geometry + 효율):

| 방법 | 유형 | Chamfer ↓ | PSNR(학습 시점) ↑ | 시간 ↓ | 저장 용량 ↓ |
| --- | --- | --- | --- | --- | --- |
| NeRF | implicit | 1.49 | 원문 미확인(표에 없음) | > 12 h | 원문 미확인 |
| VolSDF | implicit (SDF) | 0.86 | — | > 12 h | — |
| NeuS | implicit (SDF) | 0.84 | — | > 12 h | — |
| 3DGS | explicit | 1.96 | **35.76** | 11.2 m | 113 MB |
| SuGaR | explicit | 1.33 | 34.57 | ~1 h | 1247 MB |
| 2DGS-15k | explicit | 0.83 | 33.42 | **5.5 m** | **52 MB** |
| **2DGS-30k** | explicit | **0.80** | 34.52 | 10.9 m | **52 MB** |

Table 2 — Tanks and Temples F1 (scene별): Barn 0.41, Caterpillar 0.23, Courthouse 0.16, Ignatius 0.51, Meetingroom 0.17, Truck 0.45 → 평균 **0.32**. 비교: NeuS 0.38, Geo-Neus 0.35, Neuralangelo 0.50 (셋 다 > 24 h), SuGaR 0.19 (> 1 h), 3DGS 0.09 (14.3 m). 2DGS 시간 15.5 m.

Table 4 — Mip-NeRF 360 (outdoor / indoor, 30k iter):

| 방법 | Outdoor PSNR ↑ | Outdoor SSIM ↑ | Outdoor LPIPS ↓ | Indoor PSNR ↑ | Indoor SSIM ↑ | Indoor LPIPS ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| NeRF | 21.46 | 0.458 | 0.515 | 26.84 | 0.790 | 0.370 |
| Instant NGP | 22.90 | 0.566 | 0.371 | 29.15 | 0.880 | 0.216 |
| MipNeRF360 | 24.47 | 0.691 | 0.283 | **31.72** | 0.917 | **0.180** |
| SuGaR | 22.93 | 0.629 | 0.356 | 29.43 | 0.906 | 0.225 |
| 3DGS | **24.64** | **0.731** | **0.234** | 30.41 | **0.920** | 0.189 |
| **2DGS** | 24.34 | 0.717 | 0.246 | 30.40 | 0.916 | 0.195 |

(표에는 Deep Blending, MERF, BakedSDF, Mobile-NeRF도 있다. 9 scene 평균은 Table 9: 2DGS 27.03 / 0.805 / 0.223, 3DGS 27.20 / 0.815 / 0.214, SuGaR 25.82 / 0.752 / 0.298.)

부록 — NeRF Synthetic 평균 PSNR(정규화 없이, Table 7): 2DGS 33.07, 3DGS 33.32, Mip-NeRF 33.09. TnT 평균 PSNR(Table 8): 2DGS 25.56, 3DGS 25.33, SuGaR 24.16.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 5 (DTU, 15k iter, Accuracy / Completion / Average, 모두 낮을수록 좋음):

| 제거·변경한 구성요소 | 성능 변화 (Acc / Comp / Avg) | 해석 |
| --- | --- | --- |
| E. 전체 모델 | 0.79 / 0.86 / **0.83** | 기준 |
| A. normal consistency 제거 | 1.35 / 1.13 / 1.24 | **가장 큰 하락**. 원판 방향이 틀어져 표면 노이즈 증가(Fig. 6A) |
| B. depth distortion 제거 | 0.89 / 0.87 / 0.88 | 원판이 광선 위에 퍼져 표면이 흐릿해짐(Fig. 6B) |
| C. median 대신 expected(mean) depth로 TSDF | 0.88 / 1.01 / 0.94 | mean depth는 이상치에 민감 |
| D. TSDF 대신 Screened Poisson(SPSR, 원판 중심+법선 입력) | 1.25 / 0.89 / 1.07 | SPSR은 opacity·원판 크기를 못 쓴다 |

Table 6 (부록 C, DTU 30k iter, Average Chamfer): SuGaR 1.33 → SuGaR + TSDF 2.18(악화) · 3DGS + SPSR 1.65 · 3DGS + TSDF(mean) 1.96 · 2DGS + SPSR 1.07 · 2DGS(affine 근사 래스터라이저) + TSDF(mean) 1.08 · 2DGS(제안 래스터라이저) + TSDF(mean) 0.88 · **2DGS(제안 래스터라이저) + TSDF(median) 0.80**. 즉 "2D 원판 표현"만으로도 큰 개선(1.96 → 1.08)이 있고, ray-splat 교차(1.08 → 0.88)와 median depth(0.88 → 0.80)가 단계적으로 더해진다.

## 4. 방법 핵심

- **입력/출력**: 포즈가 있는 다시점 RGB + COLMAP sparse point cloud → scene별로 최적화된 2D Gaussian surfel 집합. 여기서 RGB·depth·normal을 실시간 렌더하고, TSDF fusion으로 triangle mesh를 뽑는다. Feed-forward 모델이 아니라 **scene마다 최적화**한다.
- **백본**: 신경망 없음. 3DGS 코드베이스 위에 custom CUDA 래스터라이저(diff-surfel-rasterization)를 얹었다.
- **핵심 아이디어**:
  1. 2D 원판 primitive: 스케일 행렬의 세 번째 성분을 0으로 둔 "납작한" Gaussian. 법선이 매개변수로 정의된다.
  2. Ray-splat 교차: 픽셀 광선을 두 평면(x-평면, y-평면)의 교선으로 보고 원판의 uv 좌표계로 옮겨 교점을 닫힌 형태(식 10)로 구한다. 행렬 역변환이 필요 없어 수치적으로 안정하고 원근이 정확하다. 원판을 옆에서 볼 때를 위해 화면 공간 low-pass filter(식 11)를 하한으로 둔다.
  3. 정규화 두 개: depth distortion(식 13, 교차 depth를 직접 미분해 원판을 한 곳으로 모음)과 normal consistency(식 14, 원판 법선과 median depth의 finite-difference 법선 정렬).
- **손실 함수**: L = L_c(L1 + D-SSIM) + alpha·L_d + beta·L_n. alpha = 1000(bounded) / 100(unbounded), beta = 0.05.
- **학습 설정**: RTX 3090 1장, 30k iteration(15k 버전도 보고). densification gradient 임계 0.0002, 3000 step마다 opacity 0.05 미만 제거. mesh는 Open3D TSDF, voxel 0.004, truncation 0.02. DTU 이미지는 800×600으로 축소. 추론(렌더)은 실시간이라고 서술하나 FPS 수치는 **원문 미확인**(표에 없음).
- **코드 업데이트(README 기준, 논문 이후)**: unbounded mesh 추출(공간 수축 + adaptive TSDF truncation), CUDA 연산 융합으로 학습 30~40% 가속. 이 수치들은 논문이 아니라 README의 주장이다.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 표현을 바꾼 것만으로 다시점 일관 depth와 법선을 얻는다. 개념이 단순하고 3DGS 파이프라인에 그대로 얹을 수 있음 | scene별 최적화라 새 장면마다 수 분~십여 분 학습이 필요하고, 포즈와 다시점(DTU는 49~69장) 입력이 전제다. sparse view 설정은 다루지 않는다 |
| DTU에서 SDF 계열보다 Chamfer가 낮으면서 약 100배 빠름(10.9분 vs 12시간 이상) | TnT 대규모 장면에서는 Neuralangelo·NeuS보다 F1이 낮다 |
| 렌더링 품질 손실이 작다(Mip-NeRF 360 PSNR -0.17 dB) | 반투명·강한 하이라이트 영역에 실패(Fig. 12). 불투명 표면 가정 |
| 모델 크기 52 MB로 3DGS(113 MB)·SuGaR(1247 MB)보다 작다 | 정규화의 영상-기하 trade-off, over-smoothing 가능성 |
| 공식 코드, 데이터 전처리, 뷰어, gsplat 통합 등 생태계가 넓다 | 공식 코드는 Inria Gaussian-Splatting License(비상업 연구용)라 제품에는 그대로 못 쓴다 |

**재현성**: 코드 ☑ (공식 repo, Gaussian-Splatting License: Inria·MPII 소유, **비상업적 연구·평가 목적만 허용**) · 가중치: 해당 없음(scene별 최적화, 사전학습 모델 없음) · 데이터 ☑ (DTU·TnT·Mip-NeRF 360 공개 벤치마크, 전처리된 DTU + COLMAP을 저자가 Google Drive로 배포). 상업적으로 쓸 수 있는 대안 구현: [gsplat](https://github.com/nerfstudio-project/gsplat) (Apache-2.0)이 `rasterization_2dgs`를 제공한다. 다만 gsplat 구현이 논문 수치를 그대로 재현하는지는 이 리뷰에서 확인하지 않았다.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **IOS mesh와 직접 비교 가능한 mesh 출력.** 2DGS는 NVS 방법 중 "기하 정확도"를 1순위로 둔 방법이고 결과가 triangle mesh로 나온다. 로봇 장착 카메라(또는 구강 내 카메라)로 찍은 치아 영상으로 2DGS mesh를 만들고, 같은 환자의 IOS mesh와 ICP 정합 후 Chamfer distance·표면 거리(mm)를 재면 "카메라 기반 복원이 IOS 대비 몇 mm 오차인가"를 정량화할 수 있다. DTU와 같은 평가 틀(accuracy / completion / Chamfer)을 그대로 쓸 수 있다.
  - **로봇 포즈를 그대로 카메라 포즈로.** 2DGS는 포즈를 입력으로 받는다. 치아처럼 텍스처가 적은 표면에서는 COLMAP이 실패하기 쉬우므로, hand-eye calibration된 로봇 기구학 포즈를 바로 넣는 쪽이 현실적이다. 우리가 VLA 학습용으로 모으는 로봇 데이터(관절 상태 + 손목 카메라 영상)가 바로 이 형식이다.
  - **depth·normal map 렌더.** mesh 외에도 임의 시점의 다시점 일관 depth/normal을 렌더할 수 있어, 접근 경로 계획이나 공구-치면 거리 추정의 보조 입력으로 쓸 수 있다.
  - 상용 가능성을 고려하면 처음부터 **gsplat(Apache-2.0)의 2DGS 구현**으로 실험하는 것이 라이선스 리스크가 적다.
- **주의할 점**:
  - **젖은 법랑질의 specular 하이라이트·타액·반투명 법랑질 가장자리**는 논문이 직접 밝힌 실패 유형(Fig. 12: 반투명 표면, 강한 빛 영역의 구멍)과 정확히 겹친다. 편광 필터, 노출 제어, 하이라이트 마스킹 같은 촬영 쪽 대책이 먼저 필요할 수 있다.
  - densification이 **텍스처가 풍부한 영역을 선호**한다(Limitations). 균일한 흰 치면, 금속 보철은 텍스처가 빈약해 기하가 덜 정확할 수 있다.
  - 논문 설정은 물체당 49~69장의 **조밀한 다시점**이다. 구강 내는 시야가 좁고 가려짐이 많아 sparse view에 가깝다. 시점이 부족한 부분은 구멍 또는 잘못된 표면으로 나온다. 몇 장 이상이어야 하는지는 우리 데이터로 직접 측정해야 한다.
  - TSDF voxel 0.004, truncation 0.02는 **정규화된 장면 단위**다. 치아 스케일(mm 이하 정밀도)에 맞게 다시 정해야 하고, 실제 mm 스케일은 로봇 포즈(미터 단위)를 쓸 때만 보장된다.
  - 촬영 중 혀·볼·환자 움직임이 있으면 정적 장면 가정이 깨진다. 이 경우는 EndoNeRF·Deform3DGS 같은 변형 장면 방법을 봐야 한다.
  - 공식 코드는 비상업 라이선스. 연구 검증용으로만 쓰고, 제품 경로에서는 gsplat 등 허용 라이선스 구현으로 옮긴다.
- **다음 액션**:
  - [ ] 치아 모형(typodont)을 로봇 손목 카메라로 50장 내외 촬영 → 로봇 포즈로 gsplat 2DGS 학습 → 같은 모형의 IOS mesh와 ICP 정합 후 Chamfer·HD95(mm) 측정 — 담당자 미정 — 기한 미정
  - [ ] 같은 실험을 촬영 장수 10 / 20 / 50장으로 줄여 가며 mesh 오차 곡선 작성(sparse view 한계 확인) — 담당자 미정 — 기한 미정
  - [ ] 모형에 물을 뿌린 "젖은 표면" 조건과 편광 필터 유무로 하이라이트 구멍(Fig. 12B 유형) 발생 비교 — 담당자 미정 — 기한 미정
  - [ ] 공식 repo와 gsplat 구현의 DTU 1~2 scene Chamfer를 비교해 구현 차이 확인 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [3DGS (Kerbl et al., SIGGRAPH 2023)](../2023/2023_Kerbl_3DGS.md) | 선행 연구: 2DGS가 그대로 계승한 표현·래스터라이저·densification. 2DGS는 이것을 "납작하게" 만든 것 |
| [NeRF (Mildenhall et al., 2020)](../2020/2020_Mildenhall_NeRF.md) | 선행 연구 / 비교 대상(DTU Chamfer 1.49) |
| [Mip-NeRF (Barron et al., 2021)](../2021/2021_Barron_MipNeRF.md) | 선행 연구: depth distortion loss의 출처는 후속작 Mip-NeRF 360. Mip-NeRF 360 데이터셋에서 외관 비교 |
| [Instant-NGP (Müller et al., 2022)](../2022/2022_Muller_InstantNGP.md) | 비교 대상(Mip-NeRF 360 표 4) |
| [Zip-NeRF (Barron et al., 2023)](../2023/2023_Barron_ZipNeRF.md) | 관련 연구: grid 기반 anti-aliased NeRF. CAT3D의 복원 단계 백엔드 |
| [Mip-Splatting (Yu et al., 2024)](../2024/2024_Yu_MipSplatting.md) | 동시기 연구: 같은 그룹(Zehao Yu, Andreas Geiger)의 3DGS anti-aliasing. 2DGS 본문이 인용 |
| [CAT3D (Gao et al., 2024)](./2024_Gao_CAT3D.md) | 대조: 조밀한 다시점이 없을 때 생성 모델로 시점을 "만들어서" 채우는 접근. 2DGS를 CAT3D의 복원 백엔드로 바꾸는 조합도 생각해 볼 수 있음(논문에는 없음) |
| [LVSM (Jin et al., 2025)](../2025/2025_Jin_LVSM.md) | 대조: 3D 표현 없이 이미지를 바로 생성. 2DGS와 정반대로 기하를 전혀 내놓지 않음 |
| [pixelSplat (Charatan et al., 2024)](./2024_Charatan_pixelSplat.md) · [MVSplat (Chen et al., 2024)](./2024_Chen_MVSplat.md) | 대조: scene별 최적화 없이 2장 입력에서 Gaussian을 feed-forward로 예측 |
| [AnySplat (2025)](../2025/2025_AnySplat.md) | 후속 흐름: 포즈 없는 다시점에서 feed-forward Gaussian 복원 |
| [LGTM (2026)](../2026/2026_LGTM.md) | 후속 흐름(관계는 해당 리뷰 참고) |
| [EndoNeRF (Wang et al., 2022)](../2022/2022_Wang_EndoNeRF.md) · [Deform3DGS (Yang et al., 2024)](./2024_Yang_Deform3DGS.md) | 의료 응용: 내시경 수술 장면의 변형 조직 복원. 정적 장면 가정을 푸는 방향 |
| [DentalSplat (2025)](../2025/2025_DentalSplat.md) · [DentalGS (2026)](../2026/2026_DentalGS.md) | 치과 응용: 구강 사진 기반 Gaussian splatting 복원. 2DGS 계열 surfel을 쓰는지는 해당 리뷰 참고 |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../../ios/2022/2022_BenHamadou_Teeth3DS.md) | 비교 기준 데이터: IOS 치아 mesh. 2DGS mesh를 IOS mesh와 비교할 때의 기준 형식 |
