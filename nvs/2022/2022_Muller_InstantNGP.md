# [Instant-NGP] Instant Neural Graphics Primitives with a Multiresolution Hash Encoding

> **한 줄 요약**: NeRF·SDF 같은 신경 그래픽스 프리미티브의 입력 좌표를 "다해상도 해시 테이블에 저장된 학습 가능한 feature"로 인코딩해서 MLP를 아주 작게 줄이고, 전부 fully-fused CUDA로 구현해 NeRF 학습을 수 시간에서 **수 초~수 분**으로 줄였다. NeRF-Synthetic에서 5분 학습으로 평균 PSNR 33.18 dB(수 시간 학습하는 mip-NeRF 33.09 dB와 동급, Table 2).

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Thomas Müller 외 3명 (Alex Evans, Christoph Schied, Alexander Keller) · NVIDIA (Zürich, London, Seattle, Berlin) |
| 학회/저널 · 연도 | ACM Transactions on Graphics 41(4), Article 102 (July 2022), 15 pages · SIGGRAPH 2022 · DOI [10.1145/3528223.3530127](https://doi.org/10.1145/3528223.3530127). arXiv v1 2022-01-16, v2 2022-05-04 |
| 링크 | [Paper (DOI)](https://doi.org/10.1145/3528223.3530127) · [arXiv](https://arxiv.org/abs/2201.05989) · [arXiv HTML](https://arxiv.org/html/2201.05989v2) · [Project](https://nvlabs.github.io/instant-ngp) · [Code: instant-ngp](https://github.com/NVlabs/instant-ngp) (NVIDIA Source Code License, **비상업 전용**) · [Code: tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn) (해시 인코딩·fully-fused MLP 구현, 현재 저장소 기준 BSD 3-Clause 형식) · Data: NeRF-Synthetic(공개, 기존 데이터셋) |
| 태스크 | 범용 입력 인코딩. 4개 태스크로 검증: Gigapixel image 근사, neural SDF, neural radiance caching(NRC), **NeRF(novel view synthesis)** |
| 대상 구조 | NVS 관점에서는 정적 장면. 정량 평가는 NeRF-Synthetic의 bounded 합성 객체 8개(Mic, Ficus, Chair, Hotdog, Materials, Drums, Ship, Lego). 정성 예시로 모듈러 신시사이저, 대형 360° 자연 장면, 공장 로봇 데이터셋(Fig. 12), 볼류메트릭 구름(Fig. 13) |
| 데이터 | NeRF-Synthetic 8장면(PSNR만, Table 2). Mip-NeRF 360 · Tanks&Temples · Deep Blending 정량 결과는 **이 논문에 없음**(3DGS 논문 Table 1이 INGP-Base/Big로 대신 측정, 아래 3.2 참고) |
| 핵심 지표 | NeRF-Synthetic 평균 PSNR: 15초 31.41 · 1분 32.64 · 5분 33.18 dB (Table 2). SSIM·LPIPS는 **미보고**. 학습 ~6 ms/step (RTX 3090, 5분에 약 50k step). 렌더: HD에서 합성·실제 장면 60 FPS라고 서술(Sec. 5.4), 대형 360° 장면 인터랙티브 세션 10 FPS(Fig. 12). 메모리: 인코딩 파라미터 상한 T·16·2 (T = 2^14~2^24) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#NeRF` `#novel-view-synthesis` `#hash-encoding` `#multiresolution-grid` `#tiny-cuda-nn` `#fast-training` `#occupancy-grid` `#NVIDIA`

---

## 1. 3줄 요약

1. **문제** — NeRF는 큰 MLP(8층 × 256)를 광선 위 수많은 샘플마다 평가해야 해서 학습이 수 시간~수일 걸린다. Dense grid 같은 parametric encoding은 빠르지만 빈 공간에도 메모리를 O(N³)로 쓰고, octree·sparse grid는 학습 중 구조 갱신(pruning·splitting)이 필요해 복잡하고 GPU에서 분기·포인터 추적이 비싸다.
2. **방법** — 좌표 x를 L = 16개 해상도의 격자에 놓고, 각 격자 꼭짓점을 **충돌 처리 없는 공간 해시**로 크기 T의 feature 테이블에 매핑한 뒤 선형 보간·concat해서 작은 MLP에 넣는다. 해시 충돌은 "중요한 샘플의 gradient가 평균에서 이긴다"는 성질과 다해상도 구조, 뒤의 MLP가 알아서 해소한다. 전 과정을 fully-fused CUDA로 구현.
3. **결과** — NeRF-Synthetic에서 15초 학습으로 NeRF(수 시간, 31.01 dB)를 넘는 31.41 dB, 5분에 33.18 dB(Table 2). 같은 구현에서 해시 대신 frequency encoding을 쓰면 5분 30.06 dB에 그쳐, **해시 인코딩 + 작은 MLP 덕분에 20–60배** 빨라졌다고 분석한다.

## 2. 그림으로 보는 논문

> arXiv HTML(v2)의 figure anchor(`#S2.F3` 등)와 arXiv PDF 페이지(`#page=N`)를 같이 걸었다. 그림 번호는 원문 그대로다.

### 2.1 전체 파이프라인 (다시 그리기)

NeRF 태스크 기준(Sec. 3, Sec. 5.4, Appendix E):

```mermaid
flowchart LR
    I["입력: 포즈가 있는 2D RGB 이미지"] --> R["광선 샘플링<br/>occupancy grid로 빈 공간 skip<br/>큰 장면은 exponential stepping"]
    R --> X["샘플 좌표 x<br/>unit cube로 선형 매핑"]
    X --> H["다해상도 해시 인코딩<br/>L=16 레벨, N_min=16 ~ N_max<br/>레벨별 테이블 크기 T, feature F=2"]
    H --> HL["레벨마다: 주변 voxel 꼭짓점 해시<br/>→ feature lookup → d-linear 보간"]
    HL --> C["16레벨 concat → 32차원"]
    C --> DM["Density MLP<br/>hidden 1층 × 64<br/>출력 16개, 첫 값 = log density"]
    V["시선 방향"] --> SH["Spherical harmonics<br/>16계수, degree 4까지"]
    DM --> CM["Color MLP<br/>hidden 2층 × 64 → RGB"]
    SH --> CM
    CM --> VR["Volume rendering<br/>투과율 1e-4 미만이면 조기 종료"]
    VR --> L["L2 loss vs 픽셀"]
    L -->|"Adam, eps=1e-15<br/>MLP와 해시 테이블 동시 갱신"| H
```

해시 함수는 h(x) = (x₁π₁ ⊕ x₂π₂ ⊕ x₃π₃) mod T, π₁ = 1, π₂ = 2 654 435 761, π₃ = 805 459 861 (식 4). 거친 레벨은 (N_l+1)^d ≤ T 이라 1:1 매핑(충돌 없음), 고운 레벨만 해시 충돌이 생긴다.

### 2.2 핵심 Figure 해설

#### Fig. 3 — 다해상도 해시 인코딩 (2D 예시) ([HTML](https://arxiv.org/html/2201.05989v2#S2.F3) · [PDF p.4](https://arxiv.org/pdf/2201.05989v2#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 입력 좌표 하나가 인코딩되는 5단계: (1) 레벨별 voxel 꼭짓점 해싱 (2) feature lookup (3) 선형 보간 (4) concat(+보조 입력 ξ) (5) MLP | 빨강·파랑이 서로 다른 해상도 레벨 l=0, l=1. 꼭짓점 숫자는 해시 테이블 인덱스. 역전파는 (5)→(1) 방향으로 lookup한 feature에만 쌓인다 | 샘플 하나당 레벨마다 2^d개 entry만 갱신되므로 파라미터는 많아도 연산·메모리 접근은 적다. 구조 갱신(pruning 등)이 **전혀 없다** |

#### Fig. 2 — 인코딩별 품질·시간·파라미터 비교 ([HTML](https://arxiv.org/html/2201.05989v2#S1.F2) · [PDF p.3](https://arxiv.org/pdf/2201.05989v2#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 같은 NeRF 구현에서 인코딩만 바꿔 11,000 step 학습: (a) 인코딩 없음 (b) frequency (c) dense grid 단일 해상도 (d) dense grid 다해상도 (e) 해시 T=2^14 (f) 해시 T=2^19 | 각 이미지 아래 "MLP 파라미터 + 인코딩 파라미터", 학습 시간(mm:ss), PSNR | (e)는 (b)와 비슷한 총 파라미터로 **8배 이상 빠르고**, (f)는 시간 거의 그대로 PSNR 24.58로 최고. dense grid(c)는 128³ 셀 중 2.57%만 표면에 닿는데도 33.6M 파라미터를 쓴다 |

#### Fig. 4 — 해시 테이블 크기 T의 속도–품질 trade-off ([HTML](https://arxiv.org/html/2201.05989v2#S3.F4) · [PDF p.5](https://arxiv.org/pdf/2201.05989v2#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Gigapixel / SDF / NeRF(Lego, Ship)에서 T를 바꿔 가며 학습 시간 대비 test error 곡선 | x축 학습 시간(초), y축 PSNR(또는 MAPE). 곡선 끝점이 T별 최종 상태 | T를 키우면 품질은 오르지만 **T > 2^19에서 성능 절벽**: RTX 3090의 6 MB L2 cache를 넘기 때문(Sec. 4). "T 하나로 메모리·속도·품질을 조절"하는 것이 이 방법의 사용법이다 |

#### Fig. 5 / Fig. 10 — 레벨 수 L·feature 차원 F, MLP 크기 ([Fig. 5](https://arxiv.org/html/2201.05989v2#S3.F5) · [Fig. 10](https://arxiv.org/html/2201.05989v2#S5.F10) · [PDF p.5, p.9](https://arxiv.org/pdf/2201.05989v2#page=9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 5: 파라미터 수를 고정하고 (L, F) 조합 sweep. Fig. 10: Lego에서 color MLP 층 수·폭 sweep | 좌상단(빠르고 정확)에 가까울수록 좋음 | (F=2, L=16)이 모든 태스크에서 Pareto 최적 근처 → 기본값. MLP는 color 2층·density 1층, 폭 64면 충분. F=1은 RTX 3090에서 half-precision atomic 때문에 느리다 |

#### Fig. 11 — MLP vs 선형 변환 ([HTML](https://arxiv.org/html/2201.05989v2#S5.F11) · [PDF p.9](https://arxiv.org/pdf/2201.05989v2#page=9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 인코딩 출력을 MLP 대신 선형층 하나로 디코딩(Plenoxels·DVGO와 비슷한 발상)했을 때 1분 학습 결과 | Reference와 비교해 반사(specular)와 배경 노이즈를 본다 | MLP가 specular 디테일과 **해시 충돌 노이즈 해소**를 담당한다. MLP 비용은 선형층 대비 15%만 더 든다 |

#### Fig. 12 — NeRF 정성 결과 ([HTML](https://arxiv.org/html/2201.05989v2#S5.F12) · [PDF p.10](https://arxiv.org/pdf/2201.05989v2#page=10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 모듈러 신시사이저(피사계 심도 효과 포함)와 대형 360° 자연 장면 | 왼쪽: 1080p에서 128 spp 누적에 5초(RTX 3090 1장). 오른쪽: 인터랙티브 세션 10 FPS | 렌더가 빨라서 다중 광선 brute-force로 anti-aliasing·motion blur·DoF까지 가능. 단 **대형 실제 장면 인터랙티브는 10 FPS 수준**이라 "실시간"은 장면 규모에 크게 좌우된다 |

#### Fig. 7 — SDF의 해시 충돌 미세구조 (실패 사례) ([HTML](https://arxiv.org/html/2201.05989v2#S5.F7) · [PDF p.8](https://arxiv.org/pdf/2201.05989v2#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Frequency / NGLOD / Hash로 SDF를 11,000 step 학습한 결과(파라미터 수, 시간, IoU) | 셰이딩이 법선 변화에 민감해 표면 오차가 강조된다 | IoU는 NGLOD와 비슷하지만(예: 0.9997 vs 0.9998) 표면에 **"grainy" 미세구조**가 보인다. 저자는 해시 충돌 탓으로 보고 학습을 오래 해도 사라지지 않는다고 명시(Sec. 6) |

**실패 사례**: (1) **view-dependent 반사가 강한 장면**(Materials)에서 mip-NeRF·NSVF보다 낮다: 5분 29.78 dB vs NSVF 32.68 dB, mip-NeRF 30.71 dB (Table 2). 저자는 속도를 위해 쓴 작은 MLP 탓으로 본다. (2) 해시 충돌로 인한 grainy 미세구조(Fig. 7, SDF에서 가장 뚜렷, 다른 프리미티브에도 약하게 존재). (3) MLP 없이 선형 디코딩하면 배경 노이즈(Fig. 11). (4) T > 2^19에서 GPU cache 초과로 성능 급락(Fig. 4) — 하드웨어 의존적.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

NeRF-Synthetic 8장면 평균 PSNR (Table 2). 경쟁 방법 값은 각 원 논문 수치를 옮긴 것이고 "~hours" 학습이다:

```mermaid
xychart-beta
    title "Table 2 NeRF-Synthetic 평균 PSNR (dB)"
    x-axis ["NeRF", "NSVF", "mip-NeRF", "Freq 5min", "Hash 15s", "Hash 1min", "Hash 5min"]
    y-axis "PSNR (dB)" 28 --> 34
    bar [31.005, 31.739, 33.090, 30.056, 31.407, 32.635, 33.176]
```

학습 시간에 따른 해시 버전의 수렴 (Table 2, 같은 모델을 1초~5분 학습):

```mermaid
xychart-beta
    title "Table 2 Hash 버전 학습 시간별 평균 PSNR (dB)"
    x-axis ["1 s", "5 s", "15 s", "1 min", "5 min"]
    y-axis "PSNR (dB)" 20 --> 34
    line [21.202, 29.261, 31.407, 32.635, 33.176]
```

속도–품질 trade-off: 인코딩만 바꾼 11,000 step 학습 시간 (Fig. 2, 초로 환산):

```mermaid
xychart-beta
    title "Fig. 2 인코딩별 학습 시간 (초, 11k step)"
    x-axis ["No enc", "Frequency", "Dense 1-res", "Dense multi", "Hash 2^14", "Hash 2^19"]
    y-axis "학습 시간 (s)" 0 --> 800
    bar [688, 765, 69, 86, 108, 107]
```

같은 실험의 PSNR (Fig. 2):

```mermaid
xychart-beta
    title "Fig. 2 인코딩별 PSNR (dB, 11k step)"
    x-axis ["No enc", "Frequency", "Dense 1-res", "Dense multi", "Hash 2^14", "Hash 2^19"]
    y-axis "PSNR (dB)" 15 --> 26
    bar [18.56, 22.90, 22.35, 23.62, 22.61, 24.58]
```

실제 장면 렌더 FPS는 이 논문에 표로 없다. 참고로 3DGS 논문(Kerbl et al. 2023, Table 1, A6000)이 측정한 Instant-NGP 렌더 속도는 Mip-NeRF 360에서 INGP-Base 11.7 FPS, INGP-Big 9.43 FPS이다([3DGS 리뷰](../2023/2023_Kerbl_3DGS.md) 참고).

### 3.2 핵심 수치 표

Table 2 — NeRF-Synthetic PSNR (dB). SSIM·LPIPS는 보고하지 않는다. 학습 GPU는 RTX 3090 1장:

| 방법 | Mic | Ficus | Chair | Hotdog | Materials | Drums | Ship | Lego | 평균 ↑ | 학습 시간 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hash (1 s) | 26.09 | 21.30 | 21.55 | 21.63 | 22.07 | 17.76 | 20.38 | 18.83 | 21.202 | 1초 |
| Hash (5 s) | 32.60 | 30.35 | 30.77 | 33.42 | 26.60 | 23.84 | 26.38 | 30.13 | 29.261 | 5초 |
| Hash (15 s) | 34.76 | 32.26 | 32.95 | 35.56 | 28.25 | 25.23 | 28.56 | 33.68 | 31.407 | 15초 |
| Hash (1 min) | 35.92 | 33.05 | 34.34 | 36.78 | 29.33 | 25.82 | 30.20 | 35.63 | 32.635 | 1분 |
| **Hash (5 min)** | 36.22 | **33.51** | 35.00 | 37.40 | 29.78 | **26.02** | **31.10** | **36.39** | **33.176** | 5분 |
| mip-NeRF | **36.51** | 33.29 | **35.14** | **37.48** | 30.71 | 25.48 | 30.41 | 35.70 | 33.090 | ~수 시간 |
| NSVF | 34.27 | 31.23 | 33.19 | 37.14 | **32.68** | 25.18 | 27.93 | 32.29 | 31.739 | ~수 시간 |
| NeRF | 32.91 | 30.13 | 33.00 | 36.18 | 29.62 | 25.01 | 28.65 | 32.54 | 31.005 | ~수 시간 |
| Frequency (5 min, 같은 구현) | 31.89 | 28.74 | 31.02 | 34.86 | 28.93 | 24.18 | 28.06 | 32.77 | 30.056 | 5분 |
| Frequency (1 min, 같은 구현) | 26.62 | 24.72 | 28.51 | 32.61 | 26.36 | 21.33 | 24.32 | 28.88 | 26.669 | 1분 |

기타 태스크 수치(참고):

| 태스크 | 결과 | 출처 |
| --- | --- | --- |
| Gigapixel (Tokyo) | ACORN 36.9시간 학습 38.59 dB를 T=2^24로 **2.5분**에 달성, 4분에 41.9 dB | Sec. 5.1 |
| Gigapixel (Fig. 6, 469 M 픽셀) | T=2^22, 47.5 M 파라미터(입력 자유도의 3.4%)로 29.8 dB | Fig. 6 |
| NRC | 1080p에서 triangle wave 147 FPS → 해시 133 FPS (오버헤드 0.7 ms, 학습 포함) | Fig. 9, Sec. 5.3 |
| NeRF 학습 비용 | 해시 ~6 ms/step(5분 ≈ 50k step), Frequency ~30 ms/step | Sec. 5.4 |

### 3.3 Ablation — 무엇이 효과가 있었나

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| 해시 → frequency encoding + 큰 MLP (같은 CUDA 구현) | 5분 33.18 → 30.06 dB; 해시는 5–15초 만에 Frequency 5분 수준 도달 | 속도 향상의 핵심은 구현이 아니라 **인코딩 + 작은 MLP**(20–60배, Table 2) |
| 인코딩 종류 (Fig. 2) | 인코딩 없음 18.56 / frequency 22.90 / dense 22.35–23.62 / 해시 22.61–24.58 dB | 해시 T=2^19가 dense grid 대비 파라미터 약 1/3로 더 높은 PSNR |
| 해시 테이블 크기 T (Fig. 4) | T↑ → 품질↑, T > 2^19에서 속도 급락 | GPU L2 cache(6 MB) 한계 |
| (L, F) (Fig. 5) | (F=2, L=16)이 Pareto 최적 근처 | 기본 설정으로 고정 |
| MLP → 선형층 (Fig. 11) | specular 손실, 배경 노이즈 증가 | MLP가 해시 충돌을 풀어 준다. 비용 차이 15% |
| MLP 크기 (Fig. 10) | 폭 16–256, 깊이 1–3 sweep | color 2층 × 64, density 1층 × 64 채택 |
| smoothstep 보간 (Appendix A) | C¹ 연속이 되지만 품질 소폭 하락 | 기본값에서 제외 |
| gradient 0인 entry의 Adam step 생략 | 약 10% 속도 이득, 수렴 저하 없음 | Sec. 4 |

## 4. 방법 핵심

- **입력/출력**: (NeRF) 포즈가 주어진 RGB 이미지 → 장면별 radiance·density field. 쿼리 입력은 3D 위치 + 시선 방향, 출력은 density와 RGB.
- **백본**: 해시 인코딩(L=16, F=2, T=2^14~2^24, N_min=16, N_max=2048 × scene size) + density MLP(1 hidden × 64) + color MLP(2 hidden × 64). 시선 방향은 SH 16계수.
- **핵심 아이디어**:
  1. 충돌 처리 없는 다해상도 공간 해시: 거친 레벨은 충돌 없음, 고운 레벨은 충돌을 허용하고 gradient 평균(중요한 표면 샘플이 이김)과 MLP로 해소.
  2. 구조 갱신 없는 적응성: pruning·splitting 없이 학습 데이터 분포에 맞춰 자동 적응(NRC처럼 온라인 학습에도 유리).
  3. 하드웨어 최적화: half-precision 테이블 + full-precision master copy, 레벨 단위 처리로 cache 활용, fully-fused MLP(tiny-cuda-nn), occupancy grid(128³ 비트필드, 최대 5단 cascade, 16 step마다 갱신)와 exponential stepping.
- **손실 함수**: NeRF·Gigapixel은 L2, SDF는 MAPE, NRC는 luminance-relative L2. MLP 가중치에만 L2 정규화 10^-6.
- **학습 설정**: Adam(β1=0.9, β2=0.99, ε=10^-15), lr 10^-2(SDF는 10^-4), batch 2^18 샘플(NeRF는 256 Ki 샘플 고정, 광선 수 가변), 20k step 후 lr ×0.33, 이후 10k step마다 반복. RTX 3090 1장. NeRF는 31,000 step 기준 곡선(Fig. 4), 5분 ≈ 50k step.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| NeRF 학습을 수 시간 → 수 초~수 분으로 단축. 단일 GPU에서 즉시 피드백 | 정량 평가는 NeRF-Synthetic PSNR뿐. 실제 장면(Mip-NeRF 360, T&T 등)과 SSIM·LPIPS가 원문에 없다 |
| 태스크 무관 범용 인코딩(이미지·SDF·NRC·NeRF). 하이퍼파라미터는 사실상 T, N_max 두 개 | 강한 반사(Materials)에서 약함. 작은 MLP의 표현력 한계 |
| 구조 갱신 없는 단순한 학습. 온라인 학습(NRC)에도 적용 | 해시 충돌 미세구조(grainy surface). SDF·형상 추출 시 표면 품질 저하 |
| 해시 인코딩이 tiny-cuda-nn과 PyTorch 바인딩으로 공개되어 다른 프로젝트에 바로 이식 가능 | 성능이 GPU cache 크기에 의존(T > 2^19 절벽). 다른 GPU에서는 최적 T가 달라질 수 있다 |
| 볼륨 렌더링이라 반투명·구름 같은 볼류메트릭 대상도 다룸(Fig. 13) | 실시간성은 장면 규모 의존: 대형 장면 인터랙티브 10 FPS(Fig. 12), 3DGS 측정 Mip-NeRF 360 9–12 FPS |

**재현성**: 코드 ☑ ([instant-ngp](https://github.com/NVlabs/instant-ngp), NVIDIA Source Code License — "non-commercially", 즉 research or evaluation 목적만 허용. NVIDIA와 계열사만 상업적 사용 가능) · 핵심 라이브러리 ☑ ([tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn), 현재 LICENSE.txt는 비상업 제한 없는 BSD 3-Clause 형식) · 가중치: 장면별 최적화 방식이라 해당 없음 · 데이터 ☑ (NeRF-Synthetic 공개).

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **구강 내 장면의 빠른 NeRF 재구성 프로토타입**: 로봇 장착 카메라 영상 + 로봇 기구학 포즈를 넣으면 수 분 안에 장면별 radiance field를 얻을 수 있어 "이 촬영 궤적으로 3D가 되는가"를 빠르게 확인하는 도구로 좋다. COLMAP 대신 로봇 포즈를 쓰면 SfM 실패(무늬 없는 법랑질, 침)를 우회할 수 있다.
  - **해시 인코딩 자체는 다른 문제에도 재사용**: 2D/3D 좌표 → 값 함수 근사에 범용이다. 예: IOS 메시 또는 CBCT 표면으로 neural SDF를 수 분 안에 학습(Sec. 5.2)해 로봇 충돌 검사·거리장으로 쓰는 실험. 단 해시 충돌 미세구조(Fig. 7) 때문에 mm 이하 정밀도가 필요한 표면 거리에는 검증이 먼저다.
  - **학습 시간 예산 가늠**: RTX 3090에서 ~6 ms/step, 5분 ≈ 50k step. 장면별 최적화를 데이터 수집 직후 현장 PC에서 돌릴 수 있는 수준이다.
- **주의할 점**:
  - **라이선스**: instant-ngp 저장소는 **연구·평가 전용**(NVIDIA Source Code License). 회사 제품·서비스에 그대로 넣을 수 없다. 해시 인코딩·MLP 구현이 들어 있는 tiny-cuda-nn은 현재 BSD 3-Clause 형식이라 조건이 다르지만, 제품에 쓰기 전 법무 확인이 필요하다.
  - **젖은 법랑질·침의 specular 반사**: 이 방법의 약점이 정확히 반사가 강한 장면이다(Materials 29.78 dB로 NSVF 32.68 dB보다 2.9 dB 낮음). 구강 내 하이라이트는 floater나 흐릿한 반사로 나올 가능성이 높다. 편광 조명·교차 편광 촬영 같은 데이터 쪽 대응을 같이 고려해야 한다.
  - **희소 시점**: NeRF-Synthetic은 객체를 사방에서 둘러싼 조밀한 합성 시점과 정확한 카메라 파라미터를 준다. 구강 내는 시야가 좁고 각도 범위가 제한돼서 이 정도 시점 커버리지를 얻기 어렵다. 희소 시점 정규화나 feed-forward 방법([pixelSplat](../2024/2024_Charatan_pixelSplat.md), [MVSplat](../2024/2024_Chen_MVSplat.md))을 함께 검토해야 한다.
  - **정적 장면 가정**: 혀·뺨 움직임, 침 흐름, 로봇 도구가 들어오면 깨진다. 변형 장면은 [EndoNeRF](../2022/2022_Wang_EndoNeRF.md) 계열 참고.
  - **실시간 디지털 트윈 용도로는 부족**: 대형 장면 인터랙티브 10 FPS(Fig. 12). 시뮬레이터 렌더러로는 [3DGS](../2023/2023_Kerbl_3DGS.md)(100 FPS 이상)가 더 적합하다.
- **다음 액션**:
  - [ ] 로봇 기구학 포즈 + 구강 모형(phantom) 촬영 50–100장으로 instant-ngp 재구성 테스트(연구 평가 목적에 한정), 반사·floater 사례 기록 — 담당자 미정 — 기한 미정
  - [ ] 같은 데이터로 3DGS·Mip-Splatting과 PSNR/SSIM/LPIPS·학습 시간·FPS 비교표 작성 — 담당자 미정 — 기한 미정
  - [ ] tiny-cuda-nn(BSD 3-Clause 형식)과 instant-ngp(비상업) 라이선스 범위를 법무와 확인 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [NeRF (Mildenhall et al., 2020)](../2020/2020_Mildenhall_NeRF.md) | 선행 연구: 이 논문이 가속한 원 NeRF. Table 2 비교 대상 |
| [Mip-NeRF (Barron et al., 2021)](../2021/2021_Barron_MipNeRF.md) | 비교 대상: Table 2의 품질 기준선(33.09 dB). anti-aliasing 관점은 Instant-NGP에 없음 |
| [Zip-NeRF (Barron et al., 2023)](../2023/2023_Barron_ZipNeRF.md) | 후속 연구: grid 기반 NeRF(Instant-NGP 계열)에 anti-aliasing을 결합 |
| [3D Gaussian Splatting (Kerbl et al., 2023)](../2023/2023_Kerbl_3DGS.md) | 후속·비교: INGP-Base/Big를 Mip-NeRF 360·T&T·Deep Blending에서 재측정하고 렌더 속도 10배 이상 앞섬 |
| [Mip-Splatting (Yu et al., 2024)](../2024/2024_Yu_MipSplatting.md) | 비교 대상: Instant-NGP를 다중 스케일 테스트(줌 인·아웃)에서 비교 |
| [2DGS (Huang et al., 2024)](../2024/2024_Huang_2DGS.md) | 대조: 표면 형상 정확도 쪽 접근. Instant-NGP의 SDF 미세구조 문제와 대비 |
| [EndoNeRF (Wang et al., 2022)](../2022/2022_Wang_EndoNeRF.md) | 응용: 내시경 변형 조직 NeRF. 의료 내시경 환경 적용 사례 |
| [Deform3DGS (Yang et al., 2024)](../2024/2024_Yang_Deform3DGS.md) | 응용: 내시경 변형 장면의 빠른 재구성(가우시안 계열) |
| [DentalSplat (2025)](../2025/2025_DentalSplat.md) · [DentalGS (2026)](../2026/2026_DentalGS.md) | 응용: 치과 도메인 NVS. 이 리뷰에서 내용은 확인하지 않았으므로 해당 리뷰 참고 |
| [pixelSplat (Charatan et al., 2024)](../2024/2024_Charatan_pixelSplat.md) · [MVSplat (Chen et al., 2024)](../2024/2024_Chen_MVSplat.md) | 대조: 장면별 최적화 대신 소수 시점 feed-forward 재구성 |
