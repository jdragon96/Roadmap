# [CAT3D] CAT3D: Create Anything in 3D with Multi-View Diffusion Models

> **한 줄 요약**: 사진 1장~몇 장만 있을 때 부족한 시점을 multi-view latent diffusion model로 수백 장 "생성"한 다음, 생성 시점의 불일치에 강하게 만든 Zip-NeRF로 3D를 복원해서, 3-view 복원에서 ReconFusion보다 거의 모든 데이터셋·지표에서 좋고(예: Mip-NeRF 360 PSNR 15.50 → 16.62, Table 1) 생성 시간을 약 1시간에서 수 분(단일 이미지는 약 1분)으로 줄였다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Ruiqi Gao\*, Aleksander Hołyński\*, Ben Poole\* (공동 1저자) 외 5명 (Philipp Henzler, Arthur Brussee, Ricardo Martin-Brualla, Pratul Srinivasan, Jonathan T. Barron) · Google DeepMind, Google Research |
| 학회/저널 · 연도 | NeurIPS 2024 (Advances in Neural Information Processing Systems 37, Main Conference Track, **Oral**), DOI 10.52202/079017-2403. arXiv v1 2024-05-16 |
| 링크 | [Paper (NeurIPS Proceedings)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/89e4433fec4b99f1d859db57af1e0a0f-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2405.10314) · [arXiv HTML v1](https://arxiv.org/html/2405.10314v1) · [Project (인터랙티브 결과)](https://cat3d.github.io) · Code: **없음**(공식 공개 없음) · Data: 학습 데이터는 공개 데이터셋 4종 |
| 태스크 | 생성형 NVS → 3D: text-to-image-to-3D, 단일 이미지 → 3D, few-view(3/6/9장) 3D 복원 |
| 대상 장면 | 물체(Objaverse, CO3D 류)부터 실내·실외 전체 장면(RealEstate10K, Mip-NeRF 360, LLFF), 배경이 있는 "맥락 속 물체"까지 |
| 데이터 | 학습: Objaverse, CO3D, RealEstate10K, MVImgNet(포즈 있는 다시점, 4개 데이터셋에서 균등 샘플링). 평가(few-view, ReconFusion과 같은 split): in-distribution = CO3D, RealEstate10K 테스트 split / out-of-distribution = DTU, LLFF, Mip-NeRF 360. 단일 이미지: ImageDream 예제(CLIP 점수) |
| 핵심 지표 | 3-view PSNR / SSIM / LPIPS: Mip-NeRF 360 16.62 / 0.377 / 0.515 (ReconFusion 15.50 / 0.358 / 0.585), CO3D 20.57 / 0.666 / 0.351, DTU 22.02 / 0.844 / 0.121. 단일 이미지 CLIP(Image) 88.54 ± 8.6, 1분. 속도: 80 view 생성 5초 + NeRF 55초(단일 이미지), few-view NeRF 4분(모두 A100 16장) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#novel-view-synthesis` `#multi-view-diffusion` `#generative-prior` `#few-view-reconstruction` `#single-image-to-3D` `#Zip-NeRF` `#raymap` `#hallucination` `#NeurIPS2024`

---

## 1. 3줄 요약

1. **문제** — NeRF·3DGS류 복원은 수백~수천 장의 촬영이 필요하다. 시점이 부족하면 최적화가 ill-posed가 되어 기하·외관이 틀린다. 기존 생성 prior 방법(ZeroNVS, ReconFusion, SDS 계열)은 시점을 하나씩 독립적으로 생성해 서로 모순되므로, 이를 풀려고 3D distillation을 약 1시간 반복해야 했다.
2. **방법** — "관측이 부족하면 관측을 만들어 채운다". 입력 시점(1장 또는 3장)과 목표 카메라 포즈(raymap)를 조건으로 **8장을 한 번에 함께 생성**하는 multi-view latent diffusion model(3D self-attention)로 수백 장의 일관된 새 시점을 만들고, 이 생성 이미지들로 일반적인 NeRF 복원을 하되 LPIPS 손실과 "관측 시점에 가까울수록 크게 주는" 가중치로 불일치를 견디게 한다. 생성과 복원을 분리(decouple)한 것이 핵심.
3. **결과** — 5개 few-view 벤치마크의 3/6/9-view 설정에서 거의 모든 지표가 ReconFusion보다 좋고, 어려운 데이터셋(CO3D, Mip-NeRF 360)에서 차이가 더 크다. 생성 시간은 약 1시간 → 수 분. 단일 이미지 → 3D는 1분에 CLIP 88.54로 IM-3D(91.40, 3분)에 이은 수준이며 IM-3D와 달리 장면 전체를 다룬다.

## 2. 그림으로 보는 논문

> arXiv HTML v1의 figure anchor와 arXiv PDF v1 페이지로 링크했다. NeurIPS 최종본도 Figure·Table 번호와 Table 1 수치가 같은 것을 확인했다(쪽 번호는 다름).

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    T["텍스트 프롬프트 (선택)"] --> T2I["text-to-image 모델로<br/>입력 이미지 생성"]
    T2I --> A
    A["입력: 관측 이미지 1장~여러 장<br/>+ 카메라 포즈"] --> TR["카메라 궤적 설계 (수작업)<br/>orbit / forward-facing circle<br/>spline / 원통형 spiral"]
    TR --> Q{"입력이 1장인가?"}
    Q -- "예" --> AN["Anchor 생성<br/>1 cond + 7 target 모델<br/>가장 먼 시점 greedy 선택, 7장"]
    AN --> G
    Q -- "아니오" --> G["그룹 단위 병렬 생성<br/>가까운 목표 시점끼리 묶어 5장씩<br/>조건 = 가장 가까운 3장"]
    G --> MV["Multi-view LDM (850M)<br/>512² → latent 64×64×8<br/>+ raymap + 관측 mask 채널 결합<br/>32×32 이하에서 3D self-attention<br/>DDIM 50 step, CFG 3"]
    MV --> S["생성 시점 집합<br/>단일 이미지 80장 / few-view 480~960장"]
    S --> R["Robust Zip-NeRF 복원<br/>+ LPIPS 손실<br/>+ 관측 시점 거리 기반 가중치"]
    A --> R
    R --> O["출력: NeRF 3D 표현<br/>임의 시점 실시간 렌더"]
```

속도(부록 C·D, 모두 A100 16장): 80장 생성 5초, NeRF 학습은 단일 이미지 55초 / few-view 4분. "단일 이미지 → 3D 약 1분"은 이 둘을 합친 값이다.

### 2.2 핵심 Figure 해설

#### Fig. 3 — 방법 개요 ([원문 보기](https://arxiv.org/html/2405.10314v1#S2.F3), [PDF p.5](https://arxiv.org/pdf/2405.10314v1#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 2단계 구조: (1) 입력 시점 + 목표 카메라 포즈 → multi-view diffusion으로 대량 생성, (2) 관측 + 생성 시점으로 robust 3D 복원 | 왼쪽 입력(1장~여러 장) → 가운데 생성된 시점들 → 오른쪽 NeRF | 생성 prior를 3D 최적화 루프 **밖으로** 뺐다. SDS처럼 최적화 중 계속 diffusion을 부르지 않아 빠르고 단순하다 |

#### Fig. 7 — 네트워크 구조 (부록 B, [원문 보기](https://arxiv.org/html/2405.10314v1#A2.F7), [PDF p.18](https://arxiv.org/pdf/2405.10314v1#page=18))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| text-to-image LDM을 다시점용으로 바꾼 2D U-Net. latent에 raymap과 관측 여부 mask를 채널로 붙이고, 32×32 이하 해상도 블록의 2D self-attention을 3D(공간 + 시점) self-attention으로 확장 | 이미지마다 독립인 2D U-Net + 이미지 사이를 잇는 attention | 새 파라미터가 거의 없다(입력 conv 채널 몇 개). 사전학습 이미지 모델의 능력을 그대로 물려받는 구조라 **기반 모델이 모르는 장면에서는 약하다**는 한계와 직결된다 |

#### Fig. 4 — few-view(3장) 정성 비교 ([원문 보기](https://arxiv.org/html/2405.10314v1#S3.F4), [PDF p.7](https://arxiv.org/pdf/2405.10314v1#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Mip-NeRF 360(flowers, treehill)과 CO3D(plant)에서 입력 / ReconFusion / CAT3D / GT 렌더 | 열 순서대로 입력 → 비교 방법 → 제안 → 정답 | CAT3D는 보인 영역은 GT에 잘 맞고, **안 보인 영역은 "그럴듯한" 내용을 hallucination**한다(캡션 원문 표현). ReconFusion은 흐릿하고 배경이 뭉개진다. 의료 맥락에서는 이 "그럴듯함"이 곧 위험이다 |

#### Fig. 5 — 단일 이미지 → 3D ([원문 보기](https://arxiv.org/html/2405.10314v1#S4.F5), [PDF p.9](https://arxiv.org/pdf/2405.10314v1#page=9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 입력 1장(위), CAT3D 렌더(가운데), 비교 방법 렌더(아래: RealmDreamer, ZeroNVS, ImageDream, DreamCraft3D) | 열마다 다른 입력. 앞 두 열은 장면, 뒤 두 열은 분리된 물체 | 장면에서는 CAT3D가 더 선명하다. 분리된 물체에서는 **기하가 기존 방법보다 나쁜 경우가 많다**고 저자가 인정. 스케일 모호성 때문에 방법 간 차이가 커 보일 수 있다는 단서도 있다 |

#### Fig. 2 — 입력 종류별 결과 ([원문 보기](https://arxiv.org/html/2405.10314v1#S2.F2), [PDF p.4](https://arxiv.org/pdf/2405.10314v1#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| text → 생성 이미지 → 3D(1–2행), 실제 사진 1장 → 3D(3–4행), 실제 다시점 → 3D(5행) | 행 단위로 입력 조건이 다름 | 하나의 모델이 입력 장수와 상관없이 같은 파이프라인으로 동작한다 |

#### Fig. 6 — 복원 설계 ablation (부록 A, [원문 보기](https://arxiv.org/html/2405.10314v1#A1.F6), [PDF p.17](https://arxiv.org/pdf/2405.10314v1#page=17))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Mip-NeRF 360 장면의 렌더(왼쪽)와 depth(오른쪽): (a) 720장(9개 orbit), (b) 80장(1개 orbit), (c) 720장인데 LPIPS 없음 | depth map의 깔끔함을 비교 | 생성 시점을 늘리면 중앙 물체 기하는 좋아지지만 배경이 흐려질 수 있다(생성 내용끼리 불일치). LPIPS가 없으면 텍스처·기하가 모두 나빠진다 |

#### Fig. 8 — 카메라 궤적 (부록 C, [원문 보기](https://arxiv.org/html/2405.10314v1#A3.F8), [PDF p.19](https://arxiv.org/pdf/2405.10314v1#page=19))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 데이터셋별로 손으로 설계한 생성 궤적(측면·상면, 색 = 시점 순서). 빨강 = 입력, 주황 = anchor | 궤적 형태가 장면 유형마다 다름 | 성능이 궤적 설계에 크게 의존한다. 구강처럼 좁고 막힌 공간에서는 "물체를 뚫지 않는" 궤적 설계가 별도 문제가 된다 |

**실패 사례**: (1) 장면 안 여러 카메라의 내부 파라미터(intrinsics)가 다르면 잘 안 된다(학습 데이터가 장면당 거의 같은 intrinsics). (2) 기반 text-to-image 모델이 모르는(out-of-distribution) 내용에서 품질이 떨어진다. (3) 한 번에 8장만 함께 생성하므로 수백 장을 만들면 서로 완전히 일관되지는 않는다 → 배경 흐림(Fig. 6a). (4) 궤적을 수작업으로 설계해야 하고 대규모 열린 환경에서는 어렵다. (5) 분리된 물체의 단일 이미지 → 3D 기하는 ImageDream·DreamCraft3D보다 나쁜 경우가 많다. (6) DTU 3·6-view SSIM은 ReconFusion보다 낮다(0.844 vs 0.875, 0.899 vs 0.904).

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Mip-NeRF 360, 3-view, PSNR (Table 1, out-of-distribution, 가장 어려운 데이터셋):

```mermaid
xychart-beta
    title "Table 1 Mip-NeRF 360 3-view PSNR (dB)"
    x-axis ["Zip-NeRF*", "ZeroNVS*", "ReconFusion", "CAT3D"]
    y-axis "PSNR (dB)" 10 --> 18
    bar [12.77, 14.44, 15.50, 16.62]
```

Mip-NeRF 360, 3-view, LPIPS (Table 1, **낮을수록 좋음**):

```mermaid
xychart-beta
    title "Table 1 Mip-NeRF 360 3-view LPIPS (lower is better)"
    x-axis ["Zip-NeRF*", "ZeroNVS*", "ReconFusion", "CAT3D"]
    y-axis "LPIPS" 0.4 --> 0.75
    bar [0.705, 0.680, 0.585, 0.515]
```

DTU, 3-view, PSNR (Table 1, out-of-distribution, 물체 중심):

```mermaid
xychart-beta
    title "Table 1 DTU 3-view PSNR (dB)"
    x-axis ["Zip-NeRF*", "ZeroNVS*", "ReconFusion", "CAT3D"]
    y-axis "PSNR (dB)" 0 --> 25
    bar [9.18, 16.71, 20.74, 22.02]
```

단일 이미지 → 3D, CLIP(Image) 점수 (Table 2, ImageDream 예제, 수치는 IM-3D 논문에서 재인용):

```mermaid
xychart-beta
    title "Table 2 image-to-3D CLIP image score"
    x-axis ["ImageDream", "One2345++", "IM-3D (NeRF)", "IM-3D", "CAT3D"]
    y-axis "CLIP (Image)" 80 --> 93
    bar [83.77, 83.78, 87.37, 91.40, 88.54]
```

같은 Table 2의 생성 시간(분): ImageDream 120, One2345++ 0.75, IM-3D(NeRF) 40, IM-3D 3, CAT3D 1 (CAT3D 시간은 A100 16장 기준).

### 3.2 핵심 수치 표

Table 1 — few-view 3D 복원 (PSNR ↑ / SSIM ↑ / LPIPS ↓). \* = few-view용으로 수정한 baseline, 수치는 ReconFusion 논문에서 인용. 각 칸 굵은 글씨가 최고값.

| 데이터셋 (분포) | 방법 | 3-view | 6-view | 9-view |
| --- | --- | --- | --- | --- |
| RealEstate10K (in) | Zip-NeRF\* | 20.77 / 0.774 / 0.332 | 27.34 / 0.906 / 0.180 | 31.56 / 0.947 / 0.118 |
|  | ZeroNVS\* | 19.11 / 0.675 / 0.422 | 22.54 / 0.744 / 0.374 | 23.73 / 0.766 / 0.358 |
|  | ReconFusion | 25.84 / 0.910 / 0.144 | 29.99 / 0.951 / 0.103 | 31.82 / 0.961 / 0.092 |
|  | **CAT3D** | **26.78 / 0.917 / 0.132** | **31.07 / 0.954 / 0.092** | **32.20 / 0.963 / 0.082** |
| LLFF (out) | ReconFusion | 21.34 / 0.724 / 0.203 | 24.25 / 0.815 / 0.152 | 25.21 / 0.848 / 0.134 |
|  | **CAT3D** | **21.58 / 0.731 / 0.181** | **24.71 / 0.833 / 0.121** | **25.63 / 0.860 / 0.107** |
| DTU (out) | ReconFusion | 20.74 / **0.875** / 0.124 | 23.62 / **0.904** / 0.105 | 24.62 / 0.921 / 0.094 |
|  | **CAT3D** | **22.02** / 0.844 / **0.121** | **24.28** / 0.899 / **0.095** | **25.92 / 0.928 / 0.073** |
| CO3D (in) | ReconFusion | 19.59 / 0.662 / 0.398 | 21.84 / 0.714 / 0.342 | 22.95 / 0.736 / 0.318 |
|  | **CAT3D** | **20.57 / 0.666 / 0.351** | **22.79 / 0.726 / 0.292** | **23.58 / 0.752 / 0.273** |
| Mip-NeRF 360 (out) | ReconFusion | 15.50 / 0.358 / 0.585 | 16.93 / 0.401 / 0.544 | 18.19 / 0.432 / 0.511 |
|  | **CAT3D** | **16.62 / 0.377 / 0.515** | **17.72 / 0.425 / 0.482** | **18.67 / 0.460 / 0.460** |

LLFF·DTU·CO3D·Mip-NeRF 360의 Zip-NeRF\*·ZeroNVS\* 행은 공간상 생략했다(모두 ReconFusion·CAT3D보다 낮음. 예: DTU 3-view Zip-NeRF\* 9.18 dB, ZeroNVS\* 16.71 dB).

기하 정확도(Chamfer distance 등)는 **보고하지 않는다.** 모든 지표가 렌더 이미지 기준이다.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 3 (부록 A). 3 cond + 5 target, 120k iter 기본. 열: in-domain diffusion 샘플 PSNR / out-of-domain(Mip-NeRF 360) diffusion 샘플 PSNR / out-of-domain 3-view NeRF 렌더 PSNR:

| 제거·변경한 구성요소 | 성능 변화 (PSNR: in 샘플 / out 샘플 / out NeRF) | 해석 |
| --- | --- | --- |
| ReconFusion (baseline) | — / 14.01 / 15.49 | 출발점 |
| 3 cond **1** target | 18.85 / 14.12 / 16.17 | attention 기반 조건화만으로 PixelNeRF 조건화(ReconFusion)보다 좋음 |
| 3 cond **5** target (기본) | 21.66 / 14.63 / 16.29 | 여러 시점을 **함께** 생성하면 개별 이미지 품질까지 좋아짐 |
| 카메라: 저차원 벡터(cross-attn) | 21.17 / 14.19 / 15.97 | raymap(채널 결합)이 전 지표에서 우세. 특히 out-of-domain 일반화 |
| Attention: temporal(1D)만 | 18.62 / 13.41 / 15.03 | **가장 큰 하락**. 3D(공간+시점) attention이 필수 |
| 3D attention 16×16까지 | 21.41 / 14.23 / 16.21 | — |
| 3D attention 64×64까지(전체) | 22.83 / 14.64 / 16.35 | in-domain은 좋지만 out-of-domain 이득은 미미하고 계산량(64×64에서 시퀀스 32k)이 큼 → 32×32까지로 결정 |
| 처음부터 학습(사전학습 없음) | 21.16 / 13.88 / 15.68 | 사전학습 T2I 초기화가 특히 out-of-domain에 중요 |
| 사전학습 + 1M iter | 22.49 / 15.19 / 16.58 | 1M iter까지 꾸준히 향상 |
| 사전학습 + 1/3 cond 공동 학습, 1.4M iter (최종) | 22.96 / 15.15 / 16.62 | in-domain 향상, out-of-domain은 비슷. 단일 모델로 두 설정을 모두 처리 |

복원 쪽(Fig. 6, 정성): LPIPS 손실 필수. 생성 시점 80장 → 720장은 중앙 물체 기하 개선, 배경은 흐려질 수 있음.

## 4. 방법 핵심

- **입력/출력**: 포즈가 있는 이미지 1장 이상(또는 text → T2I로 만든 이미지) + 사용자가 정한 목표 카메라 궤적 → 생성된 다시점 이미지 → Zip-NeRF 3D 표현(실시간 렌더).
- **백본**: 웹 규모 데이터로 학습한 text-to-image latent diffusion model(LDM, Rombach et al. 2022와 "유사한" Google 내부 모델, 공개 여부·정확한 정체는 **원문 미확인**)을 초기값으로 한 850M 파라미터 multi-view LDM. 텍스트 임베딩은 제거.
- **핵심 아이디어**:
  1. 다시점 **공동** 생성: 8장(1 cond + 7 target 또는 3 cond + 5 target)을 3D self-attention으로 한꺼번에 denoise. 시점 수가 늘어난 만큼 noise schedule의 log-SNR을 log(N)만큼 이동.
  2. 카메라는 raymap(각 latent 위치의 광선 원점·방향, 첫 조건 시점 기준 상대좌표)으로 넣어 강체 변환에 불변.
  3. 대량 생성 전략: 단일 이미지는 anchor 7장을 먼저 만들고 나머지를 병렬로, few-view는 가까운 목표 시점끼리 그룹을 지어 가장 가까운 입력 3장을 조건으로 생성.
  4. Robust 복원: Zip-NeRF 손실 + LPIPS(가중치 0.25 또는 1.0) + 관측 시점과의 거리 s에 대한 Gaussian 가중치 w ∝ exp(-b·s²), b는 0 → 15로 annealing.
- **손실 함수**: diffusion은 target 시점 latent에만 표준 diffusion loss(조건 시점은 noise 없음). 복원은 Zip-NeRF 손실(photometric, distortion, interlevel, L2 weight) + LPIPS.
- **학습 설정**: 1.4M iter(처음 1M은 1 cond + 7 target, 이후 0.4M은 1/3 cond 혼합), batch 128, lr 5e-5, 조건 dropout 0.1(CFG용). 학습 GPU 종류·수·기간은 **원문 미확인**. 추론: DDIM 50 step, CFG 3. 생성·복원은 A100 16장. NeRF 복원 1000 iter(Zip-NeRF baseline 설정), few-view는 128×128 ray patch·global batch 1M으로 4분, 단일 이미지는 32×32 patch·batch 65k로 55초.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| "생성"과 "복원"을 분리한 단순한 구조. 어떤 복원 백엔드(NeRF, 3DGS, 2DGS)와도 원리상 결합 가능 | 안 보이는 영역은 **사실이 아니라 그럴듯한 추정**으로 채운다. 이미지 지표가 좋아도 내용의 정확성을 보장하지 않음 |
| 입력 1장~여러 장, text까지 하나의 모델로 처리 | 기하 정확도(Chamfer 등) 평가가 없다. 모든 지표가 렌더 이미지 기준 |
| ReconFusion·ZeroNVS 대비 거의 모든 설정에서 향상, 생성 시간 1시간 → 수 분 | 속도 수치가 A100 **16장** 기준. 일반 단일 GPU 환경의 시간은 원문 미확인 |
| 5개 벤치마크 중 3개가 학습 분포 밖(DTU, LLFF, Mip-NeRF 360)인데도 우세 | 기반 T2I 모델이 모르는 내용에 약하고, intrinsics가 섞이면 약하며, 궤적을 수작업 설계해야 함 |
| 설계 선택(조건화, attention 범위, 사전학습)에 대한 체계적 ablation | **코드·가중치 미공개**, 기반 모델도 Google 내부 모델이라 재현 불가 |

**재현성**: 코드 ☐ (arXiv·프로젝트 페이지 어디에도 공식 코드 링크 없음) · 가중치 ☐ (미공개, 기반 T2I 모델도 비공개) · 데이터 ◐ (학습·평가 데이터셋은 모두 공개 데이터셋이나 전처리·궤적 파일은 미공개). 라이선스: 해당 없음(공개물 없음). 논문 본문 arXiv 라이선스는 "arXiv.org perpetual non-exclusive license".

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - 모델 자체는 공개되지 않아 **바로 쓸 수 있는 것은 없다.** 가져올 것은 설계 원리다: (a) 시점이 모자라면 생성 모델로 시점을 채운 뒤 일반 복원을 돌린다, (b) 생성 시점에는 관측 시점과의 거리에 따라 낮은 가중치를 준다, (c) 픽셀 단위 손실보다 LPIPS 같은 지각 손실이 생성 시점의 작은 불일치를 견딘다.
  - **few-view 보완용 아이디어.** 구강 내에서는 로봇·구강 카메라가 볼 수 있는 시점이 제한된다(혀·볼에 가려진 설측, 구치부 원심면 등). CAT3D식 생성 보완은 "시각화·데이터 증강"(예: VLA 학습 데이터의 시점 증강, 시뮬레이션용 장면 자산)에서는 의미가 있다.
  - Table 3의 교훈은 우리 모델 설계에도 쓸 수 있다: 카메라 조건은 raymap(Plücker ray와 같은 계열)이 저차원 벡터보다 일반화가 좋고, 시점 간 attention은 공간까지 포함한 3D attention이어야 한다.
- **주의할 점**:
  - **의료 맥락의 hallucination 위험.** CAT3D는 안 보인 영역을 "그럴듯하게" 채우도록 설계되었다(Fig. 4 캡션). 우식, 균열, 치석, 치은 경계, 보철 마진처럼 **진단·시술에 중요한 미세 구조를 지어내거나 지울 수 있다.** 생성된 표면을 로봇 경로 계획이나 진단에 쓰면 안 되고, 써야 한다면 관측 영역과 생성 영역을 반드시 구분해 표시해야 한다(픽셀·표면 단위 불확실성/출처 마스크).
  - **분포 밖 데이터.** 학습 데이터(Objaverse, CO3D, RealEstate10K, MVImgNet)와 기반 웹 이미지 모델 어디에도 구강 내 근접 영상(젖은 법랑질, 타액, 개구기, 강한 링 조명)이 거의 없을 것으로 추정된다(논문이 데이터 구성을 이 수준까지 밝히지는 않음). 논문이 직접 "기반 모델이 모르는 내용에서 약하다"고 밝혔다.
  - **intrinsics 혼합에 약함.** 로봇 손목 카메라와 구강 카메라를 섞어 쓰면 해당 한계에 걸린다.
  - **궤적 설계 문제.** 궤적이 물체를 뚫거나 이상한 각도에서 보면 안 된다. 구강처럼 좁은 공간에서는 가능한 시점 집합 자체가 로봇 작업 공간 제약과 같이 설계되어야 한다.
  - 계산 자원: 보고된 1분·4분은 A100 16장 기준이라 진료실 내 실시간 사용과는 거리가 멀다.
  - 기하 평가가 없으므로, 생성 기반 복원 결과를 IOS mesh와 비교할 때는 **관측된 영역에 한정해서** 측정하고, 생성 영역의 오차는 따로 보고해야 한다.
- **다음 액션**:
  - [ ] 공개된 생성형 다시점 모델(오픈 가중치가 있는 후속작) 중 라이선스가 허용되는 것을 조사해 CAT3D 원리를 재현할 수 있는 후보 목록 작성 — 담당자 미정 — 기한 미정
  - [ ] 치아 모형 few-view(3장) 입력으로 생성 보완 → 복원했을 때, IOS mesh 대비 관측 영역 / 생성 영역 오차를 분리 측정하는 평가 프로토콜 초안 — 담당자 미정 — 기한 미정
  - [ ] "생성 영역 표시" 요구사항(시각화 UI에서 관측 vs 생성 구분)을 임상·규제 관점에서 정리 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Zip-NeRF (Barron et al., 2023)](../2023/2023_Barron_ZipNeRF.md) | 구성 요소: CAT3D의 3D 복원 백엔드이자 few-view baseline(Zip-NeRF\*) |
| [Mip-NeRF (Barron et al., 2021)](../2021/2021_Barron_MipNeRF.md) · [NeRF (Mildenhall et al., 2020)](../2020/2020_Mildenhall_NeRF.md) | 선행 연구: Zip-NeRF로 이어지는 NeRF 계보. Mip-NeRF 360 데이터셋이 평가에 쓰임 |
| [Instant-NGP (Müller et al., 2022)](../2022/2022_Muller_InstantNGP.md) | 선행 연구: 도입부에서 "사진으로 3D를 만드는" 대표 방법으로 인용 |
| [3DGS (Kerbl et al., 2023)](../2023/2023_Kerbl_3DGS.md) | 관련 연구: 복원 백엔드 후보. 생성 시점을 3DGS로 복원하는 것도 원리상 가능 |
| [2DGS (Huang et al., 2024)](./2024_Huang_2DGS.md) | 대조·조합: 조밀한 실측 다시점에서 정확한 mesh. CAT3D 생성 시점 + 2DGS 복원 조합은 논문에 없는 아이디어 |
| [LVSM (Jin et al., 2025)](../2025/2025_Jin_LVSM.md) | 대조: 결정론적(deterministic) feed-forward NVS. LVSM 논문이 CAT3D를 "공동 생성한 유한 개 시점에서만 일관성이 보장되는 생성형 모델"로 대비시킴. 반대로 LVSM은 안 보인 영역을 채우지 못함 |
| [pixelSplat (Charatan et al., 2024)](./2024_Charatan_pixelSplat.md) · [MVSplat (Chen et al., 2024)](./2024_Chen_MVSplat.md) | 대조: 2장 입력 feed-forward Gaussian 예측(RealEstate10K). 생성 없이 보간 위주 |
| [AnySplat (2025)](../2025/2025_AnySplat.md) · [LGTM (2026)](../2026/2026_LGTM.md) | 후속 흐름: feed-forward 3D 복원(관계는 해당 리뷰 참고) |
| [DentalSplat (2025)](../2025/2025_DentalSplat.md) · [DentalGS (2026)](../2026/2026_DentalGS.md) | 치과 응용: 적은 구강 사진에서의 복원. 생성 prior 사용 여부는 해당 리뷰 참고 |
| [EndoNeRF (Wang et al., 2022)](../2022/2022_Wang_EndoNeRF.md) · [Deform3DGS (Yang et al., 2024)](./2024_Yang_Deform3DGS.md) | 의료 응용: 내시경 장면 복원. 의료 영상에서 생성 보완을 쓰지 않는 쪽의 기준점 |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../../ios/2022/2022_BenHamadou_Teeth3DS.md) | 비교 기준 데이터: 생성 보완 복원 결과를 IOS 치아 mesh와 비교할 때의 기준 형식 |
