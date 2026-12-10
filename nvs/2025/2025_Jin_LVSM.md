# [LVSM] LVSM: A Large View Synthesis Model with Minimal 3D Inductive Bias

> **한 줄 요약**: NeRF·3DGS 같은 3D 표현도, epipolar·plane-sweep 같은 3D 구조도 쓰지 않고, 포즈가 있는 입력 이미지 patch token과 목표 시점의 Plücker ray token을 순수 self-attention transformer에 넣어 목표 이미지 patch를 바로 회귀하는 "geometry-free" NVS로, RealEstate10K 2-view에서 PSNR 29.67(기존 최고 GS-LRM 28.10 대비 +1.57 dB, Table 1)을 달성했다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Haian Jin 외 8명 (Hanwen Jiang, Hao Tan, Kai Zhang, Sai Bi, Tianyuan Zhang, Fujun Luan, Noah Snavely, Zexiang Xu) · Cornell University, The University of Texas at Austin, Adobe Research, MIT. 작업은 Adobe Research 인턴십 중 수행 |
| 학회/저널 · 연도 | ICLR 2025 (**Oral**). arXiv v1 2024-10-22, v2 2025-04-02 |
| 링크 | [Paper (ICLR Proceedings)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/9676c5283df26cabca412ca66b164a7d-Abstract-Conference.html) · [arXiv](https://arxiv.org/abs/2410.17242) · [arXiv HTML v2](https://arxiv.org/html/2410.17242v2) · [Project](https://haian-jin.github.io/projects/LVSM/) · [Code](https://github.com/Haian-Jin/LVSM) (CC BY-NC-SA 4.0) · [Weights (Hugging Face)](https://huggingface.co/coast01/LVSM) (CC BY-NC-SA 4.0, scene-level만) · Data: Objaverse, RealEstate10K(pixelSplat 전처리판) 공개 |
| 태스크 | Sparse-view(1~수 장) feed-forward NVS: 포즈·intrinsics가 있는 입력 이미지 → 임의 목표 시점의 RGB 이미지. 3D 출력 없음 |
| 대상 장면 | 물체 수준(Objaverse 렌더 → GSO, ABO 평가), 장면 수준(RealEstate10K 실내외 부동산 영상) |
| 데이터 | 학습: Objaverse 73만 물체 × 랜덤 32시점 렌더(GS-LRM 설정), RealEstate10K(YouTube 1만 개 영상에서 뽑은 8만 클립, pixelSplat split). 평가: GSO 1,099개 · ABO 1,000개 물체(입력 4장, 목표 10장), RealEstate10K(입력 2장, 256 해상도) |
| 핵심 지표 | RealEstate10K PSNR / SSIM / LPIPS: decoder-only 29.67 / 0.906 / 0.098, encoder-decoder 28.58 / 0.893 / 0.114 (GS-LRM 28.10 / 0.892 / 0.114). 물체 Res-512 decoder-only: ABO 32.10 / 0.938 / 0.045, GSO 32.36 / 0.962 / 0.028. Chamfer 등 기하 지표 없음(3D를 출력하지 않음). 속도는 FPS 그래프(Fig. 6)로만 제시 |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#novel-view-synthesis` `#geometry-free` `#transformer` `#Plucker-ray` `#feed-forward` `#sparse-view` `#large-reconstruction-model` `#RealEstate10K` `#ICLR2025`

---

## 1. 3줄 요약

1. **문제** — 기존 NVS는 3D 귀납 편향(inductive bias)에 기댄다. per-scene 최적화(NeRF, 3DGS)는 3D 표현과 렌더링 방정식, generalizable 방법(pixelNeRF, IBRNet, pixelSplat, MVSplat)은 epipolar·cost volume, 대형 복원 모델(LRM, GS-LRM)은 triplane·3DGS 같은 표현 수준 편향을 쓴다. 이 편향이 유연성과 확장성(scaling)을 제한한다는 것이 저자 주장.
2. **방법** — 입력 이미지와 픽셀별 Plücker ray를 patch(8×8)로 잘라 token으로 만들고, 목표 시점은 Plücker ray token으로만 표현해, (a) **decoder-only**: 입력 token과 목표 token을 한 시퀀스로 full self-attention transformer에 넣거나, (b) **encoder-decoder**: 입력을 3072개 1D latent token으로 압축한 뒤 목표 token과 함께 decoder에 넣는다. 출력 token을 linear + sigmoid로 RGB patch로 바꾼다. 손실은 MSE + perceptual뿐.
3. **결과** — decoder-only가 모든 벤치마크에서 1위. RealEstate10K +1.57 dB, ABO +3.0~3.5 dB(GS-LRM 대비). GPU 1장으로 7일 학습한 작은 모델(6층)도 27.66 dB로 MVSplat(26.39)보다 높다.

## 2. 그림으로 보는 논문

> 링크는 arXiv HTML v2 anchor와 arXiv PDF v2 페이지다. **주의: HTML 판은 Table 2·3을 "Figure 5·6"으로, Fig. 5·6을 "Figure 7·8"로 번호를 다르게 붙였다.** 이 리뷰는 PDF(정식) 번호를 쓴다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    I["입력 N장 RGB<br/>+ 카메라 extrinsics·intrinsics"] --> P["픽셀별 Plücker ray (6채널)"]
    I --> C["RGB + Plücker 채널 결합<br/>8×8 patch로 분할"]
    P --> C
    C --> X["Linear_input → 입력 token x<br/>d = 768"]
    T["목표 시점 카메라"] --> TP["목표 Plücker ray<br/>8×8 patch"]
    TP --> Q["Linear_target → 목표 query token q"]
    X --> DO["Decoder-only<br/>[x, q] 한 시퀀스, full self-attention 24층<br/>QK-Norm"]
    Q --> DO
    X --> EN["Encoder<br/>[x, 학습 latent 3072개] self-attention 12층"]
    EN --> Z["1D latent token z<br/>(학습된 장면 표현, 입력 장수와 무관)"]
    Z --> DE["Decoder<br/>[z, q] self-attention 12층"]
    Q --> DE
    DO --> Y["목표 token y"]
    DE --> Y
    Y --> O["Linear_out + Sigmoid<br/>→ 8×8×3 RGB patch → 목표 이미지"]
    O --> L["손실: MSE + lambda x Perceptual<br/>lambda 0.5(장면) / 1.0(물체)"]
```

두 갈래(decoder-only / encoder-decoder)는 서로 다른 모델이다. 어떤 3D 구조(깊이, 점, 메시, volume rendering)도 중간에 등장하지 않는다는 것이 핵심.

### 2.2 핵심 Figure 해설

#### Fig. 2 — 모델 구조 ([원문 보기](https://arxiv.org/html/2410.17242v2#S3.F2), [PDF p.4](https://arxiv.org/pdf/2410.17242v2#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 입력 이미지 patchify → token, 목표 시점은 Plücker ray로 tokenize → transformer → 목표 patch 회귀. 왼쪽 decoder-only, 오른쪽 encoder-decoder | 아래에서 위로 token 흐름 | "렌더링"이 학습된 함수다. 카메라 정보는 Plücker ray로만 들어간다. Fig. 8(부록, [원문](https://arxiv.org/html/2410.17242v2#A1.F10), [PDF p.19](https://arxiv.org/pdf/2410.17242v2#page=19))에 층 단위 상세도 |

#### Fig. 1 — 결과 개요 ([원문 보기](https://arxiv.org/html/2410.17242v2#S1.F1), [PDF p.2](https://arxiv.org/pdf/2410.17242v2#page=2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 물체·장면에서 sparse 입력(1장 포함) → 새 시점, GS-LRM과 비교 | 확대해서 보라고 캡션이 권함 | 1장 입력에서도 동작한다(학습은 다시점) |

#### Fig. 3 — 물체 정성 비교, 512 해상도 ([원문 보기](https://arxiv.org/html/2410.17242v2#S4.F3), [PDF p.7](https://arxiv.org/pdf/2410.17242v2#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 입력 4장 → Triplane-LRM, GS-LRM, LVSM encoder-decoder, decoder-only | 다섯 예시: floater, 흐림, 작은 구멍, 얇은 구조, 고주파 텍스처 | decoder-only가 얇은 구조·작은 구멍·텍스처를 가장 잘 살린다. 3D 표현이 없으니 "floater"라는 개념 자체가 없다 |

#### Fig. 4 — 장면 정성 비교 ([원문 보기](https://arxiv.org/html/2410.17242v2#S4.F4), [PDF p.8](https://arxiv.org/pdf/2410.17242v2#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| RealEstate10K에서 pixelSplat, MVSplat, GS-LRM, LVSM 두 변형 비교 | GT와 가장 가까운 것을 찾기 | **specular 반사**를 더 사실적으로 재현한다고 저자가 강조. 명시적 3D 방법은 반사를 기하로 잘못 굽는 경향이 있는데, LVSM은 그런 제약이 없다(ABO에서 이득이 더 큰 이유로 "까다로운 재질"을 듦) |

#### Fig. 5 — 입력 장수에 대한 zero-shot 일반화 ([원문 보기](https://arxiv.org/html/2410.17242v2#S4.F8), [PDF p.10](https://arxiv.org/pdf/2410.17242v2#page=10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| GSO에서 입력 장수(1장~10장 이상)에 따른 PSNR. 모든 모델은 입력 4장으로만 학습 | x축 입력 장수, y축 PSNR, 선 = GS-LRM / encoder-decoder / decoder-only | decoder-only만 입력이 늘수록 계속 좋아진다. encoder-decoder와 GS-LRM은 8장을 넘으면 떨어진다(고정 크기 표현의 압축 한계). 1장 입력 결과가 일부 4장 입력 baseline보다 낫다. 그래프의 개별 수치는 본문에 없어 **원문 미확인** |

#### Fig. 6 — 입력 장수별 렌더링 FPS ([원문 보기](https://arxiv.org/html/2410.17242v2#S4.F8), [PDF p.10](https://arxiv.org/pdf/2410.17242v2#page=10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 물체 256×256에서 "디코딩"(latent 또는 입력 → 새 시점) FPS | x축 입력 장수, y축 FPS | encoder-decoder는 입력 장수와 무관하게 일정(latent 고정 길이). decoder-only는 token이 입력 장수에 비례해 늘고 attention이 제곱으로 커져 느려진다. 구체 FPS 값은 본문에 없어 **원문 미확인** |

#### Fig. 9 — attention mask 시각화 (부록, [원문 보기](https://arxiv.org/html/2410.17242v2#A1.F11), [PDF p.20](https://arxiv.org/pdf/2410.17242v2#page=20))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| ablation(Table 3) 각 설계의 등가 attention mask. 초록 = latent/입력 token 열, 파랑 = 출력 patch token 열 | mask가 채워진 영역 = 서로 볼 수 있는 token 쌍 | 출력 patch끼리도 서로 attention하는 것(joint prediction)과 latent가 decoder에서 갱신되는 것이 성능의 핵심. SRT식 cross-attention decoder는 둘 다 막는다 |

**실패 사례**: (1) **안 보인 영역**: 결정론적 모델이라 생성(hallucination)을 하지 못하고, 3D 기반 결정론적 방법이 흐릿해지는 것과 달리 LVSM은 **고정 패턴의 노이즈·깜빡임**을 만든다(부록 A.7, 영상 예시는 프로젝트 페이지). (2) **해상도·종횡비**: 학습과 다른 해상도·종횡비에서 품질 저하. 예: 512×512로 학습하고 512×960을 넣으면 중앙은 좋지만 학습 종횡비를 넘는 좌우 가장자리가 흐려진다(center crop 학습 탓, Plücker ray 밀도 차이). (3) 논문 본문 그림에는 실패 사례 Figure가 없고 프로젝트 페이지 영상으로만 제시된다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

RealEstate10K, 2-view, 256 해상도, PSNR (Table 1 오른쪽):

```mermaid
xychart-beta
    title "Table 1 RealEstate10K PSNR (dB)"
    x-axis ["pixelNeRF", "GPNR", "Du et al.", "pixelSplat", "MVSplat", "GS-LRM", "LVSM Enc-Dec", "LVSM Dec-only"]
    y-axis "PSNR (dB)" 18 --> 31
    bar [20.43, 24.11, 24.78, 26.09, 26.39, 28.10, 28.58, 29.67]
```

RealEstate10K LPIPS (Table 1, **낮을수록 좋음**):

```mermaid
xychart-beta
    title "Table 1 RealEstate10K LPIPS (lower is better)"
    x-axis ["pixelNeRF", "GPNR", "Du et al.", "pixelSplat", "MVSplat", "GS-LRM", "LVSM Enc-Dec", "LVSM Dec-only"]
    y-axis "LPIPS" 0 --> 0.6
    bar [0.550, 0.255, 0.213, 0.136, 0.128, 0.114, 0.114, 0.098]
```

GSO, 입력 4장, Res-512, PSNR (Table 1 왼쪽):

```mermaid
xychart-beta
    title "Table 1 GSO Res-512 PSNR (dB)"
    x-axis ["Triplane-LRM", "GS-LRM", "LVSM Enc-Dec", "LVSM Dec-only"]
    y-axis "PSNR (dB)" 24 --> 34
    bar [26.54, 30.52, 29.32, 32.36]
```

학습 자원별 RealEstate10K PSNR (4.3절 본문, LVSM 소형 모델 vs 기존 방법):

```mermaid
xychart-beta
    title "RealEstate10K PSNR by training budget (dB)"
    x-axis ["MVSplat", "GS-LRM (64 GPU)", "LVSM-small (1 GPU)", "LVSM 12L (2 GPU)", "LVSM full (64 GPU)"]
    y-axis "PSNR (dB)" 25 --> 30
    bar [26.39, 28.10, 27.66, 28.56, 29.67]
```

### 3.2 핵심 수치 표

Table 1 — 물체 수준 (입력 4장, 목표 10장. PSNR ↑ / SSIM ↑ / LPIPS ↓):

| 방법 | 해상도 | ABO | GSO |
| --- | --- | --- | --- |
| Triplane-LRM (Instant3D) | 512 | 27.50 / 0.896 / 0.093 | 26.54 / 0.893 / 0.064 |
| GS-LRM | 512 | 29.09 / 0.925 / 0.085 | 30.52 / 0.952 / 0.050 |
| LVSM Encoder-Decoder | 512 | 29.81 / 0.913 / 0.065 | 29.32 / 0.933 / 0.052 |
| **LVSM Decoder-Only** | 512 | **32.10 / 0.938 / 0.045** | **32.36 / 0.962 / 0.028** |
| LGM | 256 | 20.79 / 0.813 / 0.158 | 21.44 / 0.832 / 0.122 |
| GS-LRM | 256 | 28.98 / 0.926 / 0.074 | 29.59 / 0.944 / 0.051 |
| LVSM Encoder-Decoder | 256 | 30.35 / 0.923 / 0.052 | 29.19 / 0.932 / 0.046 |
| **LVSM Decoder-Only** | 256 | **32.47 / 0.944 / 0.037** | **31.71 / 0.957 / 0.027** |

Table 1 — 장면 수준 (RealEstate10K, 입력 2장, 256 해상도):

| 방법 | 3D 편향 유형 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | --- | --- | --- | --- |
| pixelNeRF | 볼륨(NeRF) 표현을 예측 + epipolar/plane-sweep류 3D prior | 20.43 | 0.589 | 0.550 |
| GPNR | 논문은 "geometry-free 렌더 함수" 계열로 분류(용량·확장성 부족) | 24.11 | 0.793 | 0.255 |
| Du et al. | 논문에 분류 서술 없음 | 24.78 | 0.820 | 0.213 |
| pixelSplat | 3DGS 표현 + epipolar/plane-sweep류 구조 | 26.09 | 0.863 | 0.136 |
| MVSplat | 3DGS 표현 + epipolar/plane-sweep류 구조 | 26.39 | 0.869 | 0.128 |
| GS-LRM | 3DGS 표현(LRM, 구조 편향은 없음) | 28.10 | 0.892 | 0.114 |
| LVSM Encoder-Decoder | 없음(학습된 1D latent만) | 28.58 | 0.893 | 0.114 |
| **LVSM Decoder-Only** | 없음 | **29.67** | **0.906** | **0.098** |

"3D 편향 유형" 열은 논문 1·2절(서론, Related Work)의 분류를 옮긴 것이다. pixelSplat·MVSplat이 각각 epipolar와 cost volume 중 무엇을 쓰는지는 LVSM 논문이 구분하지 않아 묶어서 적었다(각 리뷰 참고).

저자원 학습(4.3절): LVSM-small(decoder-only 6층, batch 64, A100 80G 1장, 7일) 27.66 / 0.870 / 0.129. decoder-only 12층(batch 64, GPU 2장, 7일) 28.56 / 0.889 / 0.112.

**수치 불일치 메모**: (1) 본문은 Res-512에서 GS-LRM 대비 "ABO 3 dB, GSO 2.8 dB" 향상이라고 쓰지만, Table 1로 계산하면 GSO는 32.36 - 30.52 = **1.84 dB**다(ABO 32.10 - 29.09 = 3.01은 일치, Res-256의 3.5 / 2.2 dB도 표와 일치). 초록의 "1.5~3.5 dB"는 표와 맞는다. (2) GitHub README의 공개 체크포인트 표는 encoder-decoder를 28.60 / 0.893 / 0.114로 적어 논문 Table 1(28.58)과 0.02 dB 다르다(README는 Adobe 원본 체크포인트라고 명시).

### 3.3 Ablation — 무엇이 효과가 있었나

Table 2 — 모델 크기 (GPU 8장, batch 64로 축소 학습. GSO / RealEstate10K PSNR):

| 제거·변경한 구성요소 | 성능 변화 (GSO / RE10K PSNR) | 해석 |
| --- | --- | --- |
| Encoder-Decoder 6 + 18층 (173M) | 26.48 / 28.32 | decoder를 깊게 할수록 좋다 |
| Encoder-Decoder 12 + 12층 (173M) | 25.69 / 27.39 | — |
| Encoder-Decoder 18 + 6층 (173M) | 24.74 / 26.80 | encoder를 깊게 하면 오히려 나쁨. 고정 latent로 압축하는 과정 자체가 병목이라는 해석 |
| Decoder-Only 24층 (171M) | **27.04 / 28.89** | 같은 파라미터 수에서 encoder-decoder보다 우세 |
| Decoder-Only 18층 (128M) | 26.81 / 28.77 | — |
| Decoder-Only 12층 (86M) | 26.11 / 28.61 | — |
| Decoder-Only 6층 (43M) | 24.15 / 27.62 | 층 수를 늘릴수록 단조 증가 → scaling 가능성 |

Table 3 — 구조 설계 (encoder-decoder는 GPU 32장·batch 256·목표 8장으로 축소 학습, GSO PSNR / SSIM / LPIPS. decoder-only는 원 설정, RealEstate10K):

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| Encoder-Decoder (기본) | 28.07 / 0.920 / 0.053 | 기준 |
| SRT식 CNN tokenizer | 27.59 / 0.914 / 0.052 | 학습이 불안정(gradient norm 증가)해져 소폭 하락 |
| decoder에서 latent 갱신 금지 | 26.61 / 0.903 / 0.061 | decoder 파라미터도 장면 표현의 일부로 쓰이는 것이 중요 |
| 출력 patch 독립 예측(per-patch) | 26.27 / 0.897 / 0.072 | 출력 patch끼리 서로 보는 joint prediction이 중요 |
| 순수 cross-attention decoder(SRT식) | 24.60 / 0.876 / 0.085 | **가장 큰 하락**. 위 두 메커니즘을 모두 잃음 |
| Decoder-Only (기본, RE10K) | 29.67 / 0.906 / 0.098 | 기준 |
| Decoder-Only + per-patch 예측 | 28.98 / 0.897 / 0.103 | -0.7 dB. decoder-only에서도 joint prediction이 중요 |

학습 안정성(4.2절): 일반 transformer 층으로는 gradient 폭발로 학습이 깨졌고, **QK-Norm**을 넣어야 안정됐다. gradient norm 5.0 초과 step은 건너뛰고 1.0 clipping을 함께 쓴다.

## 4. 방법 핵심

- **입력/출력**: 포즈·intrinsics를 아는 N장 RGB(물체 4장, 장면 2장으로 학습, 추론 시 1장~10장 이상) + 목표 카메라 → 목표 시점 RGB 이미지. 깊이·메시·점군 등 3D 출력은 **없다.**
- **백본**: 순수 transformer(bias 없는 Linear·LayerNorm, QK-Norm), patch 8, token 차원 768, 기본 24층. encoder-decoder는 12 + 12층, latent token 3072개. 세부 층 설계는 GS-LRM을 따른다.
- **핵심 아이디어**:
  1. 3D 표현과 렌더링 방정식을 없애고 "입력 token + 목표 ray token → 목표 patch"를 sequence-to-sequence로 학습.
  2. 카메라는 Plücker ray(6채널) 하나로만 표현. 입력에는 RGB와 결합, 목표에는 단독으로.
  3. 모든 블록에서 special mask 없는 full self-attention(출력 patch끼리도 attention).
- **손실 함수**: MSE + lambda·Perceptual(VGG 계열 perceptual loss, Johnson et al. 2016), lambda = 0.5(장면) / 1.0(물체).
- **학습 설정**: A100 64장, GPU당 batch 8(총 512), AdamW(beta 0.9 / 0.95, weight decay 0.05), cosine lr peak 4e-4, warmup 2500. 물체 80k iter(256에서 encoder-decoder 4일 / decoder-only 7일) + 512 fine-tune 10k iter(2.5일), 장면 100k iter(약 3일) + 512 fine-tune 20k iter(3일). FlashAttention-v2(xFormers), gradient checkpointing, bf16. 추론 FPS는 그래프만 있어 수치는 **원문 미확인**.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 3D 편향을 거의 다 없앴는데도 물체·장면 모든 벤치마크 1위, 차이도 큼(+1.5~3.5 dB) | **3D를 내놓지 않는다.** 깊이·표면·메시가 없어 기하 정확도를 잴 수도, 충돌 검사·경로 계획에 쓸 수도 없음 |
| specular·얇은 구조·작은 구멍 같은 "3D 표현이 어려운" 경우에 특히 강함 | 안 보인 영역에서 고정 패턴 노이즈·깜빡임. 생성 모델처럼 채우지도, 3D 방법처럼 흐리게 남기지도 않아 **오류를 알아채기 어려운 형태** |
| 입력 장수에 대해 zero-shot 일반화(decoder-only). 1장 입력도 동작 | 학습과 다른 해상도·종횡비에 약함. 새 카메라에 맞추려면 fine-tune 필요(README도 권고) |
| 1~2 GPU 학습으로도 기존 최고 수준(소형 모델 27.66 / 28.56 dB) | decoder-only는 입력 장수에 따라 계산량이 제곱으로 늘어 느려짐. encoder-decoder는 빠르지만 품질이 낮고 입력이 많으면 오히려 하락 |
| 공식 코드(재구현) + Adobe 원본 체크포인트 공개 | 공개 체크포인트는 **scene-level(RealEstate10K)만**. 물체 수준 가중치는 없음. 코드·가중치 모두 CC BY-NC-SA 4.0(비상업). xFormers 때문에 compute capability 8.0 초과 GPU 필요(README) |

**재현성**: 코드 ☑ (GitHub, Adobe 원본과 다른 재구현이지만 성능이 같다고 저자가 명시, **CC BY-NC-SA 4.0**) · 가중치 ◐ (Hugging Face `coast01/LVSM`: scene-level decoder-only·encoder-decoder, 256과 512 각 2개, **CC BY-NC-SA 4.0**. 물체 수준 가중치 없음) · 데이터 ☑ (RealEstate10K는 pixelSplat 전처리판 링크, Objaverse는 공개이나 렌더 설정은 GS-LRM을 따름).

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **VLA 학습 데이터의 시점 증강.** 우리가 모으는 로봇 데이터는 손목·외부 카메라 영상 + 로봇 상태(즉, 카메라 포즈)를 이미 갖고 있다. LVSM은 "포즈가 있는 몇 장 → 새 포즈의 이미지"를 per-scene 최적화 없이 한 번의 forward로 만든다. 카메라 장착 위치가 조금 다른 로봇, 또는 학습 때 없던 시점에 대한 정책 강건성 실험용 영상을 만드는 데 쓸 수 있다.
  - **카메라 조건화 방식.** Plücker ray token은 우리가 VLA 정책이나 다른 모델에 "카메라 포즈"를 넣을 때 그대로 빌려 쓸 수 있는 단순하고 검증된 표현이다(CAT3D의 raymap과 같은 계열).
  - **저예산 재현성.** 1~2 GPU 소형 설정이 논문에 있어, 우리 데이터(치아 모형 다시점)로 처음부터 학습해 보는 실험이 현실적인 규모다.
- **주의할 점**:
  - **geometry-free의 의미.** LVSM은 이미지만 만든다. 깊이·표면·메시가 없으므로 (a) IOS·CBCT mesh와 직접 비교할 수 없고, (b) 공구-치아 거리, 충돌 회피, 접근 경로 계획처럼 로봇에 필요한 **기하 질의에는 쓸 수 없다.** 3D가 필요하면 2DGS 같은 명시적 복원과 병행해야 한다. 생성된 이미지가 "기하적으로 일관된지"도 따로 검증해야 한다(예: 생성 이미지들로 다시 SfM/복원을 돌려 IOS와 비교).
  - **안 보인 영역의 실패 형태.** 결정론적이라 CAT3D처럼 대놓고 지어내지는 않지만, 안 보인 영역에서 **고정 패턴 노이즈·깜빡임**을 만든다. 구강 내처럼 가려짐이 많은 장면에서는 새 시점의 상당 부분이 이 영역일 수 있다. 진단 목적 시각화에는 부적합하고, 데이터 증강에 쓸 때도 정책이 이런 아티팩트를 학습하지 않도록 관측 범위 안의 시점으로 제한하는 것이 안전하다.
  - **도메인 갭.** 공개 가중치는 RealEstate10K(실내외 부동산 영상) 전용이다. 구강 근접 영상(좁은 FOV, 강한 조명, 젖은 표면 반사)은 완전히 다른 분포라 fine-tune 또는 재학습이 필수다. specular 재현에 강하다는 점은 젖은 치면에 유리할 수 있으나, 이는 우리 데이터로 확인해야 할 가설이다.
  - **카메라 형식 제약.** 학습 해상도(256/512)·정사각 center crop을 벗어나면 가장자리 품질이 떨어진다. 구강 카메라·로봇 카메라의 해상도·종횡비에 맞춘 fine-tune이 필요하다.
  - **라이선스.** 코드·가중치 모두 CC BY-NC-SA 4.0이라 상업 제품에 넣을 수 없다. 연구용 검증과 아이디어 차용(구조는 단순해 자체 구현이 어렵지 않음)으로 한정한다.
  - **속도.** decoder-only는 입력 장수가 늘면 제곱으로 느려진다. 실시간 로봇 루프에 넣을 생각이면 encoder-decoder(입력 장수와 무관한 렌더 속도)를 검토하되 품질 하락을 감수해야 한다.
- **다음 액션**:
  - [ ] 공개 scene-level 체크포인트로 우리 로봇 데이터(손목 카메라 2장 + 포즈)에 zero-shot 추론해 도메인 갭 크기 확인(PSNR/LPIPS, 보류 시점 기준) — 담당자 미정 — 기한 미정
  - [ ] 치아 모형 다시점 데이터로 LVSM-small(1~2 GPU 설정) 학습 → 관측 범위 안 / 밖 시점의 오류 형태 비교 — 담당자 미정 — 기한 미정
  - [ ] VLA 학습에 시점 증강 영상을 넣었을 때 카메라 위치 변화에 대한 정책 강건성이 오르는지 소규모 실험 설계 — 담당자 미정 — 기한 미정
  - [ ] Plücker ray 카메라 조건화를 우리 VLA 입력 설계에 넣는 안 검토 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [pixelSplat (Charatan et al., 2024)](../2024/2024_Charatan_pixelSplat.md) | 비교 대상: RealEstate10K 26.09 dB. 데이터 split과 전처리판을 LVSM이 그대로 사용 |
| [MVSplat (Chen et al., 2024)](../2024/2024_Chen_MVSplat.md) | 비교 대상: 26.39 dB, "1 GPU로 학습한 기존 최고"로 LVSM-small과 비교 |
| [3DGS (Kerbl et al., 2023)](../2023/2023_Kerbl_3DGS.md) · [NeRF (Mildenhall et al., 2020)](../2020/2020_Mildenhall_NeRF.md) | 대조: LVSM이 없애려는 "표현 수준 3D 편향"의 대표 |
| [Mip-NeRF (Barron et al., 2021)](../2021/2021_Barron_MipNeRF.md) · [Instant-NGP (Müller et al., 2022)](../2022/2022_Muller_InstantNGP.md) · [Mip-Splatting (Yu et al., 2024)](../2024/2024_Yu_MipSplatting.md) | 배경: 서론에서 인용한 per-scene 최적화 계열 |
| [Zip-NeRF (Barron et al., 2023)](../2023/2023_Barron_ZipNeRF.md) | 배경: 관련 연구에서 렌더 품질 개선 계열로 인용 |
| [CAT3D (Gao et al., 2024)](../2024/2024_Gao_CAT3D.md) | 대조: 생성형(diffusion) NVS. LVSM 부록 A.6이 직접 비교하며, CAT3D는 공동 생성한 유한 시점에서만 일관성이 보장되고 LVSM은 결정론적이라 무한히 일관된 시점을 만들지만 안 보인 영역은 못 채운다고 정리 |
| [2DGS (Huang et al., 2024)](../2024/2024_Huang_2DGS.md) | 대조: 정반대 극단(기하 정확도 우선, mesh 출력). 로봇 기하 질의에는 2DGS류, 시점 증강에는 LVSM류로 역할 분담 가능 |
| [AnySplat (2025)](./2025_AnySplat.md) | 후속 흐름: 포즈 없는 입력에서 feed-forward 3DGS. LVSM은 포즈가 필요 |
| [LGTM (2026)](../2026/2026_LGTM.md) | 후속 흐름(관계는 해당 리뷰 참고) |
| [EndoNeRF (Wang et al., 2022)](../2022/2022_Wang_EndoNeRF.md) · [Deform3DGS (Yang et al., 2024)](../2024/2024_Yang_Deform3DGS.md) | 의료 응용: 내시경 장면 복원(명시적 3D). geometry-free 방법의 의료 적용과 대비 |
| [DentalSplat (2025)](./2025_DentalSplat.md) · [DentalGS (2026)](../2026/2026_DentalGS.md) | 치과 응용: 구강 사진 기반 3DGS 복원. 명시적 3D가 필요한 치과 응용에서의 기준점 |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../../ios/2022/2022_BenHamadou_Teeth3DS.md) | 참고: IOS mesh 데이터. LVSM은 mesh를 내지 않으므로 직접 비교 불가, 생성 이미지 → 재복원 경로로만 비교 가능 |
