# [pixelSplat] pixelSplat: 3D Gaussian Splats from Image Pairs for Scalable Generalizable 3D Reconstruction

> **한 줄 요약**: 포즈가 있는 이미지 **두 장**만 넣으면 장면별 최적화 없이 한 번의 forward pass로 픽셀 정렬(pixel-aligned) 3D Gaussian을 예측하는 첫 feed-forward 3DGS 방법으로, epipolar transformer로 SfM 포즈의 스케일 모호성을 풀고 "깊이 확률분포 샘플링 + opacity 재매개화"로 Gaussian 위치 학습의 local minima를 피해, RealEstate10k PSNR 26.09(차순위 Du et al. 24.78)를 내면서 렌더링은 차순위보다 약 650배 빠르다(0.002 s/장).

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | David Charatan, Sizhe Lester Li, Andrea Tagliasacchi, Vincent Sitzmann · MIT (Charatan, Li, Sitzmann), Simon Fraser University · University of Toronto (Tagliasacchi) |
| 학회/저널 · 연도 | CVPR 2024 (oral, CVPR 2024 virtual 페이지 기준), pp. 19457–19467. arXiv v1 2023-12, v4 2024-04-04 |
| 링크 | [Paper (CVF)](https://openaccess.thecvf.com/content/CVPR2024/html/Charatan_pixelSplat_3D_Gaussian_Splats_from_Image_Pairs_for_Scalable_Generalizable_CVPR_2024_paper.html) · [Supp (CVF)](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Charatan_pixelSplat_3D_Gaussian_CVPR_2024_supplemental.pdf) · [arXiv](https://arxiv.org/abs/2312.12337) · [arXiv HTML v4](https://arxiv.org/html/2312.12337v4) · [Project](https://davidcharatan.com/pixelsplat) · [Code (MIT)](https://github.com/dcharatan/pixelsplat) · Data: RealEstate10k / ACID (README의 전처리 데이터 링크) |
| 태스크 | Generalizable(feed-forward) Novel View Synthesis: 포즈가 주어진 이미지 쌍 → 3D Gaussian 장면 표현 → 새 시점 실시간 렌더링 |
| 대상 장면 | 실내 부동산 영상(RealEstate10k), 해안·자연 드론 영상(ACID). 두 입력 뷰 사이를 보간하는 시점이 주 대상이며 보이지 않는 영역 생성은 하지 않음 |
| 데이터 | RealEstate10k, ACID(둘 다 YouTube 영상 + SfM 포즈). 256×256 해상도. 분할 크기는 이 논문 본문에 숫자 없음 — 후속 MVSplat 논문 기준 RE10K 학습 67,477 / 테스트 7,289 장면, ACID 11,075 / 1,972 장면 |
| 핵심 지표 | PSNR / SSIM / LPIPS (Table 1, camera-ready): RE10k 26.09 / 0.863 / 0.136, ACID 28.27 / 0.843 / 0.146 · 인코딩 0.102 s + 렌더링 0.002 s · 추론 메모리 3.002 GB · #Gaussians: 뷰당 픽셀마다 1개(M=1) → 256×256 두 장이면 131,072개(환산값) · **카메라 포즈(내·외부 파라미터) 필수** |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#feed-forward-3DGS` `#generalizable-NVS` `#pixel-aligned-Gaussians` `#epipolar-transformer` `#scale-ambiguity` `#reparameterization` `#two-view` `#RealEstate10k` `#ACID`

---

## 1. 3줄 요약

1. **문제** — 3DGS는 실시간 렌더링이 되지만 장면마다 수천 step 최적화가 필요하다. 기존 generalizable NVS(pixelNeRF, GPNR, Du et al.)는 광선마다 수십 번 신경망을 조회하는 light-field/NeRF 방식이라 렌더링이 느리고(1–13 s/장) 학습 메모리도 크며, 명시적 3D 표현도 남지 않는다. 또 Gaussian 위치를 직접 회귀하면 gradient가 국소적이라 local minima에 빠진다.
2. **방법** — (a) DINO 사전학습 ResNet-50 + ViT-B/8 특징을 **epipolar transformer**로 교차 뷰 대응을 찾게 하고, 삼각측량 깊이를 positional encoding으로 넣어 SfM 포즈의 임의 스케일에 맞는 깊이를 학습한다. (b) 픽셀마다 깊이 bucket에 대한 **확률분포**를 예측하고 거기서 위치를 샘플링하며, **opacity = 샘플된 bucket 확률**로 두어 렌더링 손실의 gradient가 확률분포로 흐르게 한다.
3. **결과** — RE10k PSNR 26.09, ACID 28.27로 모든 비교군을 앞서고, 렌더링 0.002 s로 차순위 대비 약 650배 빠르며 학습 메모리도 14.4 GB(256×256 광선 기준)로 가장 적다(Table 1).

## 2. 그림으로 보는 논문

> 그림 링크는 arXiv HTML v4의 figure anchor다. 읽는 순서: Fig. 1(개요) → Fig. 2(스케일 모호성과 epipolar encoder) → Fig. 3(확률적 Gaussian 예측) → Fig. 8(전체 구조) → Fig. 4(예측된 Gaussian·깊이) → Fig. 5(정성 비교) → Fig. 6(attention 시각화) → Fig. 7(ablation·실패 양상).

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 이미지 2장 + 카메라 내·외부 파라미터<br/>256x256, SfM 포즈(스케일 임의)"] --> B["Per-image encoder<br/>DINO ResNet-50 + ViT-B/8<br/>픽셀별 출력 합산"]
    B --> C["Epipolar transformer x2<br/>상대 뷰 epipolar line 샘플과 cross-attention<br/>삼각측량 깊이를 positional encoding"]
    C --> D["Per-image self-attention"]
    D --> E["픽셀별 예측<br/>깊이 bucket 확률 phi (Z개, disparity 공간)<br/>bucket 내 offset delta, 공분산 Sigma, SH 계수"]
    E --> F["깊이 샘플링<br/>z ~ phi, mu = o + d_z * ray"]
    F --> G["Opacity 재매개화<br/>alpha = phi_z<br/>gradient가 확률로 흐름"]
    G --> H["두 뷰의 Gaussian 합집합<br/>뷰당 픽셀마다 M=1개"]
    H --> I["3DGS rasterizer<br/>렌더링 0.002 s"]
    I --> J["새 시점 이미지<br/>MSE + 0.05 LPIPS 학습"]
```

학습 시에는 광선마다 Gaussian 3개를 독립 샘플링하고 opacity를 phi_z / 3으로 나눠 여러 깊이 후보에 동시에 gradient를 준다(부록 B). 두 뷰에서 나온 Gaussian은 융합·중복 제거 없이 단순 합집합이다.

### 2.2 핵심 Figure 해설

#### Fig. 1 — 개요 ([원문 보기](https://arxiv.org/html/2312.12337v4#S1.F1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 이미지 쌍 → 3D Gaussian radiance field → 새 시점 렌더링 | 왼쪽 두 입력, 가운데 Gaussian 집합, 오른쪽 렌더링 | 결과물이 **명시적·편집 가능한 3D 표현**이라는 점이 기존 light-field 계열과의 차이 |

#### Fig. 2 — 스케일 모호성과 epipolar encoder ([원문 보기](https://arxiv.org/html/2312.12337v4#S4.F2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| SfM 포즈는 장면마다 다른 임의 스케일을 갖는다. 왼쪽 픽셀 특징을 오른쪽 epipolar line 위 샘플과 비교하고, 샘플마다 깊이의 positional encoding을 붙인다 | 대응점이 가장 큰 attention 가중치를 받으면 그 샘플의 깊이 인코딩이 픽셀 특징에 실린다 | 단안 깊이 추정으로는 장면별 스케일을 맞출 수 없으므로 **두 뷰 기하**로 스케일을 맞춘다. 깊이 인코딩을 빼면 RE10k PSNR 26.09 → 24.97(Table 2) |

#### Fig. 3 — 확률적 pixel-aligned Gaussian 예측 ([원문 보기](https://arxiv.org/html/2312.12337v4#S4.F3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 픽셀 특징 → 깊이 bucket 확률 phi → 샘플링으로 위치 mu 결정, opacity alpha = 선택된 bucket의 확률 | 샘플링 자체는 미분 불가지만, 렌더링 손실의 opacity gradient를 확률 phi의 gradient로 그대로 쓴다 | 위치 직접 회귀의 local minima 문제를 피하는 핵심 트릭. 빼면 PSNR 24.62, speckling 아티팩트(Fig. 7) |

#### Fig. 8 — 전체 구조 ([원문 보기](https://arxiv.org/html/2312.12337v4#A1.F8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| encoder → epipolar cross-attention → self-attention → Gaussian 파라미터 head | 부록 A의 블록 다이어그램 | 뷰 수가 고정(2 또는 3)인 구조. 뷰를 늘리면 epipolar attention 메모리가 급증(부록 C) |

#### Fig. 4 — 예측된 3D Gaussian과 깊이 지도 ([원문 보기](https://arxiv.org/html/2312.12337v4#S4.F4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 입력 시점에서 줌아웃해 본 Gaussian 집합(위)과 렌더링된 깊이(아래) | GPNR·Du et al.은 3D 표현이 없어 이런 시각화가 불가 | 명시적 3D가 나온다는 시연. 단 보기 좋은 점군을 위해 깊이 정규화 50,000 step 추가 fine-tune을 썼다(본문). 후속 MVSplat은 이 fine-tune 없이는 floater가 많다고 지적 |

#### Fig. 5 — 정성 비교 ([원문 보기](https://arxiv.org/html/2312.12337v4#S5.F5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| RE10k(위)·ACID(아래) 테스트에서 pixelNeRF, GPNR, Du et al., pixelSplat 비교 | 열 = 방법, 행 = 장면. 마지막 행 creek 장면은 분포 밖 예시 | pixelNeRF는 흐리고, GPNR·Du et al.은 구조가 뭉개진다. pixelSplat이 가장 선명하고 분포 밖 장면에서도 덜 무너진다 |

#### Fig. 6 — Epipolar attention 시각화 ([원문 보기](https://arxiv.org/html/2312.12337v4#S5.F6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 왼쪽 광선에 대해 오른쪽 epipolar line 위 attention 가중치 | 밝은 지점이 높은 가중치 | 네트워크가 정답 대응점을 실제로 찾는다는 근거. **텍스처가 있어야** 대응이 잡힌다는 뜻이기도 하다 |

#### Fig. 7 — Ablation 정성 결과 ([원문 보기](https://arxiv.org/html/2312.12337v4#S5.F7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| epipolar transformer 제거 → ghosting, 확률적 샘플링 제거 → speckling, 깊이 정규화 추가 → 거의 변화 없음 | 구성요소별 대표 아티팩트 | 두 핵심 요소가 각각 다른 종류의 실패를 막는다 |

**실패 사례**: (1) 반사 표면이 투명하게 렌더링되는 경우가 많다(본문 5절, Fig. 4 설명부). (2) 학습 분포를 벗어난 시점에서 Gaussian이 billboard처럼 보인다(같은 곳). (3) 두 뷰 Gaussian을 합집합으로만 쓰므로 겹치는 영역에 중복 Gaussian이 생긴다. (4) 두 뷰 모두에서 안 보이는 영역은 생성하지 못한다. (5) 뷰를 늘리면 epipolar attention 메모리가 감당 불가 수준으로 커진다(부록 C, README도 3-view 설정은 GPU 메모리를 많이 쓴다고 경고).

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

RealEstate10k PSNR (Table 1):

```mermaid
xychart-beta
    title "Table 1 RealEstate10k PSNR (dB)"
    x-axis ["pixelNeRF", "GPNR", "Du et al.", "pixelSplat"]
    y-axis "PSNR (dB)" 18 --> 28
    bar [20.43, 24.11, 24.78, 26.09]
```

ACID PSNR (Table 1):

```mermaid
xychart-beta
    title "Table 1 ACID PSNR (dB)"
    x-axis ["pixelNeRF", "GPNR", "Du et al.", "pixelSplat"]
    y-axis "PSNR (dB)" 18 --> 30
    bar [20.97, 25.28, 26.88, 28.27]
```

RealEstate10k LPIPS (Table 1, 낮을수록 좋음):

```mermaid
xychart-beta
    title "Table 1 RealEstate10k LPIPS (lower is better)"
    x-axis ["pixelNeRF", "GPNR", "Du et al.", "pixelSplat"]
    y-axis "LPIPS" 0 --> 0.6
    bar [0.550, 0.255, 0.213, 0.136]
```

학습 메모리 (Table 1, 단일 장면·256×256 광선 기준 GB, 비교군은 저자가 외삽한 값):

```mermaid
xychart-beta
    title "Table 1 Training memory (GB)"
    x-axis ["pixelNeRF", "GPNR", "Du et al.", "pixelSplat"]
    y-axis "GB" 0 --> 4000
    bar [436.7, 3789.9, 314.3, 14.4]
```

### 3.2 핵심 수치 표

Table 1 — 정량 비교와 자원 비용 (arXiv v4 = camera-ready 수치):

| 방법 | RE10k PSNR ↑ | RE10k SSIM ↑ | RE10k LPIPS ↓ | ACID PSNR ↑ | ACID SSIM ↑ | ACID LPIPS ↓ | 인코딩 (s) | 렌더링 (s) | 학습 메모리 (GB) | 추론 메모리 (GB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pixelNeRF | 20.43 | 0.589 | 0.550 | 20.97 | 0.547 | 0.533 | 0.005 | 5.294 | 436.7 | 3.962 |
| GPNR | 24.11 | 0.793 | 0.255 | 25.28 | 0.764 | 0.332 | N/A | 13.340 | 3789.9 | 19.441 |
| Du et al. | 24.78 | 0.820 | 0.213 | 26.88 | 0.799 | 0.218 | 0.016 | 1.309 | 314.3 | 19.604 |
| **pixelSplat** | **26.09** | **0.863** | **0.136** | **28.27** | **0.843** | **0.146** | 0.102 | **0.002** | **14.4** | **3.002** |

- 포즈 필요 여부: 모든 방법이 포즈를 입력으로 받는다. #Gaussians는 표에 없음(M=1 기준 환산 131,072개).
- 속도 측정 GPU 종류는 **원문 미확인**.
- **버전별 수치 차이 주의**: GitHub README에 따르면 camera-ready 전 버그 수정(LPIPS 손실 입력 범위 0–1 → −1–1)과 epipolar transformer 구조 변경 후 재학습해 RE10k 25.89 / 0.858 / 0.142 → 26.09 / 0.863 / 0.136, ACID 28.14 / 0.839 / 0.150 → 28.27 / 0.843 / 0.146로 올랐다. 후속 논문(MVSplat 등)은 **이전 수치 25.89**를 인용하는 경우가 있다.

Table 3 — 입력 뷰 수 (RE10k):

| 설정 | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | --- | --- | --- |
| 2-view | 26.09 | 0.863 | 0.136 |
| 3-view | 28.31 | 0.908 | 0.100 |

### 3.3 Ablation — 무엇이 효과가 있었나

Table 2 (RealEstate10k):

| 제거·변경한 구성요소 | 성능 변화 (PSNR / SSIM / LPIPS) | 해석 |
| --- | --- | --- |
| 전체 모델 | 26.09 / 0.863 / 0.136 | 기준 |
| Epipolar encoder 제거 | 19.89 / 0.639 / 0.295 (−6.20 dB) | **가장 큰 하락**. 스케일 모호성을 못 풀어 ghosting |
| 깊이 positional encoding 제거 | 24.97 / 0.830 / 0.158 (−1.12 dB) | 대응은 찾아도 깊이 값을 특징에 못 실음 |
| 확률적 샘플링 제거(위치 직접 회귀) | 24.62 / 0.828 / 0.171 (−1.47 dB) | local minima → speckling |
| 깊이 정규화 추가 | 25.94 / 0.862 / 0.137 (−0.15 dB) | 렌더링 품질엔 거의 영향 없음. 점군 시각화용 |

## 4. 방법 핵심

- **입력/출력**: 256×256 이미지 2장(3-view 변형도 있음) + 내·외부 파라미터 → 뷰별 픽셀 정렬 Gaussian(평균, 공분산, opacity, SH) 합집합 → 임의 시점 rasterization.
- **백본**: DINO 사전학습 ResNet-50 + ViT-B/8(출력 합산) → epipolar cross-attention 2회 + self-attention.
- **핵심 아이디어**:
  1. Epipolar transformer + 삼각측량 깊이 positional encoding으로 장면별 임의 스케일에 일관된 깊이를 얻는다.
  2. 위치를 회귀하지 않고 disparity 공간 Z개 bucket 위 확률분포에서 샘플링, bucket 내 offset delta로 연속화.
  3. alpha = phi_z 재매개화로 샘플링을 우회해 확률에 gradient 전달.
- **손실 함수**: MSE(처음 150,000 step) → MSE + 0.05 LPIPS. 점군 시각화용으로만 edge-aware 깊이 TV 정규화 50,000 step fine-tune.
- **학습 설정**: 300,000 step, batch 7, 단일 GPU 약 80 GB VRAM(README: A100/H100 80 GB), 장면당 target 4장, Adam. 입력 두 프레임 간격을 150,000 step 동안 25 → 45로 선형 증가. bucket 수 Z와 near/far 값은 본문에 숫자 없음(**원문 미확인**, 코드 config 확인 필요).
- **추론 시간**: 인코딩 0.102 s + 렌더링 0.002 s. 인코딩 한 번 후에는 시점마다 0.002 s라 실시간 자유 시점 탐색이 가능.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| feed-forward 3DGS의 출발점. 두 장으로 0.1 s 안에 명시적 3D 생성, 이후 렌더링은 실시간 | **포즈 필수**. 포즈 추정 실패 시 쓸 수 없음 |
| 확률적 깊이 + 재매개화는 다른 primitive 예측에도 쓸 수 있는 일반 기법 | 256×256 저해상도. 해상도를 올리면 Gaussian 수가 픽셀 수에 비례해 증가 |
| 학습·추론 메모리가 기존 generalizable NeRF 계열보다 훨씬 적음 | 두 뷰 Gaussian 합집합 → 중복, 보이지 않는 영역 생성 불가 |
| 코드·체크포인트 공개(MIT), 버그 수정 이력까지 README에 정리 | 반사 표면이 투명해지고, 분포 밖 시점에서 billboard 아티팩트 |
| ablation이 명확해 어떤 요소가 왜 필요한지 분명 | 뷰 수 확장 시 epipolar attention 메모리 폭증. 깊이(형상)는 추가 정규화 없이는 floater가 많음 |

**재현성**: 코드 ☑ (MIT) · 가중치 ☑ (README Google Drive, camera-ready 체크포인트와 이전 버전 모두) · 데이터 ◐ (RE10k·ACID 전처리본 링크 제공. 원 데이터는 YouTube 영상 기반이라 영상 자체의 이용 조건은 **원문 미확인**). 학습은 80 GB GPU 1장 기준.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **로봇 기구학 포즈와 궁합이 좋다**: pixelSplat은 포즈를 입력으로 요구하는데, 우리는 로봇 관절 엔코더 + hand-eye calibration으로 구강 카메라 포즈를 매 프레임 안다. 텍스처가 적고 젖은 구강 표면에서 SfM이 실패해도 포즈 입력은 확보된다. 게다가 로봇 포즈는 **metric 스케일**이라, 논문이 epipolar encoder로 풀려던 "SfM 스케일 모호성" 문제가 애초에 작아진다.
  - **2장 → 0.1 s 재구성**: 로봇 손목(또는 구강 내) 카메라 두 프레임으로 국소 3D Gaussian을 만들고, 이후 시점 렌더링은 0.002 s라 제어 루프 옆에서 "다른 시점에서 본 화면"을 실시간으로 만들 수 있다.
  - **VLA 관측 증강**: 수집한 로봇 에피소드의 연속 프레임 쌍에서 Gaussian을 만들고, 카메라 포즈를 조금씩 흔들어 새 시점 관측을 렌더링하면 카메라 장착 오차·시점 변화에 강한 VLA 학습 데이터를 늘릴 수 있다. 단 입력 두 뷰 사이 보간 영역에서만 품질이 보장된다.
  - 코드가 MIT라 사내 실험·상용 프로토타입에 법적 부담이 작다.
- **주의할 점**:
  - **도메인 갭이 크다**: 공개 체크포인트는 부동산 실내(RE10k)·자연(ACID) 영상으로만 학습됐다. 구강은 수 cm 이내 근거리, 좁은 baseline, 반복적인 치아 형상, 타액 하이라이트라 zero-shot은 기대하기 어렵다. 체크포인트를 초기값으로 우리 데이터 fine-tuning이 필수이며, 깊이 범위(near/far, disparity bucket)도 구강 작업 거리에 맞게 다시 잡아야 한다.
  - **반사 표면이 투명해지는 실패**(본문 서술)는 젖은 법랑질·금속 보철에 그대로 해당한다. 동축 조명 하이라이트가 시점마다 이동하는 것도 정적 장면 가정에 어긋난다.
  - **Fig. 6처럼 epipolar 대응은 텍스처가 있어야 잡힌다**. 매끈한 치면·점막은 대응이 약해 깊이가 불안정할 수 있다.
  - 256×256 해상도는 치아 경계·변연 같은 미세 구조를 보기에 낮다. 형상 정확도(mm)는 보고되지 않으므로 형상 측정용으로 쓰면 안 되고, 외관 렌더링용으로 한정한다.
  - 학습에 80 GB GPU가 필요하다. 3-view 이상은 메모리가 더 든다.
  - 실무 출발점으로는 같은 입력 조건에서 더 빠르고 형상이 깨끗한 후속 MVSplat이 낫다. pixelSplat은 개념 이해와 비교 기준선으로 쓴다.
- **다음 액션**:
  - [ ] 치아 모형(typodont)을 로봇 장착 카메라로 촬영하고 로봇 포즈를 그대로 넣어 공개 RE10k 체크포인트 zero-shot PSNR/LPIPS 측정(기준선 확보) — 담당자 미정 — 기한 미정
  - [ ] near/far·frame 간격을 구강 작업 거리에 맞게 바꾸고 소규모 fine-tuning 후 개선 폭 확인 — 담당자 미정 — 기한 미정
  - [ ] 하이라이트가 강한 프레임(타액·금속)에서 "투명화" 실패 빈도 기록 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023)](../2023/2023_Kerbl_3DGS.md) | 기반 표현: pixelSplat이 예측하는 primitive와 rasterizer. 3DGS는 장면별 최적화, pixelSplat은 feed-forward |
| [NeRF (Mildenhall et al., ECCV 2020)](../2020/2020_Mildenhall_NeRF.md) | 선행 연구: 장면별 최적화 NVS의 출발점. pixelNeRF 등 generalizable NeRF 비교군의 기반 |
| [MVSplat (Chen et al., ECCV 2024)](2024_Chen_MVSplat.md) | 직접 후속·비교 대상: epipolar attention 대신 plane-sweep cost volume으로 깊이를 구해 RE10K 26.39 dB, 파라미터 10배 감소, 2배 이상 빠름 |
| [AnySplat (Jiang et al., SIGGRAPH Asia 2025)](../2025/2025_AnySplat.md) | 후속: pixelSplat 결론의 "포즈 요구 제거"를 실현. 포즈 없는 다수 뷰 입력 |
| [LGTM (Lao et al., ICLR 2026)](../2026/2026_LGTM.md) | 후속: 픽셀 정렬 Gaussian 수가 해상도 제곱으로 느는 문제를 textured Gaussian으로 해결해 4K까지 확장 |
| [LVSM (Jin et al., 2025)](../2025/2025_Jin_LVSM.md) | 대조: 3D 표현 없이 transformer로 바로 새 시점 이미지를 생성하는 feed-forward NVS |
| [CAT3D (Gao et al., NeurIPS 2024)](../2024/2024_Gao_CAT3D.md) | 대조: pixelSplat이 못 하는 "보이지 않는 영역 생성"을 multi-view diffusion으로 해결 |
| [Mip-Splatting (Yu et al., CVPR 2024)](../2024/2024_Yu_MipSplatting.md) · [2DGS (Huang et al., SIGGRAPH 2024)](../2024/2024_Huang_2DGS.md) | 관련: 3DGS의 aliasing·형상 정확도 개선. LGTM은 2DGS primitive를 사용 |
| [DentalSplat (2025)](../2025/2025_DentalSplat.md) · [DentalGS (2026)](../2026/2026_DentalGS.md) | 치과 도메인 Gaussian splatting 적용 사례. 적은 시점 구강 재구성 관점에서 비교 |
| [EndoNeRF (Wang et al., MICCAI 2022)](../2022/2022_Wang_EndoNeRF.md) · [Deform3DGS (Yang et al., MICCAI 2024)](../2024/2024_Yang_Deform3DGS.md) | 의료 확장: 변형 조직(내시경). pixelSplat은 정적 장면 가정이라 연조직 변형에는 이 계열을 참고 |
