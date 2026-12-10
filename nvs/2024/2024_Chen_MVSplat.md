# [MVSplat] MVSplat: Efficient 3D Gaussian Splatting from Sparse Multi-View Images

> **한 줄 요약**: pixelSplat의 "확률적 깊이 회귀" 대신 multi-view stereo의 **plane-sweep cost volume**으로 픽셀별 깊이를 구해 Gaussian 중심을 놓고, 나머지 Gaussian 파라미터는 함께 예측하는 feed-forward 3DGS로, 사진 손실만으로 학습해 RealEstate10K PSNR 26.39(pixelSplat 25.89 인용값)를 내면서 파라미터는 12.0M으로 약 10배 적고 추론은 0.044 s(22 fps)로 2배 이상 빠르며, 다른 데이터셋으로의 zero-shot 일반화도 더 좋다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Yuedong Chen(교신), Haofei Xu, Chuanxia Zheng, Bohan Zhuang, Marc Pollefeys, Andreas Geiger, Tat-Jen Cham, Jianfei Cai · Monash University, ETH Zurich, University of Tübingen(Tübingen AI Center), VGG University of Oxford, Microsoft, Nanyang Technological University (저자별 소속 대응은 arXiv HTML에서 확인 못 함) |
| 학회/저널 · 연도 | ECCV 2024 (LNCS, DOI 10.1007/978-3-031-72664-4_21). GitHub README에 "ECCV 2024 Oral" 표기. arXiv v1 2024-03, v2 2024-07-18 |
| 링크 | [Paper (ECVA)](https://ecva.net/papers/eccv_2024/papers_ECCV/html/3187_ECCV_2024_paper.php) · [arXiv](https://arxiv.org/abs/2403.14627) · [arXiv HTML v2](https://arxiv.org/html/2403.14627v2) · [Project](https://donydchen.github.io/mvsplat) · [Code (MIT)](https://github.com/donydchen/mvsplat) · Data: RealEstate10K / ACID / DTU (README 전처리 안내, pixelSplat과 동일 형식) |
| 태스크 | Generalizable(feed-forward) Novel View Synthesis: 포즈가 있는 sparse multi-view(주로 2장) → 3D Gaussian → 새 시점 렌더링 |
| 대상 장면 | 실내 부동산(RealEstate10K), 실외 자연(ACID), zero-shot으로 물체 중심 근거리 장면(DTU) |
| 데이터 | RealEstate10K 학습 67,477 / 테스트 7,289 장면 · ACID 학습 11,075 / 테스트 1,972 장면 · DTU 검증 16장면 × 새 시점 4장(cross-dataset 평가 전용) · 256×256 |
| 핵심 지표 | PSNR / SSIM / LPIPS (Table 1): RE10K 26.39 / 0.869 / 0.128, ACID 28.25 / 0.843 / 0.144 · 추론(인코딩+렌더링) 0.044 s = 22 fps · 파라미터 12.0M · #Gaussians = H×W×K(256×256 두 장이면 131,072개, 환산값) · **카메라 포즈 필수** |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#feed-forward-3DGS` `#cost-volume` `#plane-sweep` `#multi-view-stereo` `#sparse-view` `#generalizable-NVS` `#cross-dataset` `#RealEstate10K` `#ACID` `#DTU`

---

## 1. 3줄 요약

1. **문제** — pixelSplat은 단일 뷰 특징에서 깊이 확률분포를 회귀하므로 깊이(=Gaussian 위치) 추정이 모호하고, 그 결과 형상에 floater가 많으며(깊이 정규화 fine-tune이 별도로 필요), 모델이 125.4M으로 무겁고 학습 분포 밖 데이터셋으로 일반화가 약하다.
2. **방법** — 뷰 간 특징을 multi-view Transformer로 교환한 뒤, 깊이 후보 128개에 대해 상대 뷰 특징을 warp해 **plane-sweep cost volume**(특징 상관)을 만들고, 2D U-Net으로 정제한 뒤 softmax 가중 평균으로 깊이를 얻어 Gaussian 중심으로 역투영한다. opacity는 매칭 신뢰도(softmax 최댓값)에서, 공분산·색은 특징+cost volume+이미지에서 예측한다.
3. **결과** — RE10K PSNR 26.39로 pixelSplat(25.89 인용값)·MuRF(26.10)를 앞서고, 0.044 s / 12.0M으로 가장 빠르고 가볍다(Table 1). RE10K로 학습해 DTU zero-shot에서 pixelSplat 12.89 → MVSplat 13.94 dB(Table 2).

## 2. 그림으로 보는 논문

> 그림 링크는 arXiv HTML v2의 figure anchor다. 읽는 순서: Fig. 2(파이프라인) → Fig. 1(pixelSplat 대비 요약) → Fig. 3(정성 비교) → Fig. 4(형상 비교) → Fig. 5(cross-dataset) → Fig. 6(ablation 오차 지도) → Fig. B(실패 사례).

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 포즈가 있는 K장<br/>보통 2장, 256x256"] --> B["Shallow ResNet CNN<br/>residual 6블록, 1/4 다운샘플"]
    B --> C["Multi-view Transformer<br/>self + cross-attention 6층<br/>Swin식 local window 2x2"]
    C --> D["Plane-sweep cost volume<br/>역깊이 균등 128개 후보<br/>상대 뷰 특징 warp 후 내적 / sqrt(C)<br/>뷰 평균이라 K 가변"]
    D --> E["Cost volume 정제<br/>2D U-Net, 최저 해상도 cross-view attention 3층<br/>residual 예측"]
    E --> F["깊이 = softmax 가중 평균<br/>+ 경량 U-Net 깊이 정제"]
    F --> G["Gaussian 중심<br/>깊이 역투영 후 world 좌표에서 합침"]
    E --> H["opacity<br/>매칭 신뢰도(softmax 최댓값) → conv 2층"]
    C --> I["공분산(scale, quaternion) + SH 색<br/>특징 + cost volume + 이미지 → conv 2층"]
    G --> J["픽셀마다 Gaussian 1개<br/>총 H x W x K"]
    H --> J
    I --> J
    J --> K["3DGS rasterizer<br/>렌더링 약 0.0015 s"]
    K --> L["새 시점 이미지<br/>L2 + 0.05 LPIPS, 깊이 GT 없음"]
```

핵심은 "깊이를 회귀(추측)하지 않고 **뷰 간 매칭으로 측정**한다"는 것이다. cost volume은 뷰 수 평균을 쓰므로 입력 뷰 수를 바꿔도 같은 모델이 동작한다(DTU 3-view 결과가 그 예).

### 2.2 핵심 Figure 해설

#### Fig. 2 — MVSplat 개요 ([원문 보기](https://arxiv.org/html/2403.14627v2#S2.F2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Transformer 특징 → 뷰별 plane-sweep cost volume → U-Net 정제·깊이 예측 → 역투영 → rasterization | 왼쪽에서 오른쪽으로 흐름. 깊이 경로와 Gaussian 속성 경로가 cost volume을 공유 | 기하 단서(cost volume)가 **깊이와 opacity 모두**의 근거가 된다. 매칭이 확실한 곳은 opacity가 높다 |

#### Fig. 1 — pixelSplat 대비 요약 ([원문 보기](https://arxiv.org/html/2403.14627v2#S0.F1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 같은 입력에서 pixelSplat과 MVSplat의 렌더링·형상 비교 | 외관과 Gaussian 형상을 나란히 | 파라미터 10배 감소, 추론 2배 이상 빠름, 형상이 더 깨끗함 |

#### Fig. 3 — SOTA 정성 비교 ([원문 보기](https://arxiv.org/html/2403.14627v2#S4.F3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 위 세 줄 RE10K(실내), 마지막 줄 ACID(실외)에서 pixelNeRF·GPNR·AttnRend·MuRF·pixelSplat·MVSplat 비교 | 열 = 방법. 가려진 영역·가장자리·얇은 구조를 비교 | cost volume 덕분에 어려운 영역(시점 차가 큰 부분)에서 MVSplat이 가장 정확하다 |

#### Fig. 4 — 3D Gaussian과 깊이 지도 비교 ([원문 보기](https://arxiv.org/html/2403.14627v2#S4.F4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 줌아웃한 Gaussian(위)과 두 참조 뷰 깊이(아래), 둘 다 추가 fine-tune 없음 | pixelSplat은 floater가 뚜렷, MVSplat은 깔끔 | **사진 손실만으로** 깨끗한 형상이 나온다. pixelSplat은 같은 수준을 위해 깊이 정규화 50,000 step이 더 필요했다(본문) |

#### Fig. 5 — Cross-dataset 일반화 ([원문 보기](https://arxiv.org/html/2403.14627v2#S4.F5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| RE10K로만 학습한 모델을 ACID(실외)·DTU(물체 중심)에 fine-tune 없이 적용 | pixelSplat은 흐리고 아티팩트가 많고, MVSplat은 구조를 유지 | 특징 "외관"이 아닌 뷰 간 **상대 유사도**에 의존하므로 분포 변화에 덜 민감하다. 단 DTU 절대 PSNR은 둘 다 14 dB 미만(Table 2)으로 낮다 |

#### Fig. 6 — Ablation 오차 지도 ([원문 보기](https://arxiv.org/html/2403.14627v2#S4.F6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| base, w/o cost volume, w/o cross-attn, w/o U-Net, base+refine의 렌더링과 색 오차 지도 | 오차 지도가 밝을수록 틀림 | cost volume 제거 시 오차가 가장 크다 |

#### Fig. B — 실패 사례 ([원문 보기](https://arxiv.org/html/2403.14627v2#Pt0.A1.F2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 유리·창문 같은 non-Lambertian·반사 표면에서 렌더링 오류 | 반사 영역 주변의 왜곡 | 매칭 기반 깊이는 **반사가 시점마다 달라지면** 틀린다. 젖은 치면·금속 보철에 직접 해당 |

**실패 사례**: (1) 반사·non-Lambertian 표면(Fig. B). (2) RE10K만으로 학습해 in-the-wild 다양성이 부족(결론). (3) DTU zero-shot PSNR 13.94로, 물체 중심 근거리 장면으로의 도메인 이동은 여전히 크다(Table 2). (4) 저자 스스로 안전이 중요한 실제 환경(예: 자율주행 합성 데이터)에서 결과가 불안정할 수 있다고 언급.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

RealEstate10K PSNR (Table 1):

```mermaid
xychart-beta
    title "Table 1 RealEstate10K PSNR (dB)"
    x-axis ["pixelNeRF", "GPNR", "AttnRend", "MuRF", "pixelSplat", "MVSplat"]
    y-axis "PSNR (dB)" 18 --> 28
    bar [20.43, 24.11, 24.78, 26.10, 25.89, 26.39]
```

추론 시간 (Table 1, 인코딩+렌더링, 초 — 빠른 세 방법만; pixelNeRF 5.299, GPNR 13.340, AttnRend 1.325는 축 밖):

```mermaid
xychart-beta
    title "Table 1 Inference time (s), lower is better"
    x-axis ["MuRF", "pixelSplat", "MVSplat"]
    y-axis "seconds" 0 --> 0.2
    bar [0.186, 0.104, 0.044]
```

모델 파라미터 (Table 1, 백만):

```mermaid
xychart-beta
    title "Table 1 Parameters (M)"
    x-axis ["pixelNeRF", "GPNR", "AttnRend", "MuRF", "pixelSplat", "MVSplat"]
    y-axis "Params (M)" 0 --> 130
    bar [28.2, 9.6, 125.1, 5.3, 125.4, 12.0]
```

Cross-dataset zero-shot, RE10K 학습 → DTU PSNR (Table 2):

```mermaid
xychart-beta
    title "Table 2 RE10K to DTU zero-shot PSNR (dB)"
    x-axis ["pixelSplat", "MVSplat"]
    y-axis "PSNR (dB)" 10 --> 16
    bar [12.89, 13.94]
```

### 3.2 핵심 수치 표

Table 1 — RE10K·ACID (2-view, 256×256). 시간 = 인코딩 + 렌더링:

| 방법 | 시간 (s) ↓ | 파라미터 (M) | RE10K PSNR ↑ | RE10K SSIM ↑ | RE10K LPIPS ↓ | ACID PSNR ↑ | ACID SSIM ↑ | ACID LPIPS ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pixelNeRF | 5.299 | 28.2 | 20.43 | 0.589 | 0.550 | 20.97 | 0.547 | 0.533 |
| GPNR | 13.340 | 9.6 | 24.11 | 0.793 | 0.255 | 25.28 | 0.764 | 0.332 |
| AttnRend | 1.325 | 125.1 | 24.78 | 0.820 | 0.213 | 26.88 | 0.799 | 0.218 |
| MuRF | 0.186 | 5.3 | 26.10 | 0.858 | 0.143 | 28.09 | 0.841 | 0.155 |
| pixelSplat | 0.104 | 125.4 | 25.89 | 0.858 | 0.142 | 28.14 | 0.839 | 0.150 |
| **MVSplat** | **0.044** | 12.0 | **26.39** | **0.869** | **0.128** | **28.25** | **0.843** | **0.144** |

- pixelSplat 수치(25.89 / 28.14)는 pixelSplat **camera-ready 이전** 값이다. pixelSplat camera-ready(재학습) 값은 RE10K 26.09 / 0.863 / 0.136, ACID 28.27 / 0.843 / 0.146이라, ACID PSNR은 실제로는 pixelSplat(28.27)이 MVSplat(28.25)과 사실상 같다. RE10K에서는 MVSplat이 여전히 0.3 dB 앞선다.
- 시간 측정 GPU 종류는 **원문 미확인**(학습은 A100 1장). 표 캡션: 3DGS 계열의 렌더링 자체는 약 500 FPS.
- 모든 방법이 포즈를 입력으로 받는다.

Table 2 — Cross-dataset (RE10K 학습, fine-tune 없음):

| 방법 | ACID PSNR ↑ | ACID SSIM ↑ | ACID LPIPS ↓ | DTU PSNR ↑ | DTU SSIM ↑ | DTU LPIPS ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| pixelSplat | 27.64 | 0.830 | 0.160 | 12.89 | 0.382 | 0.560 |
| **MVSplat** | **28.15** | **0.841** | **0.147** | **13.94** | **0.473** | **0.385** |

DTU 3-view 입력(본문): MVSplat 14.30 / 0.508 / 0.371, pixelSplat 12.52 / 0.367 / 0.585.

부록 표 요약:

| 표 | 비교 | 결과 (PSNR / SSIM / LPIPS) |
| --- | --- | --- |
| Table A | pixelSplat 깊이를 MVSplat cost volume 깊이로 교체 | 25.89 / 0.858 / 0.142 → 26.63 / 0.875 / 0.122 (cost volume 자체의 효과) |
| Table B | 백본 Transformer: epipolar vs Swin | epipolar 0.055 s, 26.09 / 0.865 / 0.133 · Swin 0.038 s, 26.12 / 0.864 / 0.133 |
| Table C | 픽셀당 Gaussian 1개 vs 3개 | 1개 0.0015 s, 26.39 / 0.869 / 0.128 · 3개 0.0023 s, 26.54 / 0.872 / 0.127 |
| Table D | 백본 초기화 | UniMatch init 300K 26.39 · random init 300K 26.01 · random init 450K 26.29 |

### 3.3 Ablation — 무엇이 효과가 있었나

Table 3 (RE10K):

| 제거·변경한 구성요소 | 성능 변화 (PSNR / SSIM / LPIPS) | 해석 |
| --- | --- | --- |
| base + 깊이 정제(최종) | 26.39 / 0.869 / 0.128 | 기준 |
| base(깊이 정제 U-Net 없음) | 26.12 / 0.864 / 0.133 (−0.27 dB) | 깊이 정제는 소폭 개선 |
| w/o cost volume | 22.83 / 0.753 / 0.197 (base 대비 −3.29 dB) | **가장 큰 하락**. 핵심 구성요소 |
| w/o cross-view attention | 25.19 / 0.852 / 0.152 (−0.93 dB) | 학습 후반 과적합(Fig. A) |
| w/o cost volume 정제 U-Net | 25.45 / 0.847 / 0.150 (−0.67 dB) | cost volume 정제가 매칭 모호성 해소에 기여 |

## 4. 방법 핵심

- **입력/출력**: 포즈가 있는 K장(실험은 주로 2장, DTU에서 3장) 256×256 → 픽셀마다 Gaussian 1개(중심, opacity, 공분산, SH 색) → rasterization.
- **백본**: 얕은 ResNet형 CNN + 6층 multi-view Transformer(Swin식 local window attention). UniMatch 사전학습 가중치로 초기화.
- **핵심 아이디어**:
  1. 깊이 후보 128개, 역깊이 균등 샘플링의 plane-sweep cost volume(특징 내적 / sqrt(C), 뷰 평균).
  2. cost volume 정제 U-Net(채널 128, 최저 해상도 cross-view attention 3층) + 깊이 정제 U-Net.
  3. opacity를 매칭 신뢰도에서 예측 — 매칭이 애매한 곳은 자연히 투명해진다.
- **손실 함수**: L2(가중치 1) + LPIPS(가중치 0.05). 깊이 GT 미사용.
- **학습 설정**: A100(80 GB) 1장, 300,000 iteration, Adam, batch 14(장면당 입력 2 + target 4). 학습 중 입력 프레임 간격을 점진적으로 늘림. near/far: RE10K·ACID 1–100, DTU 2.125–4.525.
- **추론 시간**: 인코더 0.043 s + 렌더링 0.0015 s, 합계 0.044 s(22 fps).

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| cost volume으로 깊이를 "측정"해 형상이 깨끗하고 사진 손실만으로 학습 가능 | **포즈 필수**. 포즈 오차가 cost volume을 직접 망친다 |
| 12.0M 파라미터, 0.044 s(22 fps)로 경량·고속 | 256×256 저해상도, 픽셀당 Gaussian이라 해상도 상승 시 Gaussian 수 급증 |
| 뷰 수 가변(cost volume 뷰 평균), 3-view에서 추가 학습 없이 개선 | 반사·non-Lambertian 표면에서 실패(Fig. B) |
| cross-dataset 일반화가 pixelSplat보다 좋다(ACID·DTU) | DTU zero-shot 절대 성능은 낮다(PSNR 13.94). 근거리 물체 장면엔 재학습 필요 |
| 코드·가중치 공개(MIT), A100 1장으로 학습 가능. 후속(DepthSplat, MVSplat360, PanSplat)의 기반 | 깊이 범위(near/far)를 데이터셋마다 수동 설정해야 함 |

**재현성**: 코드 ☑ (MIT) · 가중치 ☑ (README Google Drive, ablation 모델 포함) · 데이터 ◐ (RE10K·ACID·DTU 전처리 안내. 원 데이터 이용 조건은 **원문 미확인**). README는 후속 연구로 DepthSplat(CVPR 2025, 최대 12뷰), MVSplat360(NeurIPS 2024), PanSplat(CVPR 2025, 최대 4K)을 안내.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **로봇 포즈 + cost volume은 구강 sparse-view 재구성의 가장 현실적인 출발점**이다. 로봇 기구학으로 얻은 metric 포즈를 그대로 넣으면 plane-sweep의 깊이 후보를 실제 mm 단위 작업 거리 범위로 정할 수 있다(near/far를 DTU처럼 좁게 설정). 데이터셋별 near/far가 1–100(RE10K)과 2.125–4.525(DTU)로 다르다는 점이 바로 "작업 거리에 맞춰 범위를 다시 잡아야 한다"는 근거다.
  - **실시간성**: 2장 → 0.044 s(22 fps, 256×256)라 로봇 제어 주기 근처에서 매 스텝 국소 3D를 갱신할 수 있다. 픽셀당 깊이도 함께 나오므로 깊이 센서 없는 구강 카메라의 보조 깊이 추정기로도 시험할 수 있다(단 정확도는 우리 데이터로 검증 필요).
  - **opacity = 매칭 신뢰도**: 매칭이 안 되는 반사·무텍스처 영역이 자동으로 투명해진다. 이 신뢰도를 "재구성 불확실 영역" 마스크로 써서 로봇 경로 계획에서 배제하는 안전 장치로 응용할 수 있다.
  - **VLA 관측 증강**: 에피소드 프레임 쌍으로 Gaussian을 만들고 카메라 포즈를 소폭 흔들어 렌더링하면, 카메라 장착 오차·시점 변화에 강한 VLA 학습 관측을 저비용으로 늘릴 수 있다. 0.044 s라 대량 증강도 부담이 적다.
  - 코드·가중치 MIT, A100 1장 학습 → 우리 데이터 fine-tuning 비용이 감당 가능하다.
- **주의할 점**:
  - **도메인 갭**: 공개 가중치는 RE10K(실내 부동산) 학습. 물체 중심 근거리 DTU로만 옮겨도 PSNR 13.94다. 구강은 그보다 더 근거리·좁은 baseline·반복 형상이라 **zero-shot은 기준선 측정용**이고, 실사용은 우리 구강 데이터 fine-tuning이 전제다. fine-tuning 데이터는 "포즈가 정확한 다시점 구강 이미지"여야 하므로 로봇 수집 시 hand-eye calibration 품질 관리가 곧 데이터 품질이다.
  - **반사(Fig. B)**: 젖은 법랑질·타액·금속 보철은 시점마다 하이라이트가 바뀌어 cost volume 매칭이 틀린다. 동축 조명이면 더 심하다. 편광 필터·하이라이트 마스킹 검토.
  - **무텍스처 표면**: 매끈한 치면·점막은 특징 매칭이 약하다. 깊이 정확도(mm)는 논문에서 보고되지 않았으므로 형상 측정 용도로는 IOS/CBCT와 별도 검증이 필요하다.
  - **변형**: 혀·볼·연조직 움직임은 다루지 않는다(정적 장면 가정). 두 프레임 시간 간격을 짧게 유지해야 한다.
  - 256×256은 치아 변연·미세 균열을 보기엔 낮다. 고해상도가 필요하면 LGTM 같은 textured Gaussian 확장이나 후속 PanSplat을 검토.
- **다음 액션**:
  - [ ] 치아 모형을 로봇 장착 카메라로 촬영해 로봇 포즈 입력 + 공개 RE10K 가중치 zero-shot PSNR/LPIPS·깊이 오차 측정(pixelSplat과 같은 프로토콜로 나란히) — 담당자 미정 — 기한 미정
  - [ ] near/far를 구강 작업 거리로 바꾸고 모형 데이터로 fine-tuning, zero-shot 대비 개선 폭과 필요한 장면 수 추정 — 담당자 미정 — 기한 미정
  - [ ] 매칭 신뢰도(opacity) 지도를 하이라이트·무텍스처 영역과 비교해 "불확실 영역 마스크"로 쓸 수 있는지 확인 — 담당자 미정 — 기한 미정
  - [ ] VLA 에피소드 일부에 시점 증강 렌더링을 적용해 정책 성능 변화를 소규모로 측정 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [pixelSplat (Charatan et al., CVPR 2024)](2024_Charatan_pixelSplat.md) | 직접 선행·주 비교 대상: 같은 문제 설정(포즈 있는 2장, RE10K/ACID). 깊이를 확률 회귀 → MVSplat은 cost volume으로 교체 |
| [3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023)](../2023/2023_Kerbl_3DGS.md) | 기반 표현과 CUDA rasterizer |
| [NeRF (Mildenhall et al., ECCV 2020)](../2020/2020_Mildenhall_NeRF.md) | 선행: 비교군 pixelNeRF·MuRF 등 generalizable NeRF의 기반 |
| [AnySplat (Jiang et al., SIGGRAPH Asia 2025)](../2025/2025_AnySplat.md) | 후속 방향: 포즈 없이 다수 뷰를 받는 feed-forward 3DGS(VGGT 기반) |
| [LGTM (Lao et al., ICLR 2026)](../2026/2026_LGTM.md) | 후속: 같은 계열(DepthSplat, NoPoSplat 등)에 textured Gaussian을 붙여 4K까지 확장 |
| [LVSM (Jin et al., 2025)](../2025/2025_Jin_LVSM.md) | 대조: 3D 귀납 편향(cost volume 등) 없이 transformer로 직접 렌더링 |
| [CAT3D (Gao et al., NeurIPS 2024)](../2024/2024_Gao_CAT3D.md) | 대조: 보이지 않는 영역을 diffusion으로 생성. MVSplat은 보간 영역만 |
| [2DGS (Huang et al., SIGGRAPH 2024)](../2024/2024_Huang_2DGS.md) · [Mip-Splatting (Yu et al., CVPR 2024)](../2024/2024_Yu_MipSplatting.md) | 관련: 형상 정확도·anti-aliasing 개선 primitive |
| [DentalSplat (2025)](../2025/2025_DentalSplat.md) · [DentalGS (2026)](../2026/2026_DentalGS.md) | 치과 도메인 Gaussian splatting 적용. 적은 시점 구강 재구성 비교 대상 |
| [EndoNeRF (Wang et al., MICCAI 2022)](../2022/2022_Wang_EndoNeRF.md) · [Deform3DGS (Yang et al., MICCAI 2024)](../2024/2024_Yang_Deform3DGS.md) | 의료 확장: 변형 연조직 재구성. MVSplat의 정적 장면 가정을 보완 |
