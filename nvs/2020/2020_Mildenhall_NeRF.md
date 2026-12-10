# [NeRF] NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis

> **한 줄 요약**: 장면을 "3D 위치 + 시선 방향 → 밀도·색"을 출력하는 MLP 하나(가중치 5 MB)로 표현하고, 미분 가능한 volume rendering으로 사진과의 오차만 줄여 장면별로 최적화했더니, Realistic Synthetic 360°에서 PSNR 31.01로 기존 최고(Neural Volumes 26.05)를 크게 앞섰다. 대신 장면 하나 학습에 V100 1–2일, 한 장 렌더링에 약 30초가 걸린다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Ben Mildenhall, Pratul P. Srinivasan\*, Matthew Tancik\* (\* "Authors contributed equally", arXiv HTML 표기 기준. Mildenhall 포함 여부는 PDF에서 **원문 미확인**), Jonathan T. Barron, Ravi Ramamoorthi, Ren Ng · UC Berkeley, Google Research, UC San Diego |
| 학회/저널 · 연도 | ECCV 2020 (oral, arXiv comments 기준). arXiv v1 2020-03-19, v2 2020-08-03 |
| 링크 | [Paper (ECVA PDF)](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123460392.pdf) · [arXiv](https://arxiv.org/abs/2003.08934) · [arXiv HTML](https://arxiv.org/html/2003.08934v2) · [Project](https://www.matthewtancik.com/nerf) · [Code (TensorFlow, MIT)](https://github.com/bmild/nerf) · [Data (Google Drive, README 링크)](https://drive.google.com/drive/folders/1cK3UDIJqKAAm7zyrxRYVFJ0BRMgrwhh4) |
| 태스크 | Novel View Synthesis: 포즈가 알려진 여러 장의 사진으로 장면별 연속 표현을 최적화하고 새 시점 이미지를 렌더링 |
| 대상 장면 | ① 경계가 있는 물체 360°(합성, 상반구 또는 전체 구에서 촬영) ② 실제 장면의 forward-facing 촬영(손에 든 휴대폰). unbounded 360° 실제 장면은 다루지 않음 |
| 데이터 | ① Diffuse Synthetic 360°(DeepVoxels): 물체 4개, 512×512, 학습 479 / 테스트 1000 ② **Realistic Synthetic 360°(= NeRF-Synthetic / Blender, 이 논문이 제안)**: 물체 8개(Chair, Drums, Ficus, Hotdog, Lego, Materials, Mic, Ship), 800×800, 학습 100 / 테스트 200 ③ **Real Forward-Facing(= LLFF)**: 8장면(LLFF 논문 5 + 자체 촬영 3), 장면당 20–62장, 1/8을 테스트로, 1008×756. 합성 데이터는 GT 포즈, 실제 데이터는 COLMAP 포즈 사용 |
| 핵심 지표 | PSNR / SSIM / LPIPS (Table 1): Realistic Synthetic 31.01 / 0.947 / 0.081, Real Forward-Facing 26.50 / 0.811 / 0.250, Diffuse Synthetic 40.15 / 0.991 / 0.023 · 학습 장면당 V100 1장 1–2일(100–300k iter) · 렌더링 V100에서 약 30 s/프레임(약 0.03 FPS, 환산값) · 모델 5 MB |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#NeRF` `#novel-view-synthesis` `#volume-rendering` `#positional-encoding` `#hierarchical-sampling` `#MLP` `#per-scene-optimization` `#Blender` `#LLFF`

---

## 1. 3줄 요약

1. **문제** — 기존 view synthesis는 메시(최적화가 어려움), 이산 voxel/MPI(해상도를 올리면 저장 공간이 폭증, LLFF는 장면 하나에 15 GB 이상), 또는 표면 기반 신경 표현(SRN, 디테일 부족) 중 하나라서, 복잡한 형상과 view-dependent 반사를 고해상도로 동시에 표현하지 못했다.
2. **방법** — 장면을 5D 함수 F(x, y, z, θ, φ) → (색 RGB, 밀도 σ)인 MLP로 표현하고, 카메라 광선 위 점들을 고전 volume rendering으로 합성해 픽셀 색을 만든 뒤 사진과의 제곱 오차로 학습한다. 고주파 디테일을 위해 입력에 **positional encoding**(sin/cos, 위치 L=10, 방향 L=4)을, 효율을 위해 **coarse/fine 계층 샘플링**을 쓴다.
3. **결과** — Realistic Synthetic 360° PSNR 31.01(차순위 NV 26.05, LLFF 24.88), Real Forward-Facing PSNR 26.50(LLFF 24.13). 단 LPIPS는 실제 장면에서 LLFF(0.212)가 NeRF(0.250)보다 좋다.

## 2. 그림으로 보는 논문

> 그림 링크는 arXiv HTML(v2)의 figure anchor다. 읽는 순서: Fig. 2(파이프라인) → Fig. 7(네트워크 구조) → Fig. 3(view-dependent 색) → Fig. 4(ablation 정성) → Fig. 5·6(정성 비교) → Fig. 8(쉬운 데이터셋).

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 장면 사진 N장<br/>+ 카메라 포즈·내부 파라미터<br/>(합성 GT, 실제는 COLMAP)"] --> B["픽셀마다 광선 r(t) = o + t·d<br/>배치 4096 rays"]
    B --> C["Coarse 샘플링<br/>stratified 64점"]
    C --> D["Positional encoding<br/>위치 L=10, 방향 L=4"]
    D --> E["Coarse MLP<br/>8층 x 256 + skip(5층)"]
    E --> F["Volume rendering<br/>가중치 w = T(1 - exp(-σδ))"]
    F --> G["가중치를 PDF로 보고<br/>inverse transform으로 128점 추가"]
    G --> H["Fine MLP<br/>64 + 128 = 192점"]
    H --> I["Volume rendering<br/>픽셀 색 C(r)"]
    F --> L["손실: coarse + fine<br/>사진 픽셀과 제곱 오차"]
    I --> L
    L -->|"Adam, 100-300k iter<br/>V100 1-2일"| E
    I --> O["출력: 임의 시점 이미지<br/>약 30 s/프레임"]
```

MLP 내부: γ(x) → 8개 FC(256, ReLU, 5번째 층에 입력 재주입) → σ 출력(ReLU) + 256차원 feature → γ(d)와 concat → 128채널 1층 → RGB(sigmoid). 밀도 σ는 위치에만, 색은 위치와 방향 모두에 의존하게 만들어 다시점 일관성을 강제한다(§4, Fig. 7).

### 2.2 핵심 Figure 해설

#### Fig. 2 — 표현과 미분 가능 렌더링 개요 ([원문 보기](https://arxiv.org/html/2003.08934v2#S2.F2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 광선 위 5D 좌표 샘플링 → (b) MLP가 색·밀도 출력 → (c) volume rendering으로 합성 → (d) GT 픽셀과 잔차 최소화 | 왼쪽에서 오른쪽으로 forward, (d)에서 역전파 | "네트워크가 이미지를 생성"하는 게 아니라 **장면 함수를 학습하고 렌더러는 고정된 물리 식**이다. 렌더링이 미분 가능해서 사진만으로 학습된다 |

#### Fig. 7 — 네트워크 구조 ([원문 보기](https://arxiv.org/html/2003.08934v2#Pt0.A1.F7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 완전연결 MLP의 층별 차원 | 초록 = 입력(γ(x) 60차원, γ(d) 24차원), 파랑 = 은닉층, 빨강 = 출력. 검정 화살표 ReLU, 주황 무활성, 점선 sigmoid, "+" = concat | 방향 입력은 **마지막 단계에만** 들어간다. 형상(σ)이 시선에 따라 바뀌지 않도록 하는 구조적 제약 |

#### Fig. 3 — view-dependent 방출 radiance 시각화 ([원문 보기](https://arxiv.org/html/2003.08934v2#S4.F3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Ship 장면의 두 3D 점(배 옆면, 물 표면)을 다른 카메라에서 볼 때 색이 바뀌는 모습과, (c) 전체 상반구 방향에 대한 색 분포 | (a)(b)는 같은 점의 두 시점 inset, (c)는 방향별 색 지도 | 반사(specular)를 방향 함수로 연속 표현한다. 단 "조명이 고정된 정적 장면" 가정 하의 반사다 |

#### Fig. 4 — 구성요소 ablation 정성 결과 ([원문 보기](https://arxiv.org/html/2003.08934v2#S5.F4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 전체 모델 vs 방향 입력 제거 vs positional encoding 제거 | Lego 불도저 궤도의 하이라이트, 세부 질감 비교 | 방향 입력이 없으면 반사 하이라이트가 사라지고, PE가 없으면 **심하게 뭉개진다**. MLP의 spectral bias를 PE로 극복하는 것이 NeRF 품질의 핵심 |

#### Fig. 5 — Realistic Synthetic 정성 비교 ([원문 보기](https://arxiv.org/html/2003.08934v2#S6.F5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Ship·Lego·Microphone·Materials 테스트 뷰에서 NeRF, LLFF, SRN, NV 비교 | 확대 crop을 GT와 비교 | NeRF만 Ship 밧줄, Lego 기어, 마이크 그릴, Materials의 비-Lambertian 반사를 복원. LLFF는 banding·ghosting(시차 64 px 넘는 입력에서 기하 실패), SRN은 흐림, NV는 128³ voxel 한계로 디테일 소실 |

#### Fig. 6 — 실제 forward-facing 장면 정성 비교 ([원문 보기](https://arxiv.org/html/2003.08934v2#S6.F6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fern, T-Rex, Orchid에서 NeRF vs LLFF vs SRN | 잎, 갈비뼈, 난간, 가려진 뒤쪽 선반 영역 crop | NeRF는 시점 간 일관된 미세 형상과 부분 가림 영역을 더 잘 복원. LLFF는 여러 MPI blending으로 가장자리가 반복되는 artifact |

#### Fig. 8 — DeepVoxels(쉬운 합성) 비교 ([원문 보기](https://arxiv.org/html/2003.08934v2#Pt0.A4.F8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 단순 형상 + 완전 확산 반사 물체 4개 | 입력 479장 | 시점이 아주 많고 Lambertian이면 NeRF·LLFF 모두 거의 완벽. **어려운 조건(반사·적은 시점)에서 차이가 난다**는 점이 이 그림의 의미 |

**속도–품질 trade-off (그림 없음, §6.3 본문)**: 비교한 장면별 최적화 방법은 모두 장면당 12시간 이상 학습, LLFF는 10분 이내. 반면 LLFF는 장면당 15 GB 이상 저장, NeRF는 5 MB(약 3000배 압축). 렌더링은 광선당 256 query, 이미지당 1.5–2억 query로 V100에서 약 30초/프레임(부록 B).

**실패 사례**: (1) PE 제거 시 과평활, 방향 입력 제거 시 반사 소실(Fig. 4). (2) 실제 장면 LPIPS는 LLFF보다 나쁨(Table 1, 0.250 vs 0.212). 저자는 이유를 따로 분석하지 않았다. (3) 학습 이미지 수를 줄이면 급격히 나빠짐: 100장 31.01 → 25장 27.78 dB(Table 2). (4) 장면별로 따로 최적화해야 하고 일반화하지 않음. (5) 실제 장면은 NDC 공간을 써서 forward-facing에만 맞고, 360° 실제 unbounded 장면은 다루지 않음.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Realistic Synthetic 360°(Blender) PSNR (Table 1):

```mermaid
xychart-beta
    title "Table 1 Realistic Synthetic 360 PSNR (dB)"
    x-axis ["SRN", "LLFF", "NV", "NeRF"]
    y-axis "PSNR (dB)" 20 --> 32
    bar [22.26, 24.88, 26.05, 31.01]
```

Real Forward-Facing(LLFF) PSNR (Table 1, NV는 bounded volume 전용이라 평가 불가):

```mermaid
xychart-beta
    title "Table 1 Real Forward-Facing PSNR (dB)"
    x-axis ["SRN", "LLFF", "NeRF"]
    y-axis "PSNR (dB)" 20 --> 28
    bar [22.84, 24.13, 26.50]
```

학습 이미지 수에 따른 PSNR (Table 2, Realistic Synthetic 8장면 평균, 시점 부족 민감도):

```mermaid
xychart-beta
    title "Table 2 학습 이미지 수 vs PSNR (dB)"
    x-axis ["25장", "50장", "100장"]
    y-axis "PSNR (dB)" 26 --> 32
    bar [27.78, 29.79, 31.01]
```

렌더링 속도는 이 논문에서 비교 대상 간 FPS 표가 없으므로 차트로 만들지 않았다(NeRF 약 30 s/프레임만 보고).

### 3.2 핵심 수치 표

Table 1 — PSNR ↑ / SSIM ↑ / LPIPS ↓:

| 방법 | Diffuse Synthetic 360° | Realistic Synthetic 360° | Real Forward-Facing | 비고 |
| --- | --- | --- | --- | --- |
| SRN | 33.20 / 0.963 / 0.073 | 22.26 / 0.846 / 0.170 | 22.84 / 0.668 / 0.378 | 512×512 제한으로 저해상도에서 평가(부록 B) |
| NV (Neural Volumes) | 29.62 / 0.929 / 0.099 | 26.05 / 0.893 / 0.160 | – | bounded volume 전용 |
| LLFF | 34.38 / 0.985 / 0.048 | 24.88 / 0.911 / 0.114 | 24.13 / 0.798 / **0.212** | 장면당 10분 이내, 15 GB 이상 |
| **NeRF** | **40.15 / 0.991 / 0.023** | **31.01 / 0.947 / 0.081** | **26.50 / 0.811** / 0.250 | 1–2일 학습, 5 MB |

학습 시간·렌더링 속도·FPS: 위 비고 외 방법별 수치 표는 없음. 장면별 수치는 Table 3–5(부록 D). Realistic Synthetic 장면별 NeRF PSNR: Chair 33.00, Drums 25.01, Ficus 30.13, Hotdog 36.18, Lego 32.54, Materials 29.62, Mic 32.91, Ship 28.65. Real Forward-Facing 장면별: Room 32.70, Fern 25.17, Leaves 20.92, Fortress 31.16, Orchids 20.36, Flower 27.40, T-Rex 26.80, Horns 27.45.

**수치 불일치 메모**: 본문 §6.1은 실제 이미지 해상도를 1008×756으로, 부록 B는 비교 해상도를 1008×752로 적었다. 학습 시간도 §5.3은 "1–2일", §6.3은 "비교 방법 모두 최소 12시간"으로 표현이 다르다(모순은 아님). GitHub README는 Fern 200k iter에 약 15시간(저해상도 예시 설정)이라고 적었다.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 2 (Realistic Synthetic 8장면 평균, PSNR / SSIM / LPIPS):

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| 완전 모델 (xyzθφ, 100장, L=10, Nc/Nf = 64/128) | 31.01 / 0.947 / 0.081 | 기준 |
| PE·방향·계층 샘플링 모두 제거 (xyz, 256점) | 26.67 / 0.906 / 0.136 | 가장 단순한 버전. −4.34 dB |
| PE 제거 | 28.77 / 0.924 / 0.108 | −2.24 dB. 고주파 표현 핵심 |
| 방향 입력 제거 | 27.66 / 0.925 / 0.117 | −3.35 dB. 반사가 많은 Blender 장면에서 가장 큰 손실 |
| 계층 샘플링 제거 (256점 단일) | 30.06 / 0.938 / 0.109 | −0.95 dB. 같은 query 수로 효율 차이 |
| 학습 이미지 25장 | 27.78 / 0.925 / 0.107 | −3.23 dB. 그래도 100장 쓴 NV·SRN·LLFF보다 높다고 저자 주장 |
| 학습 이미지 50장 | 29.79 / 0.940 / 0.096 | −1.22 dB |
| 주파수 L=5 | 30.59 / 0.944 / 0.088 | 소폭 하락 |
| 주파수 L=15 | 30.81 / 0.946 / 0.096 | 이득 없음. 2^L이 입력 이미지의 최대 주파수(이 데이터에서 약 1024)를 넘으면 효과가 제한적이라고 해석 |

## 4. 방법 핵심

- **입력/출력**: 입력은 포즈·내부 파라미터·장면 범위(near/far)가 알려진 RGB 이미지 집합. 출력은 장면별로 최적화된 MLP 가중치(5 MB)와 임의 시점 렌더링.
- **백본**: 8층 × 256 FC MLP(skip connection 1개) + 방향 branch 128채널. ReLU. 장면당 하나씩(coarse, fine 두 개).
- **핵심 아이디어**:
  1. 5D radiance field(위치 + 방향 → 밀도 + 색)와 미분 가능한 고전 volume rendering(구간 quadrature, 식 3 = alpha compositing).
  2. Positional encoding γ(p) = [sin(2^k πp), cos(2^k πp)], k = 0…L−1(§5.1, 식 4). 이 아이디어는 이후 Fourier feature 연구로 이어짐.
  3. 계층적 volume sampling: coarse 가중치를 PDF로 써서 fine 샘플을 내용이 있는 곳에 집중(§5.2).
- **손실 함수**: coarse·fine 렌더링 각각의 픽셀 색 제곱 오차 합. 실제 장면에서는 σ 출력 전 가우시안 노이즈로 정규화.
- **학습 설정**: 배치 4096 rays, Adam(lr 5e-4 → 5e-5 지수 감소), 100–300k iter, V100 1장 1–2일, TensorFlow. 장면 좌표: 합성은 한 변 2인 정육면체로 정규화, 실제 forward-facing은 NDC 사용. 렌더링 광선당 256 query, 약 30 s/프레임.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 개념이 단순하고(MLP + 고전 렌더링 식) 사진·포즈만 있으면 됨. 이후 수천 편 후속 연구의 기준선 | 장면당 V100 1–2일 학습, 30 s/프레임 렌더링. 실시간과 거리가 멂 |
| 5 MB로 고해상도 장면을 표현, 이산 voxel 대비 저장 효율 압도적(LLFF 대비 3000배) | 장면마다 처음부터 최적화, 일반화 없음. 시점이 적으면 성능 급락(25장 −3.23 dB) |
| view-dependent 색으로 반사·광택 재현(Fig. 3, 4) | 조명·장면이 **정적**이라는 가정. 움직이는 물체·변하는 조명·노출 변화 처리 없음 |
| Blender(NeRF-Synthetic)·LLFF 평가 프로토콜을 정립, 이후 표준 벤치마크가 됨 | 포즈가 정확해야 함(실제는 COLMAP 의존). 포즈 오차에 대한 분석 없음 |
| 코드·데이터·사전학습 예시 공개 | 360° 실제 unbounded 장면 미지원(NDC는 forward-facing 전용), 단일 해상도 가정으로 aliasing(→ Mip-NeRF) |

**재현성**: 코드 ☑ (TensorFlow 1.15, **MIT 라이선스** — 상업적 사용 가능) · 가중치 ◐ (Fern 등 예시 사전학습 모델만 README에서 제공) · 데이터 ☑ (Blender 합성 + LLFF 실제 장면 Google Drive 공개, 데이터 자체의 이용 조건은 **원문 미확인**). 공식 JAX 재구현(JaxNeRF)과 nerfstudio 등 서드파티 구현이 다수.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **개념·평가 기준선**: 구강 3D 재구성·시각화 실험을 시작할 때 "포즈 있는 이미지 → 장면 표현 → 새 시점 렌더링"의 기본 틀과 PSNR/SSIM/LPIPS 평가 프로토콜(1/8 hold-out 등)을 그대로 쓸 수 있다.
  - **로봇 기구학 포즈 활용**: NeRF는 정확한 카메라 포즈를 요구하는데, 구강 내부는 텍스처가 적고 젖은 표면이라 COLMAP이 실패하기 쉽다. 반면 우리는 로봇 장착 카메라라 hand-eye calibration + 관절 엔코더로 포즈를 얻을 수 있다. 이 점은 일반 핸드헬드 촬영보다 유리한 조건이다.
  - **표면 반사 표현**: view-dependent 색 덕분에 법랑질·타액의 광택을 어느 정도 재현한다(Fig. 3, 4). 단순 텍스처 메시보다 시각적 사실감이 높다.
  - 코드가 **MIT**라 사내·상용 프로토타입에 법적 부담이 적다. 다만 실사용은 원본 TF1 코드보다 nerfstudio 같은 현대 구현이 현실적이다(해당 구현의 라이선스는 별도 확인).
- **주의할 점**:
  - **조명 가정 위반**: NeRF는 조명이 고정된 정적 장면을 가정한다. 구강 카메라는 대개 광원이 카메라와 함께 움직여서 하이라이트 위치가 시점마다 바뀐다. 이는 "방향에 따른 색"이 아니라 "조명이 바뀌는 것"이라 floater·흐림의 원인이 될 수 있다. 학습 전 하이라이트 마스킹이나 편광 촬영을 검토해야 한다.
  - **변형**: 혀·볼·연조직·타액이 움직인다. NeRF는 정적 장면 전용이므로 변형 장면은 EndoNeRF·Deform3DGS 계열이 필요하다.
  - **적은 시점**: 구강은 좁아서 시점 범위가 제한된다. Table 2에서 100 → 25장으로 줄면 −3.23 dB였고, 이는 넓은 hemisphere 촬영 기준이다. 좁은 baseline의 구강 촬영에서는 더 나빠질 수 있다.
  - **실시간 불가**: 30 s/프레임이라 로봇 제어 루프나 수술 중 실시간 시각화에는 쓸 수 없다. 오프라인 재구성·디지털 트윈 구축 용도로 한정한다. 실시간이 필요하면 3DGS 계열을 쓴다.
  - **스케일·정량 형상**: NeRF의 밀도장에서 뽑은 표면은 mm 단위 정확도가 보장되지 않는다. 형상 정밀도는 IOS·CBCT를 기준(GT)으로 삼고, NeRF는 외관(appearance) 보강용으로 보는 것이 안전하다.
- **다음 액션**:
  - [ ] 치아 모형(typodont)을 로봇 장착 카메라로 촬영하고, 로봇 포즈 vs COLMAP 포즈로 각각 NeRF(nerfstudio)를 학습해 PSNR과 포즈 실패율 비교 — 담당자 미정 — 기한 미정
  - [ ] 같은 모형의 IOS 스캔과 NeRF 추출 표면의 거리 오차(mm) 측정 — 담당자 미정 — 기한 미정
  - [ ] 동축 조명 하이라이트 마스킹 유무에 따른 floater 차이 확인 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Mip-NeRF (Barron et al., ICCV 2021)](../2021/2021_Barron_MipNeRF.md) | 후속 연구: 광선 대신 원뿔(cone)을 쏘고 integrated PE로 NeRF의 aliasing 해결. Blender PSNR 31.74(JaxNeRF) → 33.09 |
| [Instant-NGP (Müller et al., SIGGRAPH 2022)](../2022/2022_Muller_InstantNGP.md) | 후속 연구: 큰 MLP를 multiresolution hash grid + 작은 MLP로 바꿔 학습을 분 단위로 단축 |
| [Zip-NeRF (Barron et al., ICCV 2023)](../2023/2023_Barron_ZipNeRF.md) | 후속 연구: Mip-NeRF 360의 anti-aliasing과 Instant-NGP의 grid를 결합. 360 데이터셋에서 NeRF 23.85 → 28.54 dB |
| [3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023)](../2023/2023_Kerbl_3DGS.md) | 대체 표현: 같은 volume rendering 식을 명시적 가우시안 rasterization으로 바꿔 실시간 렌더링 |
| [Mip-Splatting (Yu et al., CVPR 2024)](../2024/2024_Yu_MipSplatting.md) | 같은 aliasing 문제를 3DGS에서 다룬 연구 |
| [2DGS (Huang et al., SIGGRAPH 2024)](../2024/2024_Huang_2DGS.md) | 표면 형상 정확도 측면의 후속(표면 기반 splatting) |
| [pixelSplat (Charatan et al., CVPR 2024)](../2024/2024_Charatan_pixelSplat.md) · [MVSplat (Chen et al., ECCV 2024)](../2024/2024_Chen_MVSplat.md) | 대조: 장면별 최적화 대신 feed-forward로 적은 시점에서 바로 3D 생성 |
| [CAT3D (Gao et al., NeurIPS 2024)](../2024/2024_Gao_CAT3D.md) · [LVSM (Jin et al., 2025)](../2025/2025_Jin_LVSM.md) | 대조: 생성 모델·3D 표현 없는 transformer로 적은 시점 NVS |
| [AnySplat (2025)](../2025/2025_AnySplat.md) · [LGTM (2026)](../2026/2026_LGTM.md) | 대조: 포즈 없는 입력 / 최신 feed-forward 계열 |
| [EndoNeRF (Wang et al., MICCAI 2022)](../2022/2022_Wang_EndoNeRF.md) · [Deform3DGS (Yang et al., MICCAI 2024)](../2024/2024_Yang_Deform3DGS.md) | 의료 확장: NeRF/3DGS를 내시경 변형 조직에 적용. 우리 구강 변형 문제에 직접 참고 |
| [DentalSplat (2025)](../2025/2025_DentalSplat.md) · [DentalGS (2026)](../2026/2026_DentalGS.md) | 치과 도메인 적용 사례 |
