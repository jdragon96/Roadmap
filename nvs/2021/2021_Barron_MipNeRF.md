# [Mip-NeRF] Mip-NeRF: A Multiscale Representation for Anti-Aliasing Neural Radiance Fields

> **한 줄 요약**: NeRF가 픽셀마다 무한히 가는 광선 하나를 쏘아 생기는 aliasing·흐림을, 픽셀 footprint에 맞는 원뿔(cone)을 쏘고 각 원뿔 구간(conical frustum)을 가우시안으로 근사해 positional encoding의 기댓값(IPE)을 입력으로 쓰는 방식으로 해결했다. 그 결과 multiscale Blender에서 평균 오차를 NeRF 대비 60% 줄였고(1/8 해상도 PSNR 22.53 → 35.60), 단일 MLP로 파라미터는 절반(1,191K → 612K), 속도는 약 7% 빨라졌다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Jonathan T. Barron, Ben Mildenhall, Matthew Tancik, Peter Hedman, Ricardo Martin-Brualla, Pratul P. Srinivasan · Google, UC Berkeley |
| 학회/저널 · 연도 | ICCV 2021, pp. 5855–5864 (CVF Open Access 기준). arXiv v1 2021-03-24, v3 2021-08-14 |
| 링크 | [Paper (CVF)](https://openaccess.thecvf.com/content/ICCV2021/html/Barron_Mip-NeRF_A_Multiscale_Representation_for_Anti-Aliasing_Neural_Radiance_Fields_ICCV_2021_paper.html) · [CVF PDF](https://openaccess.thecvf.com/content/ICCV2021/papers/Barron_Mip-NeRF_A_Multiscale_Representation_for_Anti-Aliasing_Neural_Radiance_Fields_ICCV_2021_paper.pdf) · [Supp](https://openaccess.thecvf.com/content/ICCV2021/supplemental/Barron_Mip-NeRF_A_Multiscale_ICCV_2021_supplemental.pdf) · [arXiv](https://arxiv.org/abs/2103.13415) · [arXiv HTML](https://arxiv.org/html/2103.13415v3) · [Project](https://jonbarron.info/mipnerf/) · [Code (JAX, Apache-2.0)](https://github.com/google/mipnerf) · Data: NeRF Blender 데이터에서 스크립트로 생성(별도 배포 없음) |
| 태스크 | Novel View Synthesis + anti-aliasing: 학습·테스트 이미지가 서로 다른 해상도·거리에서 찍혀도 흐림·계단 현상 없이 렌더링 |
| 대상 장면 | 경계가 있는 물체 360°(Blender 합성 8개). 실제 장면·unbounded 장면은 본문 평가에 없음(forward-facing LLFF는 부록 D에서 짧게 실험) |
| 데이터 | ① Blender(NeRF-Synthetic, 단일 스케일) ② **Multiscale Blender(이 논문이 제안)**: Blender 각 이미지를 2·4·8배 box downsample(내부 파라미터도 수정)해 원본과 합친 4-스케일 데이터. 카메라를 2·4·8배 멀리 둔 것과 유사 ③ LLFF(부록 D만) |
| 핵심 지표 | Multiscale Blender (Table 1) PSNR full/½/¼/⅛ = 32.63 / 34.34 / 35.47 / 35.60, 평균 오차 0.0114(NeRF 0.0288) · Blender (Table 2) PSNR / SSIM / LPIPS = 33.09 / 0.961 / 0.043 · 학습 TPU v2(32코어) 2.84–2.89 h · 렌더링 2.48 s/MP(Table 3) · 파라미터 612K |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#Mip-NeRF` `#anti-aliasing` `#cone-tracing` `#integrated-positional-encoding` `#IPE` `#multiscale` `#prefiltering` `#Blender`

---

## 1. 3줄 요약

1. **문제** — NeRF는 픽셀당 광선 1개의 점 샘플만 보므로 "같은 3D 점을 가까이서 본 것과 멀리서 본 것"을 구분하지 못한다(Fig. 3). 해상도가 섞인 데이터로 학습하면 가까운 뷰는 흐리고 먼 뷰는 계단 현상(jaggies)이 생긴다. 픽셀당 광선을 여러 개 쏘는 supersampling은 수백 번의 MLP 호출 때문에 너무 비싸다.
2. **방법** — mipmap처럼 **prefiltering**: 픽셀마다 원뿔을 쏘고, 각 구간을 다변량 가우시안으로 근사한 뒤 그 영역에 대한 positional encoding의 기댓값(IPE)을 닫힌 식으로 계산한다. 영역보다 주기가 짧은 고주파 성분은 자동으로 0에 가까워져 anti-aliased feature가 된다. 스케일이 입력에 들어가므로 coarse/fine MLP를 **하나로** 합친다.
3. **결과** — Multiscale Blender 평균 오차 −60%, Blender −17%(PSNR 31.74 → 33.09, JaxNeRF 대비). brute-force supersampled NeRF와 정확도가 거의 같으면서(평균 PSNR 34.46 vs 34.56) 렌더링은 22배 빠르다(2.48 vs 55.52 s/MP).

## 2. 그림으로 보는 논문

> 그림 링크는 arXiv HTML(v3)의 figure anchor다. 읽는 순서: Fig. 1(ray vs cone, IPE) → Fig. 3(스케일 모호성) → Fig. 4(1D IPE 직관) → Fig. 2(다해상도 문제와 해결) → Fig. 5(multiscale 정성) → Fig. 6(단일 스케일 정성) → Fig. 7(L 하이퍼파라미터).

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 포즈가 있는 이미지<br/>여러 해상도 섞여도 됨"] --> B["픽셀마다 원뿔(cone)<br/>반경 = 픽셀 폭 x 2/sqrt(12)"]
    B --> C["128+1개 t로 구간 나눔<br/>(coarse, stratified)"]
    C --> D["각 conical frustum을<br/>가우시안으로 근사<br/>mu_t, sigma_t, sigma_r (식 7)"]
    D --> E["IPE: E[sin], E[cos]<br/>= sin(mu) x exp(-var/2)<br/>L=16, 대각 공분산만"]
    E --> F["단일 MLP<br/>(coarse, fine 공용)<br/>밀도 tau + 색 c"]
    F --> G["Volume rendering<br/>coarse 색"]
    G --> H["가중치 2-tap max + blur<br/>+ alpha 0.01 후 128개 재샘플"]
    H --> D2["fine 구간의 가우시안 + IPE"]
    D2 --> F
    F --> I["fine 색 = 최종 픽셀"]
    G --> L["손실: 0.1 x coarse + fine<br/>(multiscale은 픽셀 면적으로 가중)"]
    I --> L
```

핵심은 MLP 입력이 "점"에서 "영역(평균 + 분산)"으로 바뀐 것 하나다. 구조·렌더링 식·학습 절차는 NeRF(JaxNeRF)를 그대로 따른다. NeRF가 쓰던 원점 identity 입력은 제거했고, 밀도 활성화는 shifted softplus, 색은 약간 넓힌 sigmoid로 바꿨다(부록 E, 성능 영향은 미미).

### 2.2 핵심 Figure 해설

#### Fig. 1 — NeRF의 광선 vs Mip-NeRF의 원뿔 ([원문 보기](https://arxiv.org/html/2103.13415v3#S1.F1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) NeRF는 광선 위 점 x를 PE로 인코딩, (b) Mip-NeRF는 픽셀이 정의하는 3D 원뿔 구간을 가우시안으로 근사하고 그 영역에 대한 PE 기댓값(IPE)을 계산 | 왼쪽 점 샘플, 오른쪽 원뿔 구간(타원) | 입력이 "위치"에서 "위치 + 크기(스케일)"로 바뀐다. 이 논문 전체의 아이디어가 이 한 장에 있다 |

#### Fig. 3 — 점 샘플 feature의 스케일 모호성 ([원문 보기](https://arxiv.org/html/2103.13415v3#S3.F3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 서로 다른 거리의 두 카메라가 같은 위치를 볼 때 NeRF는 같은 점 feature(점)를 얻고, Mip-NeRF는 크기가 다른 원뿔 구간(사다리꼴)을 얻음 | 점 = NeRF 샘플, 사다리꼴 = Mip-NeRF 구간 | NeRF는 "가까이서 본 작은 픽셀"과 "멀리서 본 큰 픽셀"이 같은 입력이 되어 둘 다 맞출 수 없다. 이것이 다해상도 데이터에서 성능이 떨어지는 근본 원인 |

#### Fig. 4 — 1D에서 본 PE vs IPE ([원문 보기](https://arxiv.org/html/2103.13415v3#S3.F4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 1D 구간에 대해 PE(왼쪽)와 IPE(오른쪽)의 각 주파수 성분 | 위로 갈수록 고주파. IPE는 구간 폭보다 주기가 짧은 성분이 0으로 줄어듦 | IPE = "자동으로 저역통과된 PE". 그래서 L을 크게(16) 두고 잊어도 된다(부록 B, Fig. 7) |

#### Fig. 2 — 다해상도 학습 문제와 해결 ([원문 보기](https://arxiv.org/html/2103.13415v3#S1.F2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 원해상도로만 학습한 NeRF, (b) 다해상도로 학습한 NeRF, (c) Mip-NeRF, (d) GT를 원해상도와 1/8 해상도에서 비교. inset은 SSIM | 위 행 = 원해상도, 아래 행 = 1/8. SSIM: (a) 0.954 / 0.751, (b) 0.863 / 0.835, (c) 0.962 / 0.976 | NeRF는 학습 스케일에서만 잘 되고(a), 섞어 학습하면 양쪽 다 나빠진다(b). Mip-NeRF만 두 스케일 모두 좋다 |

#### Fig. 5 — Multiscale Blender 정성 비교 ([원문 보기](https://arxiv.org/html/2103.13415v3#S4.F5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 두 장면의 확대 영역을 4개 스케일의 이미지 피라미드로, GT / NeRF / NeRF + Area, Center, Misc / Mip-NeRF 비교 | 각 스케일 오른쪽 아래 숫자가 SSIM, 빨강이 스케일별 최고 | 저해상도로 갈수록 NeRF는 계단 현상이 심해진다. inset SSIM 범위(4개 스케일): 첫 장면 NeRF 0.663–0.931 vs Mip-NeRF 0.940–0.989, 둘째 장면 NeRF 0.448–0.906 vs Mip-NeRF 0.785–0.975. 어느 값이 어느 스케일인지는 HTML 추출로 확정하지 못해 그림에서 직접 확인 필요 |

#### Fig. 6 — 단일 스케일 Blender 정성 비교 ([원문 보기](https://arxiv.org/html/2103.13415v3#S4.F6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Lego 트럭의 구멍, Ship의 밧줄 확대 비교 | SSIM inset: Lego 0.809(NeRF) / 0.859(개선 NeRF) / 0.923(Mip-NeRF), Ship 0.674 / 0.714 / 0.772 | 해상도가 하나뿐인 데이터에서도 **얇고 작은 구조**에서 효과가 크다. 1 픽셀보다 가는 구조를 점 샘플이 놓치기 때문 |

#### Fig. 7 — PE 차수 L에 따른 PSNR (부록 B) ([원문 보기](https://arxiv.org/html/2103.13415v3#A2.F7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Lego 테스트셋에서 L을 바꿔가며 NeRF와 Mip-NeRF의 PSNR | x = L, y = PSNR | NeRF는 L이 너무 크면 과적합으로 하락, Mip-NeRF는 L을 크게 해도 그대로. 튜닝할 하이퍼파라미터가 하나 줄어든다 |

**속도–품질 trade-off (그림 없음, Table 3·4)**: brute-force supersampling(SS)은 정확도를 맞출 수 있지만 렌더링이 20배 이상 느리다(Table 3: SS NeRF 55.52 s/MP vs Mip-NeRF 2.48 s/MP). 학습 중에도 SS를 쓰는 변형(Table 4)은 16× SS로 학습 37.18 h, 렌더링 41.76 s/MP인데도 Mip-NeRF(2.79 h, 2.48 s/MP)보다 PSNR이 낮다. Fig. 9·10(부록 H)은 8개 장면 전체의 이미지 피라미드 비교.

**실패 사례·한계**: (1) Forward-facing(LLFF, NDC 공간)에서는 이득이 없다: JaxNeRF 26.843 vs 원기둥(cylinder)을 쏘는 Mip-NeRF 변형 26.838(부록 D). NDC에서는 픽셀 영역이 거리에 따라 커지지 않기 때문. (2) Unbounded 실제 장면은 다루지 않는다(→ Mip-NeRF 360, Zip-NeRF). (3) Multiscale Blender는 이미지를 단순 downsample한 합성 벤치마크라서 실제로 카메라가 가까워지면서 보이는 새 디테일이나 원근 변화는 측정하지 못한다. (4) 여전히 장면당 TPU v2 32코어 약 2.9시간, 1M iter가 필요하고 실시간 렌더링이 아니다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Multiscale Blender, 가장 어려운 1/8 해상도 PSNR (Table 1):

```mermaid
xychart-beta
    title "Table 1 Multiscale Blender 1/8 해상도 PSNR (dB)"
    x-axis ["NeRF", "+Area", "+Area,Center", "+Area,Center,Misc", "Mip-NeRF"]
    y-axis "PSNR (dB)" 20 --> 37
    bar [22.533, 25.039, 29.463, 29.470, 35.602]
```

Blender(단일 스케일) PSNR (Table 2):

```mermaid
xychart-beta
    title "Table 2 Blender PSNR (dB)"
    x-axis ["SRN", "LLFF", "NV", "NeRF TF", "NeRF Jax", "NSVF", "NeRF+Center,Misc", "Mip-NeRF"]
    y-axis "PSNR (dB)" 20 --> 34
    bar [22.26, 24.88, 26.05, 31.01, 31.74, 31.74, 32.28, 33.09]
```

렌더링 시간, 초/메가픽셀 (Table 3, 낮을수록 빠름. FPS 표는 논문에 없음):

```mermaid
xychart-beta
    title "Table 3 렌더링 시간 (s/MP, 낮을수록 좋음)"
    x-axis ["NeRF+A,C,M", "SS NeRF", "Mip-NeRF", "SS Mip-NeRF"]
    y-axis "s/MP" 0 --> 60
    bar [2.61, 55.52, 2.48, 52.75]
```

참고 환산: Blender 원해상도 800×800 = 0.64 MP이므로 Mip-NeRF 2.48 s/MP는 프레임당 약 1.6초(TPU 기준, 약 0.6 FPS). 논문이 직접 보고한 값이 아니라 우리가 계산한 값이다.

### 3.2 핵심 수치 표

Table 1 — Multiscale Blender (PSNR ↑는 4개 스케일, SSIM ↑·LPIPS ↓는 원해상도 / 1/8만 발췌, Avg ↓ = MSE·√(1−SSIM)·LPIPS의 기하평균):

| 방법 | PSNR full / ½ / ¼ / ⅛ | SSIM full / ⅛ | LPIPS full / ⅛ | Avg ↓ | 학습 (h) | 파라미터 |
| --- | --- | --- | --- | --- | --- | --- |
| NeRF (Jax) | 31.196 / 30.647 / 26.252 / 22.533 | 0.9498 / 0.8709 | 0.0546 / 0.0750 | 0.0288 | 3.05 ± 0.04 | 1,191K |
| NeRF + Area Loss | 27.224 / 29.578 / 29.445 / 25.039 | 0.9113 / 0.9176 | 0.1041 / 0.0469 | 0.0305 | 3.03 ± 0.03 | 1,191K |
| NeRF + Area, Centered Pixels | 29.893 / 32.118 / 33.399 / 29.463 | 0.9376 / 0.9620 | 0.0747 / 0.0398 | 0.0191 | 3.02 ± 0.05 | 1,191K |
| NeRF + Area, Center, Misc. | 29.900 / 32.127 / 33.404 / 29.470 | 0.9378 / 0.9622 | 0.0743 / 0.0394 | 0.0190 | 2.94 ± 0.02 | 1,191K |
| **Mip-NeRF** | **32.629 / 34.336 / 35.471 / 35.602** | **0.9579 / 0.9833** | 0.0469 / 0.0120 | **0.0114** | 2.84 ± 0.01 | **612K** |

Table 2 — Blender 단일 스케일 (PSNR ↑ / SSIM ↑ / LPIPS ↓ / Avg ↓, 학습 h, 파라미터):

| 방법 | PSNR | SSIM | LPIPS | Avg | 학습 (h) | 파라미터 |
| --- | --- | --- | --- | --- | --- | --- |
| SRN | 22.26 | 0.846 | 0.170 | 0.0735 | – | – |
| Neural Volumes | 26.05 | 0.893 | 0.160 | 0.0507 | – | – |
| LLFF | 24.88 | 0.911 | 0.114 | 0.0480 | ~0.16 | – |
| NSVF | 31.74 | 0.953 | 0.047 | 0.0190 | – | 3.2M–16M |
| NeRF (TF, 원논문) | 31.01 | 0.947 | 0.081 | 0.0245 | > 12 | 1,191K |
| NeRF (Jax) | 31.74 | 0.953 | 0.050 | 0.0194 | 3.05 ± 0.01 | 1,191K |
| NeRF + Center, Misc. | 32.28 | 0.957 | 0.046 | 0.0178 | 3.06 ± 0.03 | 1,191K |
| **Mip-NeRF** | **33.09** | **0.961** | **0.043** | **0.0161** | 2.89 ± 0.00 | 612K |

(이전 연구에서 가져온 학습 시간은 원문에서 회색 처리, 직접 비교 불가.)

Table 3 — supersampling 비교 (PSNR full / ½ / ¼ / ⅛ / 평균, 렌더링 s/MP): NeRF + A,C,M 29.90 / 32.13 / 33.40 / 29.47 / 31.23, 2.61 · SS NeRF 32.25 / 34.27 / 35.99 / 35.73 / 34.56, 55.52 · **Mip-NeRF 32.60 / 34.30 / 35.41 / 35.55 / 34.46, 2.48** · SS Mip-NeRF 32.60 / 34.78 / 36.59 / 36.16 / 35.03, 52.75.

**수치 불일치 메모**: (1) 같은 Mip-NeRF 모델의 multiscale PSNR이 Table 1(32.629 / 34.336 / 35.471 / 35.602)과 Table 3(32.60 / 34.30 / 35.41 / 35.55)에서 소수점 둘째 자리가 다르다(반올림으로는 설명 안 됨, 별도 실행으로 추정). (2) Mip-NeRF 학습 시간이 Table 1은 2.84 ± 0.01 h, 부록 Table 4는 2.79 h. (3) SS NeRF는 원해상도 이미지만으로 학습한 "oracle" 기준선이라 실제로는 불가능한 설정임을 저자가 명시.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 1·2 하단 ablation (Multiscale Avg ↓ / Blender PSNR):

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| Mip-NeRF 전체 | Multiscale Avg 0.0114 · Blender 33.09 | 기준 |
| w/o IPE (광선 + PE로 되돌림) | Multiscale Avg 0.0186, ⅛ PSNR 29.647 · Blender 32.48 | **가장 큰 하락**. "Centered NeRF" 수준으로 돌아감 → cone + IPE가 성능의 주 원인 |
| w/o Area Loss | Multiscale Avg 0.0139, ⅛ PSNR 30.714 (원해상도는 33.059로 오히려 상승) | 픽셀 면적 가중 손실이 저해상도 성능에 크게 기여 |
| w/o Single MLP (coarse/fine 분리) | Multiscale Avg 0.0115 · Blender 32.71, 학습 3.40 h, 1,191K | 정확도는 비슷하지만 파라미터 2배, 약 20% 느림 |
| w/o Misc. (활성화 함수 등) | Multiscale Avg 0.0114 · Blender 33.04 | 거의 영향 없음(안정성 목적) |
| IPE 대신 평균·공분산을 각각 PE 후 concat (부록 G, Table 5) | Multiscale PSNR 34.40 vs 34.51 · Blender 33.09 동일 | 비슷함. "원뿔 영역을 모델링하는 것" 자체가 핵심이고 featurize 방식은 여러 가지 가능 |
| 학습 중 brute-force SS 1× / 4× / 16× (부록 F, Table 4) | Avg 0.0362 / 0.0259 / 0.0144, 학습 2.85 / 17.69 / 37.18 h | 16배 광선을 써도 Mip-NeRF(0.0114, 2.79 h)보다 나쁨. 학습 13배, 평가 16배 느림 |

## 4. 방법 핵심

- **입력/출력**: NeRF와 같다(포즈가 있는 이미지 → 장면별 MLP). 차이는 각 광선에 픽셀 반경 ṙ(픽셀 폭 × 2/√12)이 붙는다는 것. 출력은 임의 해상도·거리에서 anti-aliased 렌더링.
- **백본**: NeRF와 같은 MLP 하나(JaxNeRF 기반). coarse/fine 공용이라 612K 파라미터.
- **핵심 아이디어**:
  1. Cone tracing: 광선 대신 원뿔, 점 대신 conical frustum 구간.
  2. IPE: 구간을 가우시안(μ, Σ)으로 근사하고 E[sin], E[cos]를 닫힌 식으로 계산(식 11–16). 비용은 PE와 거의 같다. L 튜닝이 사라짐(L=16 고정).
  3. 스케일을 아는 단일 MLP: coarse 128 + fine 128 샘플을 같은 MLP로(NeRF와 총 MLP 호출 수 동일). fine 샘플링 전 가중치에 max + blur 필터와 α=0.01 패딩.
- **손실 함수**: λ·coarse + fine 제곱 오차(λ = 0.1). Multiscale 데이터에서는 픽셀 손실에 원본 대비 footprint 면적을 곱함(1/4 이미지 픽셀은 ×16).
- **학습 설정**: 1M iter, 배치 4096, Adam lr 5e-4 → 5e-6 로그 감소 + 2,500 iter warm-up, TPU v2 32코어, 장면당 약 2.8–2.9 h. 하이퍼파라미터는 NeRF와 동일하게 맞추고 α, λ만 Lego 검증셋에서 손으로 짧게 튜닝.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 문제(점 샘플링 aliasing)를 신호처리 관점으로 정확히 짚고, 비용 증가 없이(오히려 7% 빠르고 절반 크기) 해결 | 평가가 합성 Blender(와 그 downsample)뿐. 실제 장면 다중 거리 촬영 검증 없음 |
| IPE는 구현이 간단하고 L 튜닝을 없앰. 이후 Mip-NeRF 360, Zip-NeRF, Mip-Splatting 등 anti-aliasing 계보의 출발점 | forward-facing(NDC)에서는 이득 없음(부록 D) |
| supersampling 대비 22배 빠르게 같은 품질(Table 3) | unbounded 장면 미지원, 학습 여전히 수 시간, 실시간 렌더링 불가 |
| 정직한 ablation: 기여 대부분이 cone + IPE임을 보여주고 "Misc" 변경은 영향 없음을 명시 | 픽셀 footprint(내부 파라미터)가 정확해야 함. 렌즈 왜곡·rolling shutter 등은 다루지 않음 |

**재현성**: 코드 ☑ (JAX, **Apache-2.0** — 상업적 사용 가능, 특허 조항 포함) · 가중치 ☐ (사전학습 모델 배포는 **원문 미확인**) · 데이터 ◐ (Blender는 NeRF 공식 Drive, Multiscale Blender는 저장소의 변환 스크립트로 생성. Blender 데이터 자체 이용 조건은 **원문 미확인**). 후속 코드베이스 MultiNeRF(Apache-2.0)와 camp_zipnerf로 기능이 이어짐.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **거리 변화가 큰 촬영에 직접 해당**: 구강 내 로봇 카메라는 치아 표면 수 mm 근접 촬영부터 악궁 전체를 보는 원거리까지 거리가 크게 변하고, 구강 카메라(근접·고해상도)와 로봇 외부 카메라(원거리)를 섞어 쓸 가능성도 높다. 이는 정확히 Fig. 2(b)의 "해상도 혼합 학습" 상황이며, 점 샘플 NeRF는 이때 양쪽 다 나빠진다. 재구성 백엔드를 고를 때 anti-aliasing(cone/IPE 계열 또는 Zip-NeRF, Mip-Splatting)을 필수 조건으로 두는 것이 맞다.
  - **로봇 학습용 저해상도 렌더링**: VLA·정책 학습 입력은 보통 저해상도(예: 224 px급)다. 고해상도로 학습한 장면을 저해상도로 렌더링해 데이터 증강을 할 때 NeRF는 1/8에서 PSNR 22.5까지 떨어졌지만 Mip-NeRF는 35.6을 유지했다(Table 1). 합성 관측 이미지의 aliasing은 sim-to-real 갭을 키우므로 이 결과는 데이터 증강 파이프라인 설계에 직접 적용된다.
  - **멀리 있는 작은 구조**: 얇고 작은 구조(Fig. 6)에서 효과가 크다. 치간 공간, 교정 와이어, 기구 끝처럼 픽셀보다 가는 구조가 있는 장면에 유리하다.
  - 코드 **Apache-2.0**이라 상용 프로토타입에 쓸 수 있다.
- **주의할 점**:
  - **실사용은 후속 모델로**: Mip-NeRF 자체는 bounded 합성 물체용이고 학습이 수 시간이다. 실제 적용은 Zip-NeRF(고품질 오프라인)나 Mip-Splatting(실시간) 같은 후속 모델이 현실적이다. 이 논문은 "왜 필요한가"의 근거로 읽는다.
  - **NDC/forward-facing 이득 없음**: 구강 촬영이 거의 한 방향(forward-facing)이고 거리 변화가 작다면 이득이 사라진다(부록 D). 실제 데이터에서 거리 분포를 먼저 측정해야 한다.
  - **내부 파라미터 정확도**: 원뿔 반경이 픽셀 크기에서 나오므로 구강 카메라의 내부 파라미터·왜곡 보정이 부정확하면 효과가 줄어든다. 광각 구강 카메라는 왜곡이 크므로 보정이 선행되어야 한다.
  - 정반사·변형·적은 시점 문제는 NeRF와 똑같이 남아 있다(Mip-NeRF는 이를 해결하지 않음).
- **다음 액션**:
  - [ ] 로봇 촬영 데이터에서 카메라–치아 거리 분포(최소·최대 비율)를 측정해 multiscale 문제가 실제로 있는지 확인 — 담당자 미정 — 기한 미정
  - [ ] 같은 typodont 장면을 NeRF(nerfacto) vs anti-aliased 모델(Zip-NeRF 또는 Mip-Splatting)로 학습하고 1/4·1/8 해상도 렌더링 PSNR 비교 — 담당자 미정 — 기한 미정
  - [ ] VLA 학습용 저해상도 합성 이미지의 aliasing이 정책 성능에 주는 영향 소규모 실험 설계 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [NeRF (Mildenhall et al., ECCV 2020)](../2020/2020_Mildenhall_NeRF.md) | 선행 연구: 이 논문이 직접 확장한 기반(점 샘플 + PE, coarse/fine 두 MLP) |
| [Zip-NeRF (Barron et al., ICCV 2023)](../2023/2023_Barron_ZipNeRF.md) | 후속 연구: IPE를 hash grid에 쓸 수 없는 문제를 multisampling + downweighting으로 풀어 Mip-NeRF 360과 Instant-NGP 결합. 360 데이터셋에서 Mip-NeRF 24.04 → 28.54 dB |
| [Instant-NGP (Müller et al., SIGGRAPH 2022)](../2022/2022_Muller_InstantNGP.md) | 대조: 빠른 grid 기반 표현이지만 스케일 개념이 없어 aliasing 발생(Zip-NeRF가 지적) |
| [Mip-Splatting (Yu et al., CVPR 2024)](../2024/2024_Yu_MipSplatting.md) | 후속(다른 표현): 같은 다해상도 aliasing 문제를 3D Gaussian Splatting에서 3D smoothing + 2D mip filter로 해결 |
| [3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023)](../2023/2023_Kerbl_3DGS.md) | 대체 표현: 실시간 렌더링. 원본 3DGS도 스케일 변화에 aliasing이 있어 Mip-Splatting으로 이어짐 |
| [2DGS (Huang et al., SIGGRAPH 2024)](../2024/2024_Huang_2DGS.md) | 관련: 표면 정확도 중심 splatting |
| Mip-NeRF 360 (Barron et al., CVPR 2022) | 후속 연구: unbounded 360° 장면 + proposal network + distortion loss. 별도 리뷰 없음(Zip-NeRF 리뷰에서 기준선으로 다룸) |
| [EndoNeRF (Wang et al., MICCAI 2022)](../2022/2022_Wang_EndoNeRF.md) · [Deform3DGS (Yang et al., MICCAI 2024)](../2024/2024_Yang_Deform3DGS.md) | 의료 확장: 내시경처럼 근접·거리 변화·변형이 있는 장면 |
| [DentalSplat (2025)](../2025/2025_DentalSplat.md) · [DentalGS (2026)](../2026/2026_DentalGS.md) | 치과 도메인 적용 사례 |
