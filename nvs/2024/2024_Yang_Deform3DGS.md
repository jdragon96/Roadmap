# [Deform3DGS] Deform3DGS: Flexible Deformation for Fast Surgical Scene Reconstruction with Gaussian Splatting

> **한 줄 요약**: 수술 내시경 변형 조직 재구성에 3DGS를 도입하면서, 변형을 MLP·feature plane 대신 **Gaussian마다 붙은 학습 가능한 시간 Gaussian basis 17개의 선형 결합**(FDM)으로 표현하고, 도구에 가려진·많이 움직이는 영역의 점을 여러 프레임에서 모아 초기화(MAPF)해서, EndoNeRF 데이터에서 PSNR 37.90 · 학습 64초 · 렌더 338.80 FPS를 달성했다(Table 1). EndoNeRF(6시간, 0.03 FPS) 대비 학습 약 340배, 렌더 약 1만 배 빠르다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Shuojue Yang 외 5명 (Qian Li, Daiyun Shen, Bingchen Gong, Qi Dou, Yueming Jin†) · National University of Singapore(Yang, Li, Jin), Tsinghua University(Shen, NUS 인턴 중 수행), The Chinese University of Hong Kong(Gong, Dou) |
| 학회/저널 · 연도 | MICCAI 2024 (arXiv comments: early accept), LNCS, pp. 132–142, DOI 10.1007/978-3-031-72089-5_13 (Crossref 확인). arXiv v1 2024-05-28, v3 2024-05-30 |
| 링크 | [Paper (Springer DOI)](https://doi.org/10.1007/978-3-031-72089-5_13) · [arXiv](https://arxiv.org/abs/2405.17835) · [arXiv HTML v3](https://arxiv.org/html/2405.17835v3) · [Code](https://github.com/jinlab-imvr/Deform3DGS) · Data: [EndoNeRF 샘플](https://github.com/med-air/EndoNeRF) · [StereoMIS (Zenodo)](https://zenodo.org/records/8154924) |
| 태스크 | 고정 시점 스테레오 내시경 영상 → 변형 조직의 동적 3DGS 재구성, 임의 시각(time) 렌더링(held-out 프레임 재현) |
| 대상 장면·해부 구조 | da Vinci 로봇 수술 장면 연조직: 사람 전립선절제술(EndoNeRF), 돼지 생체(in-vivo) 복강 장면(StereoMIS). 도구 가림·큰 조직 변형 포함 |
| 데이터 | ① EndoNeRF 데이터셋 6개 클립 전부(본문 표기) ② StereoMIS의 P2_7, P3 영상에서 3개 클립 추출(클립당 4–5초, 30 fps). 각 장면 프레임을 학습:테스트 = 7:1로 분할(EndoSurf 방식). StereoMIS depth는 RAFT 스테레오로 추정(README) |
| 핵심 지표 | EndoNeRF: PSNR 37.90 · SSIM 95.84% · LPIPS 0.06 · 학습 64초 · 338.80 FPS. StereoMIS: 30.48 · 82.74% · 0.21 · 66초 · 330.37 FPS (Table 1). 학습 1분 예산에서 PSNR 37.90 vs EndoGaussian 35.81 (Table 2). depth·geometry 오차는 **미보고** |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#novel-view-synthesis` `#3D-gaussian-splatting` `#dynamic-3DGS` `#deformable-tissue` `#surgical-scene-reconstruction` `#stereo-endoscopy` `#real-time-rendering` `#fast-training` `#EndoNeRF-dataset` `#StereoMIS` `#MICCAI2024`

---

## 1. 3줄 요약

1. **문제** — EndoNeRF·EndoSurf 같은 NeRF 계열은 학습이 시간 단위이고 렌더가 느려 수술 중 쓸 수 없다. LerPlane, 4DGS·EndoGaussian은 feature plane + MLP로 변형을 풀어서 여전히 보간·디코딩 비용이 크고, 4DGS류는 기하 prior를 덜 써서 초기 점군이 희소하다.
2. **방법** — (a) 스테레오 depth + 조직 마스크로 첫 프레임 점군을 만들고, 도구에 가려졌거나 크게 움직인 영역은 다른 프레임 점을 섞어 채운다(MAPF). (b) 각 Gaussian의 위치·회전·스케일 변화량을 "학습 가능한 중심·폭을 가진 시간 Gaussian basis × 가중치"의 합으로 표현한다(FDM). 네트워크 질의 없이 Gaussian별 파라미터만 계산하므로 빠르다.
3. **결과** — EndoNeRF 데이터에서 PSNR 37.90으로 EndoGaussian(37.66)·LerPlane(36.56)·EndoNeRF(35.55)보다 높고, 학습 138초 → 64초, 렌더 128 → 338 FPS로 EndoGaussian 대비 2배 이상 빠르다(Table 1). 학습 시간을 1분으로 묶으면 차이가 더 커진다(Table 2: 37.90 vs 35.81).

## 2. 그림으로 보는 논문

> arXiv HTML v3의 figure anchor와 arXiv PDF 페이지(`#page=N`)로 링크했다. Table 2·3은 HTML에서 같은 줄에 나란히 배치되어 있어 Table 3 anchor로 함께 연결했다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 고정 시점 스테레오 내시경 영상<br/>RGB C_i, 스테레오 depth D_i<br/>조직 마스크 M_i, intrinsic K"] --> B["프레임별 역투영<br/>P_i = K^-1 D_i (I_i ⊙ M_i)"]
    B --> C["MAPF 초기화<br/>P_c = P_0에서 시작<br/>평균 영상과 색 차이 큰 픽셀 + 첫 프레임 도구 영역 마스크 F<br/>F 영역 점을 다른 프레임 P_i에서 가져와 합침"]
    C --> D["Canonical Gaussians G_c<br/>위치 mu, 회전 r, 스케일 s, opacity, SH"]
    D --> E["FDM: 시각 t에서 Gaussian별 변형<br/>psi(t) = sum_j omega_j · exp(-(t - theta_j)² / 2 sigma_j²)<br/>basis B = 17개, mu·r·s 각 축마다"]
    E --> F["Deformed Gaussians G_t<br/>mu + psi_mu(t), r + psi_r(t), s + psi_s(t)"]
    F --> G["3DGS rasterization<br/>렌더 색 C, 렌더 depth D"]
    G --> H["손실: 조직 마스크 안에서<br/>L1(색) + L1(inverse depth)"]
    H --> E
    H --> D
    G --> I["출력: 임의 시각 렌더<br/>약 330–339 FPS"]
```

opacity와 SH 색은 시간에 따라 변하지 않는다(Fig. 1의 Gaussian 속성 그림). 카메라 포즈는 입력으로 받지만 README는 "fixed-view settings만 지원"한다고 명시한다. 따라서 평가는 같은 시점의 held-out 시각 프레임을 재현하는 것이다.

### 2.2 핵심 Figure 해설

#### Fig. 1 — Deform3DGS 구조 ([원문 보기](https://arxiv.org/html/2405.17835v3#S2.F1), [PDF p.3](https://arxiv.org/pdf/2405.17835v3#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 점군 초기화(MAPF), (b) Flexible Deformation Modeling, (c) 3D Gaussian Splatting과 손실 | (a) 위에서 프레임별 점군 P_i와 첫 프레임 C_0, D_0가 MAPF로 합쳐진다. (b) 가운데 장면이 시간축을 따라 변형되고, 아래 빨강·노랑·초록 곡선이 위치·회전·스케일 변형 곡선 psi(t). 왼쪽 "learnable basis"를 더해 곡선을 만든다. (c) 렌더 색·depth를 GT 영상·stereo depth와 비교 | 변형 = "Gaussian마다 독립적인 1차원 시간 곡선 몇 개". 국소적인 Gaussian basis라서 가까운 시각은 연속, 먼 시각은 거의 독립이다. 기존 Fourier/polynomial basis처럼 한 시각의 수정이 전체 궤적에 퍼지지 않는다는 것이 설계 동기 |

#### Fig. 2 — 정성 비교 ([원문 보기](https://arxiv.org/html/2405.17835v3#S3.F2), [PDF p.8](https://arxiv.org/pdf/2405.17835v3#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| EndoNeRF 데이터 2장면, StereoMIS 2장면에서 EndoNeRF · LerPlane · EndoGaussian · Ours 렌더와 Reference | 열 = 방법, 행 = 장면. 초록 박스가 확대 영역, 각 렌더 왼쪽 위에 PSNR 수치가 작게 찍혀 있다(해상도상 판독 불가). Reference에는 도구가 보이지만 렌더는 도구를 제거한 조직만 보인다 | 본문 서술: Ours가 외관 디테일과 복잡한 움직임을 더 잘 보존하지만, **EndoGaussian과는 눈으로 구분되는 차이가 없다**(저자 명시). 즉 품질은 동급, 차별점은 속도 |

#### Table 1·2·3 — 정량 결과와 구성요소 분석 ([Table 1 원문](https://arxiv.org/html/2405.17835v3#S3.T1), [Table 2·3 원문](https://arxiv.org/html/2405.17835v3#S3.T3), [PDF p.7](https://arxiv.org/pdf/2405.17835v3#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Table 1 품질·학습 시간·렌더 속도, Table 2 학습 1분 예산 비교, Table 3 변형 모델 교체·MAPF 제거 | Table 1에서 Time은 학습 초, Speed는 렌더 FPS. bold = 최고, 밑줄 = 차선 | 품질(PSNR)은 0.2 dB 수준의 근소 우위, 속도는 2배 이상. "시간을 묶으면" 품질 차이가 2 dB 이상 벌어진다(Table 2) |

**실패 사례**: 논문은 실패 사례 그림을 싣지 않았다. 표에서 읽히는 약점은 (1) **SSIM은 두 데이터 모두 EndoGaussian보다 근소하게 낮다**(95.84 vs 95.89, 82.74 vs 82.75), (2) StereoMIS(돼지, 더 다양한 해부 구조)에서는 모든 방법이 PSNR 30 안팎·SSIM 83% 이하로 크게 떨어진다(EndoNeRF 데이터 대비 PSNR 약 7 dB 낮음). 즉 장면이 복잡해지면 이 계열 전체가 아직 약하다. (3) 도구 아래 조직은 다른 프레임에서 보였을 때만 복원된다(MAPF 설계상).

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Table 1, EndoNeRF 데이터셋 PSNR:

```mermaid
xychart-beta
    title "Table 1 EndoNeRF 데이터 PSNR (dB)"
    x-axis ["EndoNeRF", "LerPlane", "EndoGaussian", "Deform3DGS"]
    y-axis "PSNR (dB)" 30 --> 40
    bar [35.55, 36.56, 37.66, 37.90]
```

Table 1, StereoMIS PSNR:

```mermaid
xychart-beta
    title "Table 1 StereoMIS PSNR (dB)"
    x-axis ["EndoNeRF", "LerPlane", "EndoGaussian", "Deform3DGS"]
    y-axis "PSNR (dB)" 25 --> 35
    bar [28.86, 29.46, 30.25, 30.48]
```

Table 1, EndoNeRF 데이터 학습 시간(초). EndoNeRF는 21,600초라 축에서 뺐다:

```mermaid
xychart-beta
    title "Table 1 학습 시간 (초, EndoNeRF 데이터, EndoNeRF 21600초 제외)"
    x-axis ["LerPlane", "EndoGaussian", "Deform3DGS"]
    y-axis "학습 시간 (s)" 0 --> 700
    bar [600, 138, 64]
```

Table 1, EndoNeRF 데이터 렌더링 속도(FPS):

```mermaid
xychart-beta
    title "Table 1 렌더링 속도 (FPS, EndoNeRF 데이터)"
    x-axis ["EndoNeRF", "LerPlane", "EndoGaussian", "Deform3DGS"]
    y-axis "FPS" 0 --> 360
    bar [0.03, 1.45, 128.13, 338.80]
```

Table 2, 학습 약 1분 예산에서 PSNR:

```mermaid
xychart-beta
    title "Table 2 학습 1분 예산 PSNR (dB)"
    x-axis ["LerPlane", "EndoGaussian", "Deform3DGS"]
    y-axis "PSNR (dB)" 0 --> 40
    bar [22.75, 35.81, 37.90]
```

### 3.2 핵심 수치 표

Table 1 — 단일 RTX A5000에서 측정(타 방법의 시간·속도도 저자가 같은 하드웨어로 재측정):

| 데이터 | 방법 | PSNR ↑ | SSIM (%) ↑ | LPIPS ↓ | 학습 (초) ↓ | 렌더 (FPS) ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| EndoNeRF | EndoNeRF (MICCAI 2022) | 35.55 | 93.02 | 0.09 | 21600 | 0.03 |
| EndoNeRF | LerPlane | 36.56 | 94.36 | 0.07 | 600 | 1.45 |
| EndoNeRF | EndoGaussian (동시기 연구) | 37.66 | **95.89** | 0.06 | 138 | 128.13 |
| EndoNeRF | **Deform3DGS** | **37.90** | 95.84 | 0.06 | **64** | **338.80** |
| StereoMIS | EndoNeRF | 28.86 | 74.15 | 0.27 | 21600 | 0.03 |
| StereoMIS | LerPlane | 29.46 | 77.73 | **0.20** | 600 | 1.52 |
| StereoMIS | EndoGaussian | 30.25 | **82.75** | 0.21 | 151 | 134.50 |
| StereoMIS | **Deform3DGS** | **30.48** | 82.74 | 0.21 | **66** | **330.37** |

Table 2 — 학습 약 1분으로 제한: LerPlane 22.75 / 82.13%, EndoGaussian 35.81 / 94.67%, **Deform3DGS 37.90 / 95.84%**.

- EndoGaussian의 시간·속도는 원 논문 보고값과 다르며, 하드웨어 차이 때문이라고 저자가 밝혔다.
- **수치 일관성 메모**: (1) 같은 EndoNeRF가 원 논문 Table 1에서는 PSNR 29.831(6클립, 분할 미기술)이지만 여기서는 35.55(7:1 분할)다. 프로토콜이 달라 직접 비교 불가. (2) 본문은 "EndoNeRF 6개 장면 전부"를 썼다고 하지만, 공개 저장소 README는 EndoNeRF 데이터의 "two available examples"만 안내하고 StereoMIS 폴더 예시도 2개(stereo_seq_1, 2)만 보인다. 나머지 클립 확보 경로는 **원문 미확인**(EndoNeRF 저자 Qi Dou가 공동 저자). (3) Table 1의 "Time 21600"은 EndoNeRF를 실제로 6시간 돌린 측정인지 근사값인지 **원문 미확인**.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 3 — EndoNeRF 데이터셋:

| 제거·변경한 구성요소 | 성능 변화 (PSNR / SSIM % / 학습 초) | 해석 |
| --- | --- | --- |
| FDM → HexPlane feature plane (Ours-HexPlane, 4DGS 방식) | 37.13 / 95.51 / 108 | 표현력은 좋지만 학습이 1.7배 느리다 |
| FDM → Fourier + polynomial basis (Ours-FPS) | 37.08 / 95.29 / 60 | 가장 빠르지만 복잡한 변형 표현력 부족(−0.82 dB) |
| MAPF 제거(첫 프레임 점군만) | 37.47 / 95.62 / 61 | −0.43 dB. 도구 가림·움직임 영역 초기화가 효과 있음 |
| **Full (FDM + MAPF)** | **37.90 / 95.84 / 64** | FPS 대비 4초 늘고 0.82 dB 상승 |

표에는 "Ours-PFS"로, 본문에는 "Ours-FPS"로 적혀 있다(오타로 보임). 또 Method 절 첫 문단은 "Sec. 2.5"를 참조하지만 논문에 2.5절은 없다(최적화는 2.4절).

## 4. 방법 핵심

- **입력/출력**: 스테레오 내시경 영상(좌측 RGB, 스테레오 depth: EndoNeRF는 데이터 제공 depth, StereoMIS는 RAFT), 조직(비도구) 마스크, intrinsic K, 프레임별 extrinsic T_i, 시간 t ∈ [0, 1] → 임의 시각의 렌더 RGB·depth.
- **백본**: 원 3DGS 래스터라이저(depth 렌더 가능한 diff-gaussian-rasterization 변형) + Gaussian별 변형 파라미터. 변형용 MLP·feature plane 없음.
- **핵심 아이디어**:
  1. **FDM**: 기존 Gaussian-Flow의 Fourier/polynomial basis는 전역 함수라 한 시각의 수정이 전체 궤적에 영향을 준다. 이를 학습 가능한 중심 theta·폭 sigma를 가진 국소 Gaussian basis로 바꿨다. 위치·회전·스케일 각 성분마다 basis B = 17개(식 3–4).
  2. **MAPF**: 첫 프레임 점군에서 도구에 가려 생긴 구멍과 큰 움직임 영역(평균 영상과 색 차이가 임계값 이상)을 마스크 F로 잡고, 해당 픽셀의 다른 프레임 점을 합쳐 canonical 점군을 촘촘하게 만든다(식 5–6). 본문은 두 조건을 "combining"한다고 쓰지만 식 6은 두 항의 원소곱이라 교집합으로 읽힌다(해석 차이 있음).
  3. 점군을 처음부터 촘촘히 주고 초기 600 iteration은 densification을 멈춰 학습을 안정화.
- **손실 함수**: 조직 마스크 내 색 L1 + inverse depth L1, 단순 합(식 7).
- **학습 설정**: 3000 iteration, 초기 learning rate 1.6 × 10⁻³, 단일 NVIDIA RTX A5000, PyTorch. 장면당 약 1분.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 학습 64초·렌더 338 FPS. 수술 중(intraoperative) 재구성이 현실적인 수준으로 내려왔다 | **고정 시점 전제**(README 명시). 카메라가 움직이는 장면, 큰 시점 이동 novel view는 미검증 |
| 변형 모델이 Gaussian별 파라미터뿐이라 구현·이식이 쉽고, 네트워크 질의가 없어 빠르다 | 품질은 EndoGaussian과 동급(SSIM은 근소 열세, 정성 차이 없음). 기여의 핵심은 속도 |
| 두 데이터셋(사람·돼지)과 같은 하드웨어 재측정으로 공정한 속도 비교 | depth·표면 정확도 지표 없음. "reconstruction"이라 하지만 평가는 photometric만 |
| 1분 예산 비교(Table 2)로 "시간 대비 품질"을 보여준 점이 실용적 | 클립이 짧다(4–5초, 수십~수백 프레임). 긴 시술 영상에서 basis 17개로 충분한지 미검증 |
| 코드 공개, 설정이 단순(3000 iter) | 코드 라이선스가 Inria/MPII Gaussian-Splatting License(비상업 연구 전용). StereoMIS는 CC BY-NC-SA 4.0 |

**재현성**: 코드 ☑ (LICENSE.md = Gaussian-Splatting License, Inria·MPII 소유, **비상업 연구 목적만 허용**) · 가중치 ☐ (Release 없음, 장면별 1분 학습이라 큰 문제는 아님) · 데이터 ◐ (EndoNeRF 샘플 2클립 공개·이용 조건 미표기, StereoMIS는 Zenodo 공개·CC BY-NC-SA 4.0으로 검색됨, 레코드에서 최종 확인 권장. 논문의 StereoMIS 3클립 정확한 구간은 README에 일부만 표시).

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **실시간 동적 재구성의 기준선**: 학습 1분·렌더 300 FPS대라 시술 중 반복 업데이트가 가능한 첫 후보다. 구강 카메라 영상 + 스테레오(또는 다른 depth) + 도구 마스크만 있으면 데이터 형식(EndoNeRF 형식)이 같아 바로 돌려볼 수 있다.
  - **MAPF 아이디어**: 핸드피스·미러·석션이 치아를 가린 첫 프레임에서 시작해도, 다른 프레임에서 보인 점을 모아 초기화하면 가림 구멍을 줄일 수 있다. 구강에서는 더 나아가 **IOS mesh 표면 점을 초기 Gaussian으로 바로 쓰는 것**이 자연스러운 확장이다(DentalGS가 IOS로 초기화하는 것과 같은 방향).
  - **Gaussian별 시간 곡선**: 혀·볼·치은처럼 국소적으로 움직이는 부위만 변형 파라미터를 주고 치아 Gaussian은 변형 0으로 고정하는 식의 분리가 구조상 쉽다(Gaussian 단위 파라미터라서).
- **주의할 점**:
  - **고정 시점 한계**: 로봇 장착 카메라는 움직인다. 포즈는 로봇 kinematics + hand-eye calibration으로 줄 수 있지만, 이 코드는 fixed-view만 지원하므로 포즈 처리를 직접 검증해야 한다. 환자 머리 움직임은 변형이 아니라 강체 포즈로 분리해야 치아 형상이 무너지지 않는다.
  - **침·법랑질 정반사**: 3DGS의 SH 색은 시점 의존 하이라이트를 "떠 있는 Gaussian"으로 잘못 굳히기 쉽다(DentalGS Fig. 4 논의). opacity·SH가 시간 불변이라 시술 중 조명(무영등·LED)이 바뀌면 대응하지 못한다.
  - **geometry 검증 부재**: PSNR 37.90이 "치아 표면 오차 몇 mm"인지 말해 주지 않는다. 우리는 IOS/CBCT mesh로 렌더 depth의 mm 오차를 직접 재야 한다.
  - **짧은 클립 가정**: 4–5초 클립 기준. 수 분짜리 시술 전체를 basis 17개로 표현하면 표현력이 모자랄 수 있으므로 구간 분할(sliding window) 설계가 필요하다.
  - **라이선스**: Inria/MPII 비상업 라이선스라 제품에 포함 불가. 상용 경로는 gsplat 등 다른 라이선스의 래스터라이저로 재구현이 필요하다. StereoMIS도 NC-SA.
  - **VLA 데이터 관점**: 로봇 데이터 수집 시 동기화된 스테레오(또는 depth) + 도구 마스크 + 로봇 포즈를 같이 저장하면 이런 재구성을 사후에 돌려 새 시점 영상 증강이나 장면 상태 라벨에 쓸 수 있다. 지금 수집 포맷에 이 항목이 있는지 확인할 가치가 있다.
- **다음 액션**:
  - [ ] 치아 팬텀 + 도구 가림 스테레오 영상(고정 시점 1개, 로봇 이동 시점 1개)으로 Deform3DGS 학습 시간·FPS·PSNR 측정, 이동 시점에서 실패 양상 기록 — 담당자 미정 — 기한 미정
  - [ ] 초기 점군을 MAPF 대신 IOS mesh 샘플링 점으로 바꾸는 실험 설계(정합 오차가 초기화 품질에 미치는 영향 포함) — 담당자 미정 — 기한 미정
  - [ ] 렌더 depth와 IOS 정합 mesh 사이 표면 오차(mm) 측정 스크립트 작성 — 담당자 미정 — 기한 미정
  - [ ] 상용 가능 래스터라이저(라이선스 확인 포함) 후보 정리 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [EndoNeRF (Wang et al., 2022)](../2022/2022_Wang_EndoNeRF.md) | 선행 연구·비교 대상: 같은 데이터·형식의 NeRF 기반 원조. 학습 6시간 → 1분 |
| [3DGS (Kerbl et al., 2023)](../2023/2023_Kerbl_3DGS.md) | 직접 기반: 표현·래스터라이저·라이선스 |
| [Mip-Splatting (Yu et al., 2024)](../2024/2024_Yu_MipSplatting.md) | 관련: 3DGS 앨리어싱 보정. 구강 카메라 거리 변화가 클 때 고려 대상 |
| [2DGS (Huang et al., 2024)](../2024/2024_Huang_2DGS.md) | 관련: 표면 정확도 중심 Gaussian 표현. geometry 지표가 필요한 우리 쪽에서 비교 후보 |
| [Instant-NGP (Müller et al., 2022)](../2022/2022_Muller_InstantNGP.md) | 배경: 빠른 NeRF 학습. LerPlane 같은 가속 계열의 배경 |
| [DentalSplat (2025)](../2025/2025_DentalSplat.md) | 응용: 구강 사진 NVS(정적, 포즈 미지). 동적 변형은 다루지 않음 |
| [DentalGS (2026)](../2026/2026_DentalGS.md) | 응용: IOS prior로 초기화·포즈 추정. 초기화 아이디어가 MAPF와 같은 축 |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../../ios/2022/2022_BenHamadou_Teeth3DS.md) | 우리 쪽 IOS mesh 데이터: 초기화·geometry GT 후보 |
| EndoGaussian (Liu et al., arXiv 2024) [10] | 비교 대상(동시기): 4DGS식 HexPlane 변형. 품질 동급, 속도 절반. 별도 리뷰 없음 |
| LerPlane (Yang et al., 논문 인용은 arXiv 2023) [18] | 비교 대상: 4D feature plane 기반 빠른 NeRF. 별도 리뷰 없음 |
| Gaussian-Flow (Lin et al., 논문 인용은 arXiv 2023) [8] | FDM의 직접 선행: Fourier + polynomial per-Gaussian 궤적. 별도 리뷰 없음 |
| StereoMIS (Hayoz et al., IJCARS 2023) [3] | 평가 데이터: da Vinci Xi 돼지 생체 스테레오 영상. 별도 리뷰 없음 |
