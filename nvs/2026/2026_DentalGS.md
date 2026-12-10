# [DentalGS] DentalGS: Pose-Free 3D Gaussian Splatting from Five Intraoral Images for Novel View Synthesis

> **한 줄 요약**: 교정 후 구내 사진 5장만으로 새 시점을 만들기 위해, 환자의 **교정 전 IOS(구강 스캔) mesh**를 FDI 번호가 붙은 Gaussian 초기 점군과 포즈 추정 기준으로 쓰고(치아 중심 PnP 반복), 사진 5장으로 만든 손상–복원 영상 쌍으로 RepairNet을 학습해 부족한 시점을 보충하며, 물리 기반 반사 모델 Gaussian으로 조명 불일치를 줄여서, 5장 입력 PSNR 26.20 / SSIM 0.9358(차순위: PSNR은 복원 전 GaussianObject 21.43, SSIM은 3DGSPro 0.8136)을 얻었다(Table 1). LPIPS는 GaussianObject가 더 좋다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Honghao Dai 외 4명 (Yuanfeng Zhou\*, Guangshun Wei, Zhihao Li, Wenping Wang; \*교신) · Shandong University 소프트웨어학원(Dai, Zhou, Wei, Li), Texas A&M University(Wang) |
| 학회/저널 · 연도 | AAAI-26 (The Fortieth AAAI Conference on Artificial Intelligence, 2026-01 싱가포르; Underline 강연 일자 2026-01-25), Proceedings of the AAAI Conference on Artificial Intelligence vol. 40 no. 5, pp. 3461–3469, DOI 10.1609/aaai.v40i5.37343, 게재 2026-03-14 (Crossref 확인). Oral 여부는 검색 결과(저자 홈페이지 인용)에만 있고 직접 확인 못함 |
| 링크 | [Paper (AAAI OJS)](https://ojs.aaai.org/index.php/AAAI/article/view/37343) · [PDF](https://ojs.aaai.org/index.php/AAAI/article/download/37343/41305) · [DOI](https://doi.org/10.1609/aaai.v40i5.37343) · [Talk (Underline)](https://underline.io/lecture/140971-dentalgs-pose-free-3d-gaussian-splatting-from-five-intraoral-images-for-novel-view-synthesis) · arXiv: 없음(찾지 못함) · Code: 없음 · Data: 비공개 |
| 태스크 | 교정 후 구내 사진 5장(포즈 없음) + 교정 전 IOS mesh → 장면별 3DGS로 구강 새 시점 합성(원격 교정 모니터링) |
| 대상 장면·해부 구조 | 개구기로 벌린 구강의 상·하악 치열과 치은. 치아는 ISO-FDI 번호별 분리. 교정 전(IOS)과 교정 후(사진) 사이 치아 이동이 있는 상황 |
| 데이터 | 자체 구축: 여러 병원에서 모은 상·하악 IOS mesh 20세트(치아 분할은 Zhuang et al. 2023 방법), 대응 5장 사진(5616 × 3744, SAM으로 분할), 원격 상황 모사용으로 초기 스캔 2년 뒤 스마트폰 구내 사진(4096 × 3072). MCF(Xie et al. 2024)로 교정 후 치아 배치를 예측해 초기 기하로 사용. 비공개. 학습/평가 시점 분할과 7장 설정의 추가 2장 출처는 **원문 미확인** |
| 핵심 지표 | 5장 입력: PSNR 26.20 · SSIM 0.9358 · LPIPS 0.2689. 7장 입력: 26.86 · 0.9381 · 0.2281 (Table 1). 포즈: 임상 범위 초기 오차에서 회전 0.4294° · 이동 1.2625 mm. 학습 시간·FPS·GPU **원문 미기재**. 치아 형상 오차(mm) **미보고** |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#novel-view-synthesis` `#3D-gaussian-splatting` `#sparse-view` `#pose-free` `#intraoral-scan-prior` `#FDI` `#PnP` `#image-restoration` `#relighting` `#orthodontics` `#teledentistry` `#AAAI2026`

---

## 1. 3줄 요약

1. **문제** — 원격 교정 모니터링에서 구내 사진 5장으로 새 시점을 만들려면 (1) 사진 간 겹침이 작고 치아 표면이 매끈해 COLMAP 포즈 추정이 실패하고, (2) 5장으로는 3DGS가 과적합해 기하가 깨지며, (3) 구강이 어둡고 외부 광원에 의존해 시점마다 조명(정반사·그림자)이 크게 달라 floater가 생긴다.
2. **방법** — 환자별 교정 전 IOS를 prior로 쓴다. ① IOS를 사진에 맞춰(MCF) 교정 후 치아 점군을 예측하고, FDI 번호별 치아 3D 중심 ↔ 사진 속 치아 2D 중심으로 PnP를 돌리되 "카메라에서 처음 보이는 점"만으로 중심을 다시 계산하는 반복으로 가림 오차를 줄인다. ② 학습 중 3DGS 렌더를 이용해 4종류 손상–정답 영상 쌍을 만들고 U-Net RepairNet을 학습해 새 시점 렌더를 복원한다. ③ SH 대신 albedo·normal·roughness·metallic을 가진 반사 모델 Gaussian을 GT 5장 + 복원 영상으로 공동 감독한다.
3. **결과** — 5장 입력에서 PSNR 26.20 / SSIM 0.9358로 3DGS(19.71 / 0.8083), 3DGSPro(19.42 / 0.8136), ZeroRF(15.06 / 0.7147), GaussianObject(20.91 / 0.8044)보다 높다. 단 LPIPS는 GaussianObject(0.2438)·복원 전 GaussianObject(0.2566)가 더 낮다(Table 1).

## 2. 그림으로 보는 논문

> AAAI 출판 PDF의 페이지(`#page=N`, PDF 1쪽 = 본문 3461쪽)로 링크했다. arXiv 판이 없어 HTML figure anchor는 쓸 수 없다. OJS는 봇 차단 페이지가 먼저 뜰 수 있으니 브라우저로 열면 된다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 교정 후 구내 사진 5장, 포즈 없음<br/>+ 교정 전 IOS mesh"] --> B["Stage 1a: 기하 초기화<br/>MCF로 IOS를 사진 윤곽에 맞춰<br/>교정 후 치아 점군 예측, ISO-FDI 라벨"]
    B --> C["Stage 1b: Iterative Camera Pose Fitting<br/>치아별 3D 중심 ↔ 2D 픽셀 중심 PnP<br/>view frustum 광선의 첫 교차점만으로 중심 재계산, N회 반복"]
    C --> D["3DGS G0: Train pool(초기 상·하 시점)만으로 최적화"]
    D --> E["Stage 2: Progressive Pair Generation<br/>Optimization / Correlation / Corrupted / Noisy pairs<br/>후보 시점을 하나씩 Train pool로 옮기며 손상–정답 쌍 생성"]
    E --> F["Stage 3: RepairNet 학습<br/>U-Net, 입력 = 렌더 RGB + depth + FDI class (5ch)<br/>조건 = pseudo-normal + depth gradient (4ch)<br/>출력 = albedo 3ch + specular 2ch → 물리 기반 shading"]
    F --> G["임의 시점 샘플 → 손상 렌더 → RepairNet 복원"]
    G --> H["Stage 4: Lighting-aware 3DGS<br/>Gaussian별 albedo, normal, roughness, metallic, bias<br/>DarkGS식 반사 렌더링(SH 대체)"]
    A --> H
    H --> I["손실: GT 5장에 L1 + SSIM<br/>복원 영상에 5x5 AvgPool 구조 L1 + VGG perceptual + SSIM"]
    I --> H
    H --> J["출력: 새 시점 구강 렌더"]
```

### 2.2 핵심 Figure 해설

#### Fig. 1 — 4단계 파이프라인 ([원문 보기, PDF p.3](https://ojs.aaai.org/index.php/AAAI/article/download/37343/41305#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Stage 1 포즈 추정(IOS & 사진 → PnP → 2D–3D 대응 → view frustum), Stage 2 쌍 생성(Train pool ↔ Candidates pool), Stage 3 RepairNet 복원, Stage 4 공동 감독 Gaussian 최적화 | 왼쪽에서 오른쪽으로 단계 진행. Stage 2의 초록 점선 박스가 손상–GT 영상 쌍, Stage 4의 "Joint Sup"이 GT + 복원 영상 공동 감독 | 포즈 없는(pose-free) 성립의 근거는 **IOS라는 강한 환자별 기하 prior**다. 범용 prior(DUSt3R 등)를 쓰는 DentalSplat과 정반대 전략 |

#### Fig. 2 — 손상–복원 쌍 4종류 ([원문 보기, PDF p.3](https://ojs.aaai.org/index.php/AAAI/article/download/37343/41305#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Noisy(검은 화살표), Optimization(파랑), Correlation(초록), Corrupted(노랑) 쌍 생성 | Π_train에서 시작한 G0를 후보 시점으로 최적화해 가며 G_t로 렌더. 오른쪽에 각 쌍의 예시 | 난이도 스펙트럼: Noisy(학습 끝난 모델에 노이즈) < Correlation(겹치는 시점) < Optimization(최적화 궤적 전체) < Corrupted(겹침 없는 시점). 사진 5장에서 복원 학습 데이터를 "자가 생성"하는 핵심 장치 |

#### Fig. 3·4 — RepairNet 구조와 조명 문제 ([원문 보기, PDF p.4](https://ojs.aaai.org/index.php/AAAI/article/download/37343/41305#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 3: 손상 렌더·depth·semantic을 받아 기하 단서로 복원하는 이중 branch U-Net. Fig. 4: (a) 광원이 바뀔 때 3DGS 실패 원인, (b) 조명 인식 모델 필요성, (c) 조명이 다른 실제 사례 1–3 | Fig. 4(a)의 광선 A·B·C: 특정 시점에서만 보이는 정반사 Gaussian이 다른 시점(B)에도 떠 보이고, 그림자 Gaussian이 가리는 물체 없이도 남는다(C) | 침·법랑질 정반사와 그림자가 SH 기반 3DGS에서 "유령 Gaussian"이 되는 이유를 그림으로 설명. 우리 구강 카메라 조건과 직접 같은 문제 |

#### Fig. 5 — 포즈 추정 강건성 ([원문 보기, PDF p.5](https://ojs.aaai.org/index.php/AAAI/article/download/37343/41305#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 초기 치아 점군에 노이즈 레벨 0–3을 넣었을 때 카메라 회전 오차(파랑)·이동 오차(초록)와 분산 영역 | x축 = 노이즈 레벨(1 레벨 = 이동 0.5 mm + 회전 15/π ≈ 4.77°), y축 = 오차(mm 또는 °). 초록 점선 "Common avg error" = 임상 평균 초기 오차 위치(레벨 0.83) | 임상 범위에서는 회전 0.4294°, 이동 1.2625 mm(본문). 레벨 2 부근에서 이동 오차가 튀고 분산이 커진다 |

#### Fig. 6·7 — 정성 비교: 일반 시점과 극단 시점 ([Fig. 6, PDF p.5](https://ojs.aaai.org/index.php/AAAI/article/download/37343/41305#page=5), [Fig. 7, PDF p.6](https://ojs.aaai.org/index.php/AAAI/article/download/37343/41305#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 5장·7장 입력에서 damage(손상 렌더), ZeroRF, GaussianObject, 3DGS, 3DGSPro, Ours, GT. Fig. 7은 찍기 어려운 극단 시점 | 열 = 방법, 행 = 입력 수와 시점. ZeroRF는 배경 흰색, 나머지는 검정 | ZeroRF는 형상이 무너지고, 3DGS·3DGSPro는 측방 시점에서 치아가 찢어지며, GaussianObject는 질감은 매끈하나 구조가 흔들린다. Ours는 치아 형상과 하이라이트가 가장 자연스럽다(저자 서술) |

#### Fig. 8·9 — 확산 모델 복원 vs RepairNet, RepairNet 입력 ablation ([원문 보기, PDF p.6](https://ojs.aaai.org/index.php/AAAI/article/download/37343/41305#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 8: (a) Stable Diffusion 기반(SDM) 복원은 시점마다 구조가 달라지고, (b) RepairNet은 일관. Fig. 9: (a) 전체, (b) class 맵 제거, (c) 렌더 입력 제거, (d) depth 제거 | Fig. 8(a) 위 줄 오른쪽 끝에는 치아가 아닌 질감이 생성된 사례도 보인다 | **치아 같은 강체에는 확산 모델 복원이 환각·시점 불일치를 만든다**. 실제로 GaussianObject는 SDM 복원 후 PSNR이 21.43 → 20.91로 떨어졌다 |

**실패 사례**: 논문은 Ours의 실패 그림을 따로 싣지 않는다. 읽히는 약점은 (1) 한계 절에서 저자가 밝힌 대로 **예측된(MCF) IOS 기하와 실제 치아의 차이**가 포즈·depth 단서를 거쳐 NVS 오차로 번진다, (2) Fig. 5에서 레벨 2 이상 노이즈에서 이동 오차 약 5 mm까지 커진다, (3) LPIPS는 확산 모델 기반 GaussianObject보다 나쁘다(지각 품질 열세).

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Table 1, 5장 입력 PSNR:

```mermaid
xychart-beta
    title "Table 1 5장 입력 PSNR (dB)"
    x-axis ["ZeroRF", "3DGSPro", "3DGS", "GSOBJ", "GSOBJ base", "DentalGS"]
    y-axis "PSNR (dB)" 0 --> 30
    bar [15.06, 19.42, 19.71, 20.91, 21.43, 26.20]
```

Table 1, 5장 입력 SSIM:

```mermaid
xychart-beta
    title "Table 1 5장 입력 SSIM"
    x-axis ["ZeroRF", "3DGSPro", "3DGS", "GSOBJ", "GSOBJ base", "DentalGS"]
    y-axis "SSIM" 0.6 --> 1
    bar [0.7147, 0.8136, 0.8083, 0.8044, 0.7929, 0.9358]
```

Table 1, 5장 입력 LPIPS (낮을수록 좋음, DentalGS가 1위가 아님):

```mermaid
xychart-beta
    title "Table 1 5장 입력 LPIPS (낮을수록 좋음)"
    x-axis ["ZeroRF", "3DGSPro", "3DGS", "GSOBJ", "GSOBJ base", "DentalGS"]
    y-axis "LPIPS" 0 --> 0.4
    bar [0.3691, 0.2877, 0.2935, 0.2438, 0.2566, 0.2689]
```

Table 1, 7장 입력 PSNR:

```mermaid
xychart-beta
    title "Table 1 7장 입력 PSNR (dB)"
    x-axis ["ZeroRF", "3DGSPro", "3DGS", "GSOBJ", "GSOBJ base", "DentalGS"]
    y-axis "PSNR (dB)" 0 --> 30
    bar [15.76, 24.26, 24.02, 24.71, 21.43, 26.86]
```

### 3.2 핵심 수치 표

Table 1 — 모든 기준선은 DentalGS가 추정한 카메라 포즈를 같이 쓰고 같은 설정으로 학습:

| 방법 | 5장 PSNR ↑ | 5장 SSIM ↑ | 5장 LPIPS ↓ | 7장 PSNR ↑ | 7장 SSIM ↑ | 7장 LPIPS ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| 3DGSPro (GaussianPro, ICML 2024) | 19.42 | 0.8136 | 0.2877 | 24.26 | 0.8528 | 0.2622 |
| 3DGS | 19.71 | 0.8083 | 0.2935 | 24.02 | 0.8480 | 0.2699 |
| ZeroRF (CVPR 2024) | 15.06 | 0.7147 | 0.3691 | 15.76 | 0.6901 | 0.4316 |
| GaussianObject 복원 전 (GSOBJ base) | 21.43 | 0.7929 | 0.2566 | 21.43 | 0.7929 | 0.2566 |
| GaussianObject (GSOBJ, SDM 복원) | 20.91 | 0.8044 | **0.2438** | 24.71 | 0.8559 | **0.1938** |
| **DentalGS** | **26.20** | **0.9358** | 0.2689 | **26.86** | **0.9381** | 0.2281 |

포즈 강건성(본문 + Fig. 5): 1 레벨 = 0.5 mm + 15/π°. Xie et al.(2024)이 보고한 임상 초기 오차 0.415 mm · 3.52°를 레벨 0.83으로 보고, 이 범위에서 회전 0.4294° · 이동 1.2625 mm. 큰 노이즈에서도 이동 약 5 mm, 회전 4° 이내라고 서술.

RepairNet 기하 오차 강건성(본문): 허용 오차 범위(Xie et al. 2024) 안의 점군 오차에서 복원 영상 평균 max L1 0.0499, 최소 PSNR 23.38, 최소 SSIM 0.8959.

- **수치 일관성 메모**:
  1. 본문은 "모든 방법을 일관되게 능가"한다고 쓰지만 LPIPS는 5장·7장 모두 GaussianObject가 더 좋다. 저자도 다음 문단에서 SDM의 지각 prior 때문이라고 인정한다.
  2. GSOBJ base 값이 5장·7장 열에서 완전히 같다(21.43 / 0.7929 / 0.2566). 같은 모델을 두 번 적은 것인지, 7장 결과를 잘못 옮긴 것인지 **원문 미확인**.
  3. 본문은 "Fig. 6에서 입력 시점을 늘리면 성능이 떨어질 수 있다"고 쓰지만, Table 1에서는 ZeroRF의 SSIM·LPIPS를 빼면 모든 방법이 5장 → 7장에서 좋아진다. 또 "As discussed in Section 3"이라고 쓰지만 논문 절에 번호가 없다.
  4. 레벨 0.83은 이동(0.415 / 0.5)에는 맞지만 회전은 0.83 × 4.77° ≈ 3.96°로 보고값 3.52°와 다르다.
  5. Fig. 5 그래프상 레벨 3의 회전 오차 점은 4°를 넘어 보인다(그래프 판독이라 정확값은 **원문 미확인**). 본문은 "within 4°".
  6. 포즈 이동 오차 1.2625 mm는 카메라 위치 오차이고 레벨의 0.5 mm는 점군 섭동이라 같은 단위로 비교하면 안 된다.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 2 — 손실 조합(5장 입력). L_L = 저품질 영상(RepairNet 복원 영상으로 읽힘)에 거는 손실, L_H = 고품질 영상(GT로 읽힘)에 거는 손실:

| 제거·변경한 구성요소 | 성능 변화 (PSNR / SSIM / LPIPS) | 해석 |
| --- | --- | --- |
| L_L, L_H 모두 L1만 | 24.12 / 0.8710 / 0.2770 | 출발점 |
| 둘 다 L1 + perceptual | 24.45 / 0.8819 / 0.2470 | LPIPS 큰 개선 |
| 둘 다 L1 + perceptual + struct | 24.54 / 0.8822 / 0.2461 | 소폭 |
| 둘 다 L1 + perceptual + struct + SSIM | 24.84 / 0.8880 / 0.2454 | 소폭 |
| **L_L: perc + struct + SSIM (L1 없음) / L_H: L1 + SSIM** | **26.20 / 0.9358 / 0.2689** | 최종 선택(Table 1 값과 같음). 복원 영상에는 픽셀 단위 손실을 빼고 구조·지각 손실만. SSIM 최고 |
| L_L: perc + struct + SSIM / L_H: L1 + perc + SSIM | 26.89 / 0.9027 / 0.2294 | PSNR·LPIPS는 더 좋지만 SSIM이 0.033 낮다. GT에 지각 손실을 걸면 구조 유사도가 떨어진다는 저자 해석 |

- 최종 설정은 PSNR·LPIPS가 아니라 **SSIM(구조 보존) 기준으로 선택**됐다. Table 2 마지막 줄을 택했다면 PSNR 26.89로 더 높았다.
- RepairNet 입력 ablation(Fig. 9)은 정성만 있다: 렌더 입력이 복원을 가장 쉽게 하고, depth가 기하 단서를, class 맵이 렌더와 depth 사이 다리 역할을 한다는 서술.
- Lighting-aware Gaussian, Progressive Pair Generation 각각을 뺀 정량 ablation은 **없다**.

## 4. 방법 핵심

- **입력/출력**: 교정 후 구내 사진 5장(포즈 없음, intrinsic K는 필요 — 출처 **원문 미확인**) + 교정 전 IOS mesh(치아 분할·FDI 라벨) → 장면별 3DGS, 임의 시점 렌더.
- **백본**: 3DGS + DarkGS(Zhang et al., IROS 2024)식 반사 렌더링, RepairNet = 3단 다운샘플 U-Net(DConv + residual), 이중 decoder branch(기하 조건 + attention fusion branch / albedo branch).
- **핵심 아이디어**:
  1. **IOS 기반 포즈 추정**: MCF로 IOS를 사진에 정합해 교정 후 점군을 얻고, 치아별 중심의 2D–3D 대응으로 PnP(EPnP). 반복마다 현재 포즈의 frustum 광선과 처음 만나는 점들만으로 3D 중심을 다시 계산해 "사진에 실제로 보이는 부분"의 중심과 맞춘다(Algorithm 1).
  2. **Progressive Pair Generation + RepairNet**: Train pool을 상·하 시점으로 시작해 후보 시점을 하나씩 넣으며 최적화 궤적·겹치는 시점·겹치지 않는 시점·노이즈 주입 렌더를 GT와 짝지어 복원 학습 데이터를 만든다. RepairNet은 렌더 RGB·depth·class(5ch) + pseudo-normal·depth gradient(4ch)를 받아 albedo와 specular 파라미터를 예측하고 ambient·diffuse·subsurface·Cook-Torrance 항으로 shading한다.
  3. **Lighting-aware Gaussian**: Gaussian마다 albedo c, normal n, roughness, metallic, bias s를 두고 (I_g + s)·f_r(...)로 색을 계산(식 6)해 SH를 대체.
- **손실 함수**: λ1·L1(GT) + λ2·구조(5×5 AvgPool L1, 복원 영상) + λ3·SSIM(둘 다) + λ4·VGG perceptual(복원 영상)(식 7–11). λ 값 **원문 미확인**.
- **학습 설정**: GPU·iteration·학습 시간·렌더 FPS 모두 **원문 미기재**. RepairNet이 사례별로 학습되는지 데이터셋 단위인지는 명시적 서술이 없다. 향후 과제에 "데이터가 늘면 재학습 없이 쓰는 사전학습 feed-forward 복원 모델로 발전"을 적은 것으로 보아 현재는 사례별 학습으로 읽힌다(추정).

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 환자별 IOS를 prior로 써서 포즈·초기 기하 문제를 해결. 치과 임상에서 실제로 존재하는 데이터를 활용한 현실적 설계 | 평가 데이터 20세트로 작고, 학습/테스트 시점 분할·7장 설정 구성이 불명확 |
| 확산 모델 복원 대신 기하 단서를 쓰는 U-Net 복원으로 치아 같은 강체의 환각·시점 불일치를 피함(Fig. 8, PSNR 21.43 → 20.91 사례) | 치아 형상·교합 오차(mm) 지표가 없다. 포즈 오차만 mm·°로 보고 |
| 정반사·그림자를 SH 대신 물리 기반 반사 모델로 다룸. 구강 조명 문제를 명시적으로 모델링한 첫 사례 중 하나 | LPIPS는 GaussianObject보다 나쁘고, 최종 손실 설정은 SSIM 기준으로 골라 PSNR이 더 높은 설정을 버렸다 |
| 포즈 추정의 노이즈 강건성을 임상 오차 분포에 맞춰 보정한 스트레스 테스트 | 코드·데이터 비공개. 학습 시간·GPU 미기재. 구성요소별 정량 ablation 부족(조명 모델, 쌍 생성 전략) |
| 모든 기준선에 같은 추정 포즈를 줘서 표현·학습 전략만 비교 | 교정 후 기하는 실제 측정이 아니라 MCF **예측**값에 의존(저자 한계 명시). 본문 수치 불일치 여러 건(3.2절) |

**재현성**: 코드 ☐ · 가중치 ☐ · 데이터 ☐ (공개 계획 언급 없음). 논문 PDF는 AAAI 오픈 액세스(저작권 AAAI, "All rights reserved"). 재구현 시 쓰게 될 GaussianObject·3DGS·SAM·MCF 구현의 라이선스는 이 리뷰에서 확인하지 않았다(3DGS는 Inria/MPII 비상업).

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **IOS를 포즈·초기화 prior로 쓰는 설계는 우리에게 거의 그대로 맞는다.** 우리는 환자별 IOS와 CBCT가 이미 있다. 로봇 카메라 영상에서 FDI 번호별 치아를 분할하고, IOS 치아 중심과 PnP로 카메라 포즈를 구하는 방법(Algorithm 1)은 로봇 kinematics 포즈의 검증·보정 신호로도 쓸 수 있다. 시술 중에는 치아 이동이 없으므로 MCF 같은 "교정 후 예측" 단계 없이 IOS를 그대로 써도 되어, 논문의 최대 오차원(예측 기하 오차)이 사라진다.
  - **가림 인식 중심 재계산**: 도구·혀가 치아를 가리면 2D 치아 중심이 치우친다. "현재 포즈에서 실제로 보이는 점만으로 3D 중심 재계산"은 도구 가림이 잦은 우리 장면에 더 중요하다.
  - **조명 모델**: 구강 내 카메라 + 링 LED는 광원이 카메라와 같이 움직이는 조건이라 시점마다 하이라이트가 바뀐다. Fig. 4의 진단(정반사 → 유령 Gaussian)은 우리 3DGS 실험에서 먼저 확인해야 할 실패 모드다. 광원 위치를 로봇 kinematics로 알 수 있으므로 논문보다 유리한 조건에서 반사 모델을 쓸 수 있다.
  - **확산 복원 주의**: 치아에서는 생성형 복원이 환각을 만든다는 정량 근거(GSOBJ PSNR 하락)가 있다. VLA 학습용 새 시점 영상 증강에 생성형 NVS를 쓸 때도 치아 형상이 바뀌지 않는지 IOS로 검사해야 한다.
- **주의할 점**:
  - **장면 조건 차이**: 사진은 개구기 + 외부 카메라(5616 × 3744, 촬영 장비 미기재)와 스마트폰. 구강 안 근거리 카메라의 좁은 FOV·김서림·침·도구 가림·환자 움직임은 다루지 않는다. 장면은 정적이라 가정한다.
  - **검증 규모**: 20세트, 기하 지표 없음, 코드 없음. 결과를 그대로 믿기보다 우리 팬텀·IOS로 재현해야 한다.
  - **포즈 정확도의 의미**: 임상 범위에서 카메라 이동 오차 1.26 mm는 로봇 툴 위치 결정에는 큰 값이다. NVS용으로는 충분해도 로봇 제어용 포즈 추정으로 쓰려면 별도 정밀화가 필요하다.
  - **치아 분할 의존**: 사진 분할(SAM)과 IOS 치아 분할·FDI 라벨 품질이 포즈의 전제다. 결손치·보철·브래킷이 있으면 FDI 대응이 깨질 수 있다.
- **다음 액션**:
  - [ ] 치아 팬텀 + 해당 IOS로 Algorithm 1(치아 중심 PnP + 가시점 중심 재계산)을 재구현해 로봇 kinematics 포즈와 오차 비교 — 담당자 미정 — 기한 미정
  - [ ] 같은 팬텀에서 3DGS(SH) vs 반사 모델 Gaussian의 하이라이트 floater 비교, 광원 위치를 kinematics로 넣는 변형 시험 — 담당자 미정 — 기한 미정
  - [ ] IOS mesh 표면 샘플링 점으로 Gaussian을 초기화했을 때 5·7·12시점 새 시점 PSNR과 IOS 대비 렌더 depth 오차(mm) 측정 — 담당자 미정 — 기한 미정
  - [ ] IOS 치아 분할·FDI 라벨 파이프라인(Teeth3DS 계열 모델)과 구강 영상 치아 분할 모델의 연결 가능성 정리 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [3DGS (Kerbl et al., 2023)](../2023/2023_Kerbl_3DGS.md) | 직접 기반·비교 대상: 5장 입력 PSNR 19.71 |
| [DentalSplat (2025)](../2025/2025_DentalSplat.md) | 가장 가까운 비교 대상: 같은 원격 교정 NVS 문제를 IOS 없이 DUSt3R prior + optical flow로 푼다(3장 사진). 두 논문은 서로를 비교하지 않음 |
| [Mip-Splatting (Yu et al., 2024)](../2024/2024_Yu_MipSplatting.md) | 관련: 근거리·원거리 시점 혼재 시 3DGS 앨리어싱 보정 |
| [2DGS (Huang et al., 2024)](../2024/2024_Huang_2DGS.md) | 관련: normal·표면이 명확한 Gaussian. 반사 모델의 normal 추정과 결합 후보 |
| [CAT3D (Gao et al., 2024)](../2024/2024_Gao_CAT3D.md) | 대조: 확산 모델로 시점 보충. 이 논문이 치아에서 피하려 한 방향 |
| [MVSplat (Chen et al., 2024)](../2024/2024_Chen_MVSplat.md) | 대조: 포즈 필요 feed-forward sparse-view 3DGS |
| [AnySplat (2025)](../2025/2025_AnySplat.md) | 대조: 포즈 없는 feed-forward 3DGS. 저자가 향후 과제로 언급한 "feed-forward 복원"과 같은 방향 |
| [Deform3DGS (Yang et al., 2024)](../2024/2024_Yang_Deform3DGS.md) | 대조: 동적 장면 3DGS. 이 논문은 정적 가정 |
| [EndoNeRF (Wang et al., 2022)](../2022/2022_Wang_EndoNeRF.md) | 대조: 의료 NVS 선행(수술 내시경) |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../../ios/2022/2022_BenHamadou_Teeth3DS.md) | 우리 쪽 IOS 데이터·치아 분할 기준: 이 논문의 IOS 치아 분할·FDI 라벨 단계에 해당 |
| GaussianObject (Yang et al., arXiv 2024) | 주요 비교 대상: 4장 입력 물체 재구성 + 확산 복원. RepairNet의 영감. 별도 리뷰 없음 |
| MCF — Xie et al., TVCG 2024 "Tooth Motion Monitoring in Orthodontic Treatment by Mobile Device-based Multi-view Stereo" | 직접 기반: IOS를 사진에 맞춰 교정 후 치아 배치 예측. Wei·Wang 공동 저자. 별도 리뷰 없음 |
| TeethDreamer (Xu et al., MICCAI 2024) | 관련: 구내 사진 5장 → 3D 치아 재구성(확산 기반). 저자가 환각 위험을 지적. 별도 리뷰 없음 |
| DarkGS (Zhang et al., IROS 2024) | 직접 기반: 동적 광원 3DGS 반사 모델. 별도 리뷰 없음 |
