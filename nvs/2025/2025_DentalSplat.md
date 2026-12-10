# [DentalSplat] DentalSplat: Dental Occlusion Novel View Synthesis from Sparse Intra-Oral Photographs

> **한 줄 요약**: 교정 기록 사진(정면 + 좌·우 협측, 카메라 포즈 없음)처럼 극도로 적은 구강 사진에서 교합 상태를 다른 시점으로 보여 주기 위해, DUSt3R 점군으로 3DGS를 초기화하고(scale-adaptive pruning으로 솎음) optical flow 기하 제약과 절댓값 gradient(AbsGS식)를 더해, 195건 영상 데이터 6시점 입력에서 PSNR 28.41(InstantSplat 27.01, CF-3DGS 18.01)을 얻었다(Table 1). 단 3장 사진 950건 실험(Table 2, PSNR 34.50)은 **학습 시점 재현 지표**라 새 시점 품질이 아니다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Yiyi Miao\*, Taoyu Wu\*† (공동 1저자, †Project Lead) 외 7명 (Tong Chen, Sihao Li, Ji Jiang, Youpeng Yang, Angelos Stefanidis, Limin Yu‡, Jionglong Su‡; ‡교신) · Xi'an Jiaotong-Liverpool University(AI and Advanced Computing / Advanced Technology), University of Liverpool, Zhejiang University. Ji Jiang의 소속(각주 6)은 arXiv 본문에 내용이 비어 있어 **원문 미확인** |
| 학회/저널 · 연도 | 21st EAI CollaborateCom 2025 (2025-11-15~16, 상하이) 프로시딩, LNICST vol. 680, pp. 241–258, DOI 10.1007/978-3-032-21168-2_13 (Crossref·XJTLU 연구자 DB 확인, Springer 온라인 게재 2026-04-08). arXiv v1 2025-11-05 |
| 링크 | [Paper (Springer DOI)](https://doi.org/10.1007/978-3-032-21168-2_13) · [arXiv](https://arxiv.org/abs/2511.03099) · [arXiv HTML](https://arxiv.org/html/2511.03099v1) · Code: 없음(논문·arXiv·검색에서 찾지 못함) · Data: 비공개 |
| 태스크 | 포즈 없는 극소수(3–12장) 구강 사진 → 장면별 3DGS 최적화 → 교합(dental occlusion) 새 시점 합성 |
| 대상 장면·해부 구조 | 구강 개구기(lip retractor)로 입술을 벌린 상태의 교합 치열(상·하악 치아, 치은). 정면 교합 사진 + 좌·우 협측(buccal) 사진. 원격 교정 모니터링 상황 |
| 데이터 | 자체 수집(협력 치과병원, 병원명 미기재), 교정 전문의가 Canon EOS 700D + 100 mm 매크로 렌즈 + 강제 플래시로 촬영. ① 영상 데이터 195건: 우측 협측 → 정면 → 좌측 협측으로 이동하는 구강 영상에서 24프레임 균일 추출, 학습 12 / 테스트 12, 학습 시점 3·6·9·12개 실험 ② 사진 데이터 950건(초록·본문) / 956건(기여 목록·Table 2 설명): 정면 + 좌·우 협측 3장. 비공개. 해상도 **원문 미확인** |
| 핵심 지표 | 영상 데이터 새 시점(Table 1): 3/6/9/12시점 PSNR 23.96 / 28.41 / 29.363 / 30.174, 6시점 SSIM 0.872 · LPIPS 0.247. 3장 사진(Table 2, 학습 시점 기준): PSNR 34.50 · SSIM 0.954 · LPIPS 0.135 · 69초. RTX 4090 1장, 2000 iteration. depth·geometry 오차 **미보고** |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#novel-view-synthesis` `#3D-gaussian-splatting` `#sparse-view` `#pose-free` `#DUSt3R` `#optical-flow` `#intraoral-photograph` `#dental-occlusion` `#orthodontics` `#teledentistry`

---

## 1. 3줄 요약

1. **문제** — 원격 교정 모니터링은 환자가 찍은 단일 시점 사진에 의존해 교합 관계를 입체적으로 보기 어렵다. 3DGS는 촘촘한 다시점 사진과 COLMAP 포즈가 필요한데, 교정 기록은 보통 정면 + 양측 협측 **3장**뿐이고 시점 간 각도 차가 크며, 법랑질 정반사·모션 블러·조명 변화가 있다. DUSt3R로 포즈·점군을 얻어도 점군이 너무 촘촘해 3DGS 최적화를 느리게 하고 망친다.
2. **방법** — DUSt3R로 포즈와 전역 정렬 점군을 얻고 → 다운샘플 + scale-adaptive pruning(SAP)으로 점을 솎아 3DGS를 초기화 → 최적화에서 ① 인접 시점 사이 Gaussian flow와 기성 optical flow의 잔차(양방향 flow 신뢰도 마스크)로 기하 제약을 걸며 카메라 포즈도 같이 최적화하고, ② 픽셀별 gradient를 절댓값으로 합쳐(AbsGS) densification 실패와 흐림을 줄인다.
3. **결과** — 195건 영상 데이터 6시점 입력에서 PSNR 28.41 / SSIM 0.872 / LPIPS 0.247로 InstantSplat(27.01 / 0.863 / 0.268)·CF-3DGS(18.01 / 0.795 / 0.277)보다 좋고, 원 3DGS는 12시점 미만에서 수렴하지 못했다(Table 1). 3장 사진에서 장면당 69초.

## 2. 그림으로 보는 논문

> arXiv HTML v1의 figure anchor와 arXiv PDF 페이지(`#page=N`)로 링크했다. LNICST 출판본과 번호가 같은지는 출판본을 직접 대조하지 못했다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 포즈 없는 구강 사진<br/>정면 + 좌·우 협측 3장<br/>또는 영상 프레임 3–12장"] --> B["DUSt3R<br/>ViT encoder + cross-attention decoder<br/>pointmap, confidence, 상대 포즈 회귀<br/>전역 정렬 dense 점군"]
    B --> C["다운샘플 + SAP<br/>M1: max scale > 평균 scale<br/>M2: 점 5×10^6 미만이면 분위수 임계, 이상이면 4×평균<br/>M_final = M1 ∧ M2"]
    C --> D["3DGS 초기화<br/>sparse 점군 + DUSt3R 카메라 포즈"]
    D --> E["3DGS 최적화 2000 iter<br/>원 3DGS 기본 하이퍼파라미터, Adam"]
    E --> F["Gradient constraint<br/>픽셀 gradient를 절댓값으로 누적(AbsGS)<br/>densification split 방향 개선"]
    E --> G["Flow constraint<br/>Gaussian flow = 인접 포즈로 투영한 중심 이동의 alpha 가중합<br/>기성 optical flow와 L2 잔차<br/>양방향 flow 신뢰도 마스크"]
    F --> H["손실: lambda1·L_rgb(L1) + lambda2·L_flow<br/>포즈 T_t+1과 Gaussian을 함께 최적화"]
    G --> H
    H --> E
    E --> I["출력: 교합 새 시점 렌더<br/>3장 기준 장면당 69초"]
```

lambda1·lambda2 값, 사용한 optical flow 모델, DUSt3R 체크포인트는 본문에 없다(**원문 미확인**). arXiv 본문에는 L_rgb 식 자리가 비어 있다("where the RGB loss L_rgb measures the L1 residual…" 다음 수식 누락).

### 2.2 핵심 Figure 해설

#### Fig. 1 — DentalSplat 개요 ([원문 보기](https://arxiv.org/html/2511.03099v1#S3.F1), [PDF p.6](https://arxiv.org/pdf/2511.03099v1#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 좌측 협측·정면·우측 협측 3장 → ViT encoder(가중치 공유) + transformer decoder(cross-attention) → dense 점군 → SAP → sparse 점군 → GS 최적화(gradient constraint, flow constraint) → 새 시점 렌더 | 위쪽 줄이 초기화(GS Initialization), 아래쪽 줄이 최적화(GS Optimization)와 결과. dense → sparse 점군 그림이 SAP의 효과 | 새 네트워크 학습은 없다. **기성 DUSt3R + 3DGS 장면별 최적화**에 초기화 솎기와 손실 2개를 더한 구조 |

#### Fig. 2 — Flow constraint ([원문 보기](https://arxiv.org/html/2511.03099v1#S3.F2), [PDF p.10](https://arxiv.org/pdf/2511.03099v1#page=10))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 시점 t에서 한 픽셀을 이루는 K개 Gaussian이 포즈 T_t+1로 투영될 때의 이동(Gaussian flow)을 합쳐 optical flow를 추정하고, 기성 모델의 flow와 비교 | 왼쪽 t, 오른쪽 t+1. 화살표가 Gaussian별 2D 이동, 합친 결과와 GT flow의 잔차를 최소화 | 장면이 정적이므로 flow는 카메라 이동에서만 생긴다. flow 잔차가 **포즈와 기하를 동시에** 맞추는 신호가 된다. 다만 정면 ↔ 협측처럼 각도 차가 큰 3장 사이 flow가 얼마나 믿을 만한지는 검증되지 않았다 |

#### Fig. 3 — 6·9시점 새 시점 정성 비교 ([원문 보기](https://arxiv.org/html/2511.03099v1#S4.F3), [PDF p.13](https://arxiv.org/pdf/2511.03099v1#page=13))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 영상 데이터에서 6·9시점 학습 후 테스트 시점 렌더: CF-3DGS, InstantSplat, Ours, GT | 열 = 방법, 행 = 입력 시점 수. 확대 영역은 하악 치아·우측 협측 대구치 | 본문 서술: CF-3DGS는 6시점에서 흐림·floater, 9시점에서도 우측 협측에 환각 기하. InstantSplat은 하악 치아 기하 왜곡, 우측 대구치 과재구성. Ours는 아티팩트가 적다 |

#### Fig. 4 — 3장 입력 학습 시점 재현 ([원문 보기](https://arxiv.org/html/2511.03099v1#S4.F4), [PDF p.14](https://arxiv.org/pdf/2511.03099v1#page=14))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 좌측 협측·정면·우측 협측 학습 사진을 다시 렌더한 결과(InstantSplat, Ours, GT)와 확대 | 행 = 방법, 열 = 시점, 노란 박스 확대 | 학습에 쓴 시점을 다시 그린 것이라 **새 시점 품질의 증거가 아니다**. 확대 영역의 치아 경계·질감 선명도 차이를 보여 준다 |

#### Fig. 5 — 3장 입력 새 시점 ([원문 보기](https://arxiv.org/html/2511.03099v1#S4.F5), [PDF p.14](https://arxiv.org/pdf/2511.03099v1#page=14))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 3장 입력 2개 사례에서 학습에 없던 시점 렌더(InstantSplat vs Ours) | GT가 없어 두 방법을 나란히 비교. 노란 박스 확대 | 저자도 GT가 없어 "상대 비교"라고 명시한다. 실제 임상 설정(3장)의 새 시점 품질은 **정량 근거가 없다** |

**실패 사례**: 논문에 Ours의 실패 사례 그림은 없다. 읽히는 위험은 (1) 원 3DGS는 3·6·9시점에서 수렴 실패, 12시점에서도 PSNR 11.51(Table 1), (2) CF-3DGS는 3시점 PSNR 15.32로 사실상 실패, (3) 3장 설정은 GT 없는 정성 비교뿐(Fig. 5), (4) 정면 ↔ 협측의 큰 각도 차에서 DUSt3R 포즈가 틀리면 이후 전체가 무너지는 구조인데, 포즈 정확도는 따로 평가하지 않았다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Table 1, 영상 데이터 6시점 입력 PSNR:

```mermaid
xychart-beta
    title "Table 1 6시점 입력 새 시점 PSNR (dB)"
    x-axis ["CF-3DGS", "InstantSplat", "DentalSplat"]
    y-axis "PSNR (dB)" 0 --> 32
    bar [18.01, 27.01, 28.41]
```

Table 1, 영상 데이터 3시점 입력 SSIM (DentalSplat이 1위가 아닌 경우):

```mermaid
xychart-beta
    title "Table 1 3시점 입력 새 시점 SSIM"
    x-axis ["CF-3DGS", "InstantSplat", "DentalSplat"]
    y-axis "SSIM" 0.7 --> 0.85
    bar [0.748, 0.826, 0.822]
```

Table 1, 학습 시점 수에 따른 DentalSplat PSNR:

```mermaid
xychart-beta
    title "Table 1 DentalSplat 학습 시점 수별 PSNR (dB)"
    x-axis ["3 views", "6 views", "9 views", "12 views"]
    y-axis "PSNR (dB)" 20 --> 32
    line [23.96, 28.41, 29.363, 30.174]
```

Table 2, 3장 사진 데이터 장면당 학습 시간(초):

```mermaid
xychart-beta
    title "Table 2 3장 입력 장면당 시간 (초)"
    x-axis ["InstantSplat", "DentalSplat", "CF-3DGS"]
    y-axis "시간 (s)" 0 --> 400
    bar [57, 69, 372]
```

### 3.2 핵심 수치 표

Table 1 — 영상 데이터 195건 평균, 테스트 시점(새 시점) 평가. "-"는 수렴 실패:

| 방법 | 3시점 PSNR / SSIM / LPIPS | 6시점 | 9시점 | 12시점 |
| --- | --- | --- | --- | --- |
| 3DGS | - | - | - | 11.51 / 0.53 / 0.574 |
| CF-3DGS | 15.32 / 0.748 / 0.443 | 18.01 / 0.795 / 0.277 | 21.29 / 0.812 / 0.374 | 23.02 / 0.853 / 0.337 |
| InstantSplat | 23.81 / **0.826** / 0.304 | 27.01 / 0.863 / 0.268 | 28.656 / 0.890 / 0.241 | 29.315 / **0.898** / 0.235 |
| **DentalSplat** | **23.96** / 0.822 / **0.301** | **28.41 / 0.872 / 0.247** | **29.363 / 0.891 / 0.237** | **30.174** / 0.897 / **0.213** |

Table 2 — 사진 데이터(정면 + 양측 협측 3장), **학습 시점에서 계산**(테스트 시점 없음):

| 방법 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 시간 (초) ↓ |
| --- | --- | --- | --- | --- |
| 3DGS | - | - | - | - |
| CF-3DGS | 18.37 | 0.803 | 0.32 | 372 |
| InstantSplat | 32.78 | 0.945 | 0.160 | **57** |
| **DentalSplat** | **34.50** | **0.954** | **0.135** | 69 |

- **수치 일관성 메모**:
  1. 본문은 Table 1에서 "세 지표 모두 최고"라고 하지만, SSIM은 3시점(0.822 vs InstantSplat 0.826)과 12시점(0.897 vs 0.898)에서 InstantSplat이 근소하게 높다.
  2. 사진 데이터 건수가 초록·4.2절 950건, 기여 목록·Table 2 설명 956건으로 다르다.
  3. 결론은 "1분 안에" 학습한다고 하지만 Table 2(3장) 69초, Table 3(6시점 Full) 72초로 1분을 조금 넘는다.
  4. Table 1의 PSNR 자릿수가 섞여 있다(28.656, 29.363처럼 소수 셋째 자리, 나머지는 둘째 자리).
  5. 영상 실험에서 "학습 시점의 포즈와 영상만 입력"한다고 썼지만, 포즈 없는(pose-free) 설정에서 학습 포즈를 어디서 얻었는지, 테스트 시점 렌더에 쓸 포즈를 어떻게 정했는지(InstantSplat식 테스트 포즈 정렬 여부)는 **원문 미확인**. 이 점은 새 시점 PSNR 해석에 직접 영향을 준다.
- MVSplat·Nope-NeRF를 관련 연구로 논의하지만 비교 실험에는 넣지 않았다.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 3 — 영상 데이터 6시점:

| 제거·변경한 구성요소 | 성능 변화 (PSNR / SSIM / LPIPS / 초) | 해석 |
| --- | --- | --- |
| Gradient constraint 제거 | 27.58 / 0.857 / 0.288 / 62 | −0.83 dB. densification 유도에 핵심(저자 해석) |
| Flow 신뢰도 마스크 제거 | 27.94 / 0.843 / 0.261 / 64 | SSIM 하락폭이 가장 큼(−0.029). 노이즈 flow를 거르는 마스크가 구조 보존에 중요 |
| Flow constraint 제거(마스크 포함) | 27.35 / 0.852 / 0.285 / 57 | PSNR −1.06 dB로 하락폭 최대, 대신 가장 빠름(−15초) |
| SAP 제거 | 28.31 / 0.867 / 0.254 / 70 | −0.10 dB로 작음. 초기화는 주로 초기 수렴 속도에 영향, 학습이 진행되며 보상된다는 해석. 그런데 시간도 70초로 Full(72초)보다 짧아 "SAP가 효율을 높인다"는 주장과 이 표는 맞지 않는다 |
| **Full model** | **28.41 / 0.872 / 0.247 / 72** | Table 1 6시점 값과 같다 |

## 4. 방법 핵심

- **입력/출력**: 포즈·intrinsic 없는 RGB 구강 사진 3–12장 → 장면별 3DGS, 임의 시점 렌더.
- **백본**: 사전학습 DUSt3R(본문 기준. Fig. 1은 세 장을 동시에 넣는 그림이라 MUSt3R식 다중 시점 처리처럼도 보이지만 본문은 DUSt3R라고 씀) + 원 3DGS 구현.
- **핵심 아이디어**:
  1. **SAP**: 초기 Gaussian scale 분포로 마스크 두 개(평균 초과, 점 수에 따라 분위수 또는 4×평균 초과)를 만들어 논리곱으로 남길 점을 고른다(식 8). 본문은 참고문헌 9번(InstantSplat)·35번(AbsGS)에서 영감을 받았다고 쓴다.
  2. **Gradient constraint**: 한 Gaussian에 걸친 픽셀 gradient를 부호째 더하면 서로 상쇄되어(gradient collision) densification이 안 일어나므로 절댓값으로 누적(식 9, AbsGS).
  3. **Per-Gaussian pixel flow**: GaussianFlow를 따르되, 정적 장면이고 등방성(isotropic) Gaussian이라 Gaussian flow가 2D 중심 이동으로 단순화된다(식 12). alpha 가중합 flow와 기성 flow의 L2 잔차, 양방향 flow로 만든 신뢰도 마스크 적용(식 13–15). 다음 시점 포즈 T_t+1을 Gaussian과 같이 최적화(식 16).
- **손실 함수**: lambda1·L_rgb(L1) + lambda2·L_flow. 가중치 값 **원문 미확인**.
- **학습 설정**: 2000 iteration, 원 3DGS 기본 하이퍼파라미터, Adam, 모든 사례에 같은 하이퍼파라미터. Intel i9-13900KF + RTX 4090 1장. 3장 입력 장면당 69초(DUSt3R 포함 여부는 **원문 미확인**).

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 실제 교정 기록 형식(정면 + 양측 협측 3장, 포즈 없음)을 정면으로 다룬 구강 NVS 연구 | **3장 설정의 새 시점 정량 평가가 없다**. Table 2는 학습 시점 재현이라 PSNR 34.50은 과적합 정도를 말할 뿐 |
| 950건 이상 임상 사례 + 195건 영상이라는, 이 분야로선 큰 규모 | 기하(치아 형상·교합 관계) 정확도 지표가 없다. 교정 진단에 필요한 "mm 단위 교합 오차"를 전혀 재지 않았다 |
| 기성 모델(DUSt3R, 3DGS) 조합이라 구현 진입 장벽이 낮고, 장면당 약 1분 | 코드·데이터 비공개. lambda, flow 모델, 해상도 등 재현에 필요한 값 다수 누락 |
| Ablation으로 flow·gradient 제약의 기여를 정량화 | 3DGS 기본 모델은 사실상 "실패" 기준선이라 비교 의미가 작고, 최신 feed-forward 방법(MVSplat 등)과 비교 없음 |
| | 데이터가 단일 카메라(Canon DSLR + 매크로 + 플래시)로 전문의가 찍은 사진. 스마트폰·구내 카메라 일반화는 미검증. 본문 수치 불일치 여러 건(3.2절) |

**재현성**: 코드 ☐ · 가중치 ☐(장면별 최적화라 필요 없음) · 데이터 ☐ (비공개, 공개 계획 언급 없음). 윤리 승인·동의 관련 기술 없음. 재구현 시 DUSt3R는 CC BY-NC-SA 4.0(비상업), 원 3DGS는 Inria/MPII 비상업 라이선스라 연구용으로만 쓸 수 있다.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **포즈 없는 극소수 시점 초기화 레시피**: 구강 사진은 COLMAP이 자주 실패한다(매끈한 법랑질, 시점 간 겹침 작음). "DUSt3R 계열로 포즈·점군 → 점 솎기 → 3DGS"는 우리 로봇 카메라 영상의 kinematics 포즈가 불확실할 때 쓸 수 있는 기본 흐름이다.
  - **Gradient 절댓값 누적(AbsGS)**: 치아처럼 질감이 약하고 반사가 강한 표면에서 densification이 안 되어 흐려지는 문제에 바로 적용할 수 있는 한 줄짜리 개선이다.
  - **실패 기준선 정보**: 원 3DGS는 12장 미만에서 수렴하지 못했다. 우리도 구강 장면에서 시점이 적다면 3DGS 기본값으로 시작하지 말아야 한다는 근거로 쓸 수 있다.
- **주의할 점**:
  - **장면 조건이 다르다**: 이 논문은 개구기로 입술을 벌린 상태에서 구강 **밖** DSLR·플래시로 찍은 교합 사진이다. 우리 로봇은 구강 **안** 근거리 카메라, 도구 가림, 침, 혀·볼 움직임, 개구 상태 변화가 있다. 정적 장면 가정(flow가 카메라 이동에서만 생김)은 환자 움직임이 있으면 깨진다.
  - **기하 검증이 없다**: 렌더가 그럴듯해도 치아 위치·교합이 맞다는 보장은 없다. DUSt3R 기하는 스케일이 없고(scale ambiguity) 치과 데이터로 학습되지 않았다. 우리는 IOS mesh(또는 CBCT 분할 mesh)에 정합해 mm 오차를 재야 하며, 스케일은 로봇 kinematics나 IOS로 고정해야 한다.
  - **IOS를 안 쓴다**: 우리는 환자별 IOS·CBCT가 이미 있다. 이 논문처럼 범용 prior(DUSt3R)만 쓰는 것보다 DentalGS처럼 IOS를 초기화·포즈 추정 prior로 쓰는 쪽이 우리 환경에 더 맞다.
  - **새 시점 평가 설계 교훈**: 3장 입력의 새 시점 품질은 GT가 없어 정량 평가를 못 했다. 우리는 로봇으로 같은 환자(또는 팬텀)를 여러 시점에서 찍어 **held-out 시점**을 확보하는 평가 프로토콜을 처음부터 넣어야 한다.
  - **라이선스**: DUSt3R(CC BY-NC-SA 4.0)·3DGS(Inria 비상업)에 의존하므로 제품 적용 시 대체 구성요소가 필요하다.
- **다음 액션**:
  - [ ] 치아 팬텀을 로봇 카메라로 3·6·12시점 촬영 + held-out 시점 확보, DUSt3R(또는 후속 MASt3R/VGGT) 초기화 3DGS로 새 시점 PSNR과 IOS 대비 표면 오차(mm) 측정 — 담당자 미정 — 기한 미정
  - [ ] DUSt3R 포즈 vs 로봇 kinematics 포즈 오차 비교(구강 근거리·정반사 조건) — 담당자 미정 — 기한 미정
  - [ ] AbsGS gradient 누적을 우리 3DGS 베이스라인에 넣었을 때 치아 경계 선명도 변화 확인 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [3DGS (Kerbl et al., 2023)](../2023/2023_Kerbl_3DGS.md) | 직접 기반: 표현·최적화. 3시점 이하에서 수렴 실패한 기준선 |
| [NeRF (Mildenhall et al., 2020)](../2020/2020_Mildenhall_NeRF.md) | 배경: NVS 기본 |
| [Mip-NeRF (Barron et al., 2021)](../2021/2021_Barron_MipNeRF.md) | 배경: 관련 연구로 언급 |
| [MVSplat (Chen et al., 2024)](../2024/2024_Chen_MVSplat.md) | 관련: sparse-view feed-forward 3DGS. 논의만 하고 비교하지 않음 |
| [pixelSplat (Charatan et al., 2024)](../2024/2024_Charatan_pixelSplat.md) | 관련: 두 장 입력 feed-forward 3DGS. 포즈 필요 |
| [AnySplat (2025)](../2025/2025_AnySplat.md) | 후속 비교 후보: 포즈 없는 다시점 feed-forward 3DGS. 장면별 최적화 없이 같은 문제를 푸는 방향 |
| [CAT3D (Gao et al., 2024)](../2024/2024_Gao_CAT3D.md) | 대조: 생성 모델로 시점 보충. 치아에서는 환각 위험 |
| [LVSM (Jin et al., 2025)](../2025/2025_Jin_LVSM.md) | 대조: 3D 표현 없는 대형 NVS 모델 |
| [DentalGS (2026)](../2026/2026_DentalGS.md) | 가장 가까운 비교 대상: 같은 원격 교정 NVS 문제를 구내 사진 5장 + **IOS prior**로 푼다. DentalSplat은 IOS 없이 DUSt3R prior만 사용 |
| [EndoNeRF (Wang et al., 2022)](../2022/2022_Wang_EndoNeRF.md) | 대조: 의료 영상 NVS 선행(수술, 동적, 스테레오, 고정 시점) |
| [Deform3DGS (Yang et al., 2024)](../2024/2024_Yang_Deform3DGS.md) | 대조: 동적 장면 3DGS. 구강의 혀·볼 움직임을 다룰 때 필요 |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../../ios/2022/2022_BenHamadou_Teeth3DS.md) | 우리 쪽 geometry GT 후보: IOS mesh |
| DUSt3R (Wang et al., CVPR 2024) [30] | 직접 기반: 포즈·점군 초기화. 별도 리뷰 없음 |
| InstantSplat (Fan et al., arXiv 2024) [9] | 핵심 비교 대상: DUSt3R 초기화 + 포즈·Gaussian 공동 최적화. DentalSplat과 구조가 가장 비슷. 별도 리뷰 없음 |
| Dental3R (arXiv 2511.14315) | 같은 시기 같은 문제(정면 + 양측 협측 포즈 없는 구강 사진) 연구. 이 리뷰에서 본문은 확인하지 않음 |
