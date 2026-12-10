# [EndoNeRF] Neural Rendering for Stereo 3D Reconstruction of Deformable Tissues in Robotic Surgery

> **한 줄 요약**: D-NeRF식 "canonical radiance field + 시간별 displacement field"를 수술 내시경 스테레오 영상에 처음 적용하고, 도구 마스크로 광선을 도구 픽셀에서 피하게 하고(tool mask-guided ray casting) 스테레오 depth로 샘플링·감독(depth-cueing ray marching, depth loss, depth refinement)해서, 단일 시점 da Vinci 전립선절제술 6개 클립에서 기존 SOTA E-DSSR 대비 PSNR 13.398 → 29.831(+16.433)을 달성했다(Table 1).

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Yuehao Wang 외 3명 (Yonghao Long, Siu Hin Fan, Qi Dou†) · The Chinese University of Hong Kong(CUHK) 컴퓨터공학과(Wang, Long, Dou), CUHK 의공학과(Fan) |
| 학회/저널 · 연도 | MICCAI 2022, LNCS, pp. 431–441, DOI 10.1007/978-3-031-16449-1_41 (Crossref 확인). 프로젝트 페이지에 "Oral, Young Scientist Award" 표기. arXiv v1 2022-06-30 |
| 링크 | [Paper (Springer DOI)](https://doi.org/10.1007/978-3-031-16449-1_41) · [arXiv](https://arxiv.org/abs/2206.15255) · [arXiv HTML](https://arxiv.org/html/2206.15255v1) · [Project](https://med-air.github.io/EndoNeRF/) · [Code](https://github.com/med-air/EndoNeRF) · [Data: 샘플 데이터셋 (Google Drive, README 링크)](https://drive.google.com/drive/folders/1zTcX80c1yrbntY9c6-EK2W2UVESVEug8?usp=sharing) |
| 태스크 | 단일 시점(고정 카메라) 스테레오 내시경 영상 → 변형 조직의 동적 3D 재구성(도구 제거) + 임의 시각 렌더링 → 점군 추출 |
| 대상 장면·해부 구조 | 로봇 수술(da Vinci) 전립선절제술 장면의 연조직: 근막(fascia) 같은 얇은 구조 견인, 조직 밀기·당기기, 조직 절단(위상 변화) |
| 데이터 | 자체(in-house) da Vinci 전립선절제술 6건에서 6개 클립, 총 807 프레임, 클립당 4–8초 · 15 fps. 견인 2 / 밀기·당기기 2 / 절단 2. 공개는 샘플 클립만(아래 재현성 참고). GT depth 없음(임상 규정상 수집 불가) |
| 핵심 지표 | PSNR 29.831 ± 2.208 · SSIM 0.925 ± 0.020 · LPIPS 0.081 ± 0.022 (Table 1, 6개 클립 평균). depth·geometry 오차는 GT가 없어 **미보고**. 학습 시간·FPS는 논문에 없음(100K iteration/클립만 명시). 후속 Deform3DGS가 측정한 EndoNeRF 학습 21,600초(6시간), 렌더링 0.03 FPS |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#novel-view-synthesis` `#NeRF` `#dynamic-NeRF` `#D-NeRF` `#surgical-scene-reconstruction` `#deformable-tissue` `#stereo-endoscopy` `#tool-occlusion` `#depth-supervision` `#MICCAI2022`

---

## 1. 3줄 요약

1. **문제** — 수술 장면 재구성은 (1) 조직이 크게 변형되고 절단 같은 위상 변화가 있으며, (2) 좁은 공간이라 내시경 시점이 거의 고정되어 3D 단서가 부족하고, (3) 수술 도구가 조직을 계속 가린다. 기존 SLAM·SurfelWarp 계열(SuPer, E-DSSR)은 sparse warp field로 변형을 추적해서, 큰 변형·위상 변화에서 구멍과 노이즈가 생긴다.
2. **방법** — 장면을 canonical radiance field(8층 MLP) + 시간 의존 displacement field(8층 MLP)로 표현하고(D-NeRF 방식), ① 도구 픽셀로는 광선을 아예 쏘지 않는 importance map 샘플링, ② 스테레오 depth 주변에 Gaussian transfer function으로 샘플을 몰아주는 ray marching, ③ 색 + depth 손실, ④ 학습 초기(underfit) 모델의 매끈한 depth로 깨진 스테레오 depth를 덮어쓰는 refinement를 더했다.
3. **결과** — 6개 클립 평균 PSNR 29.831, SSIM 0.925, LPIPS 0.081로 E-DSSR(13.398 / 0.630 / 0.423)을 크게 앞섰다(Table 1). displacement field를 빼면 PSNR 24.088로 떨어진다.

## 2. 그림으로 보는 논문

> arXiv HTML v1의 figure anchor와 arXiv PDF 페이지(`#page=N`)로 링크했다. MICCAI 출판본(Springer)과 Figure·Table 번호는 같다고 가정했다(출판본 본문은 직접 대조하지 못함).

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: 단일 시점 스테레오 영상<br/>좌·우 프레임 T장, 시간 i/T로 정규화"] --> B["전처리<br/>STTR-light(Scene Flow 사전학습)로 좌측 coarse depth<br/>도구 마스크는 수작업 라벨"]
    B --> C["Tool mask-guided ray casting<br/>importance map V = Λ ⊙ (1 - M)<br/>도구 픽셀 샘플 확률 0, 자주 가려지는 조직은 가중↑"]
    C --> D["Stereo depth-cueing ray marching<br/>depth D[u,v] 중심 Gaussian transfer function<br/>sigma = 1로 표면 근처에 샘플 집중"]
    D --> E["Displacement field G(x,t)<br/>8층 MLP, 위치·시간 positional encoding"]
    E --> F["Canonical field F(x + G(x,t), d)<br/>8층 MLP → 색 c, occupancy sigma"]
    F --> G["Volume rendering<br/>색 C(r), optical depth D(r)"]
    G --> H["손실: ||C - I||² + lambda·|D - D_stereo|<br/>lambda = 1"]
    H --> I["Depth refinement (K = 4000 iter)<br/>underfit depth와 잔차 큰 상위 alpha = 0.1 픽셀 교체"]
    I --> C
    H --> J["출력: 시간별 RGBD 렌더<br/>bilateral filter 후 intrinsic으로 역투영 → 점군"]
```

한 iteration의 6단계(프레임 선택 → 광선 캐스팅 → ray marching → MLP 질의 → volume rendering → 손실 최적화)를 그대로 옮겼다. 카메라가 고정이라 README에서는 모든 카메라 포즈를 identity로 둔다고 설명한다. 즉 이 논문의 "렌더링"은 **같은 시점의 다른 시각(time)** 을 재현하는 것이 중심이고, 다른 시점(viewpoint)으로 크게 움직이는 진짜 novel view는 평가하지 않는다.

### 2.2 핵심 Figure 해설

#### Fig. 1 — 전체 프레임워크 ([원문 보기](https://arxiv.org/html/2206.15255v1#S2.F1), [PDF p.3](https://arxiv.org/pdf/2206.15255v1#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 도구 마스크 → 광선 선택, 스테레오 depth → transfer function, deformed space ↔ canonical space 변환, volume rendering, color loss + depth loss | 왼쪽에서 광선이 도구 영역을 피해 나가고, 각 샘플 점이 displacement Δx만큼 이동해 canonical space에서 색·밀도를 읽는다. 오른쪽에서 GT 영상·스테레오 depth와 비교 | NeRF 구조 자체는 D-NeRF 그대로이고, 기여는 **수술 장면용 샘플링·감독 전략 3가지**다 |

#### Fig. 2 — 정성 비교: 견인(pulling)과 2회 절단(cutting) ([원문 보기](https://arxiv.org/html/2206.15255v1#S3.F2), [PDF p.7](https://arxiv.org/pdf/2206.15255v1#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 1.5초 안에 조직을 크게 당기는 장면 5개 시각, (b) 절단 전·1회 절단·2회 절단 3개 시각에서 EndoNeRF 점군 vs E-DSSR 점군 vs 원본 영상 | 행 = 방법(Reference, E-DSSR, Ours), 열 = 시간. (b)의 확대 박스는 절단 부위 디테일 | E-DSSR은 큰 변형을 못 따라가 구멍·노이즈 점이 생기고 도구에 가려진 영역을 다 채우지 못한다. EndoNeRF는 도구 아래 조직까지 메운 water-tight 결과와 절단 같은 위상 변화를 보여준다 |

#### Fig. 3 — depth 관련 모듈 ablation ([원문 보기](https://arxiv.org/html/2206.15255v1#S3.F3), [PDF p.8](https://arxiv.org/pdf/2206.15255v1#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Complete model, w/o depth-supervised loss, w/o depth refinement, w/o depth-cueing ray marching, 그리고 깨진 스테레오 depth 예시 | 같은 장면 점군을 모듈 하나씩 뺀 상태로 비교(정성만, 수치 없음) | depth loss가 없으면 단일 시점에서 기하를 전혀 못 배운다. refinement가 없으면 반사광·흐린 픽셀에서 깨진 스테레오 depth를 그대로 따라가 튀는 아티팩트가 생긴다. depth-cueing은 경계 점의 아티팩트를 줄인다 |

**실패 사례**: 논문은 EndoNeRF 자체의 실패 사례 그림을 따로 싣지 않았다. 본문과 Fig. 3에서 읽히는 약점은 (1) **스테레오 depth 품질에 크게 의존**한다(depth 감독 없이는 기하 학습 실패, 반사광·흐린 픽셀이 depth를 망가뜨림), (2) 기하 정확도를 GT로 검증하지 못했다, (3) 도구 마스크를 수작업으로 만들었다. E-DSSR의 실패(큰 변형에서 구멍, 도구 가림 영역 미복원)는 Fig. 2에서 보인다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Table 1, 6개 클립 평균 PSNR:

```mermaid
xychart-beta
    title "Table 1 PSNR (dB, 높을수록 좋음)"
    x-axis ["E-DSSR", "Ours w/o D", "EndoNeRF"]
    y-axis "PSNR (dB)" 0 --> 35
    bar [13.398, 24.088, 29.831]
```

Table 1, SSIM:

```mermaid
xychart-beta
    title "Table 1 SSIM (높을수록 좋음)"
    x-axis ["E-DSSR", "Ours w/o D", "EndoNeRF"]
    y-axis "SSIM" 0 --> 1
    bar [0.630, 0.849, 0.925]
```

Table 1, LPIPS:

```mermaid
xychart-beta
    title "Table 1 LPIPS (낮을수록 좋음)"
    x-axis ["E-DSSR", "Ours w/o D", "EndoNeRF"]
    y-axis "LPIPS" 0 --> 0.5
    bar [0.423, 0.230, 0.081]
```

### 3.2 핵심 수치 표

Table 1 — 동적 재구성의 photometric 오차(평균 ± 표준편차, 6개 클립):

| 방법 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 비고 |
| --- | --- | --- | --- | --- |
| E-DSSR (Long et al., MICCAI 2021) | 13.398 ± 1.387 | 0.630 ± 0.057 | 0.423 ± 0.047 | SurfelWarp 기반 SOTA |
| Ours w/o D | 24.088 ± 2.567 | 0.849 ± 0.023 | 0.230 ± 0.023 | displacement field 제거(정적 NeRF에 해당) |
| **EndoNeRF** | **29.831 ± 2.208** | **0.925 ± 0.020** | **0.081 ± 0.022** | |

- 본문의 향상폭(+16.433 PSNR, +0.295 SSIM, −0.342 LPIPS)은 표 값과 정확히 맞는다.
- **평가 프로토콜 주의**: 논문은 학습/테스트 프레임 분할을 기술하지 않고 "dynamic reconstruction의 photometric 오차"라고만 쓴다. 즉 관측한 프레임을 다시 그리는 재현(fitting) 품질일 가능성이 높다(분할 여부는 **원문 미확인**). README의 평가 스크립트는 `gt_masks`를 받으므로 도구 영역을 제외하고 계산하는 것으로 보이나, Table 1이 마스크 적용 값인지는 **원문 미확인**.
- E-DSSR은 점군(surfel) 방법이라 영상을 어떻게 렌더해 PSNR을 쟀는지는 본문에 설명이 없다(**원문 미확인**).
- **후속 논문과 수치 차이**: Deform3DGS(MICCAI 2024) Table 1에서는 EndoNeRF 데이터셋, 7:1 분할로 EndoNeRF를 PSNR 35.55 / SSIM 93.02% / LPIPS 0.09로 보고한다. 데이터 구성과 프로토콜이 달라 이 논문의 29.831과 직접 비교하면 안 된다.

### 3.3 Ablation — 무엇이 효과가 있었나

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| displacement field 제거 (Ours w/o D) | PSNR 29.831 → 24.088, SSIM 0.925 → 0.849, LPIPS 0.081 → 0.230 (Table 1) | 변형을 명시적으로 모델링해야 한다. 유일한 정량 ablation |
| depth-supervised loss 제거 | 정성(Fig. 3): 올바른 기하를 학습하지 못함 | 단일 시점에서는 색 손실만으로 depth가 정해지지 않는다 |
| depth refinement 제거 | 정성(Fig. 3): 튀는(abrupt) 아티팩트 | 반사광·흐린 픽셀로 깨진 스테레오 depth에 과적합 |
| depth-cueing ray marching 제거 | 정성(Fig. 3): 경계 점 아티팩트 증가 | 표면 근처 샘플 집중이 경계 품질에 기여 |
| tool mask-guided ray casting | ablation 없음 | 효과는 Fig. 2의 도구 가림 영역 복원으로만 간접 확인 |

## 4. 방법 핵심

- **입력/출력**: 단일 시점 스테레오 영상(좌·우 T프레임), 좌측 영상의 도구 이진 마스크, STTR-light coarse depth, 내시경 intrinsic(사전 보정) → 시간별 RGB·depth 렌더, 점군(렌더 depth를 bilateral filter 후 역투영).
- **백본**: D-NeRF 구조. canonical field F(x, d)와 displacement field G(x, t) 모두 8층 MLP, Fourier positional encoding.
- **핵심 아이디어**:
  1. **Tool mask-guided ray casting** — importance map V_i = Λ ⊙ (1 − M_i), Λ는 전체 프레임 마스크 합으로 만든 스케일(자주 가려지는 조직 픽셀일수록 가중↑). 정규화 후 inverse transform sampling. 도구 픽셀 확률은 항상 0.
  2. **Stereo depth-cueing ray marching** — 광선 위 샘플을 스테레오 depth 중심 Gaussian(폭 sigma = 1)에서 뽑아 표면 근처에 집중.
  3. **Depth 감독 + 통계적 depth refinement** — K = 4000 iteration 시점의 underfit 렌더 depth와 스테레오 depth의 잔차가 큰 상위 alpha = 0.1 비율 픽셀을 underfit depth로 교체한 뒤 계속 학습.
- **손실 함수**: 색 L2 + lambda × depth L1 (lambda = 1, 식 4).
- **학습 설정**: 클립당 100K iteration, 나머지 하이퍼파라미터는 D-NeRF 설정. GPU 종류·학습 시간·렌더 속도는 **원문 미확인**(논문에 없음). README 테스트 환경은 Ubuntu 18.04 · Python 3.6 · CUDA 10.2.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 수술 장면에 neural rendering을 처음 도입한 출발점. 이후 LerPlane·EndoSurf·EndoGaussian·Deform3DGS가 모두 이 데이터·프로토콜을 따른다 | **기하 정확도 미검증**: GT depth가 없어 PSNR·SSIM·LPIPS만 보고. 점군이 실제 해부와 얼마나 맞는지 알 수 없다 |
| 도구 가림을 "도구 픽셀로 광선을 쏘지 않는" 단순한 샘플링으로 해결. 다른 장면에도 그대로 옮길 수 있다 | **고정 시점**: 카메라 포즈 identity. 다른 시점으로 이동하는 novel view 품질은 평가하지 않았다 |
| 스테레오 prior를 샘플링(ray marching)과 감독(loss) 양쪽에 쓰고, 깨진 depth를 자기 모델로 보정하는 실용적 refinement | **느리다**: 클립당 100K iteration MLP 최적화. Deform3DGS 측정 기준 학습 6시간, 렌더 0.03 FPS → 수술 중 사용 불가 |
| 큰 변형·절단(위상 변화) 장면을 정성적으로 잘 재현 | 데이터 6클립(807프레임), 단일 기관·단일 술식. 비교 대상도 E-DSSR 하나. 도구 마스크 수작업 |
| 코드 공개 | 코드 저장소에 **라이선스 파일 없음**(GitHub API license = null). 데이터는 샘플만 공개, 이용 조건 미표기 |

**재현성**: 코드 ☑ (라이선스 미표기 — 법적으로는 저작권 유보 상태라 재배포·상용 사용 전 저자 확인 필요) · 가중치 ☐ · 데이터 ◐ (README의 Google Drive 샘플. Deform3DGS README는 이를 "EndoNeRF 데이터셋의 two available examples"라고 부른다. 이용 조건 미표기). 논문 평가 6클립 전체 공개 여부는 **원문 미확인**.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **도구 마스크 기반 광선 제외**: 치과 로봇 장면도 핸드피스·미러·석션·로봇 툴팁이 치아를 계속 가린다. 도구 분할 마스크만 있으면 NeRF/3DGS 학습에서 도구 픽셀을 빼는 방식은 그대로 쓸 수 있다(3DGS 계열에서는 손실 마스킹으로 구현, Deform3DGS가 실제로 그렇게 한다).
  - **스테레오 depth 감독 + 깨진 depth 보정**: 침·법랑질 정반사(specular)는 내시경 반사광과 같은 문제를 만든다. "학습 초기 매끈한 렌더 depth로 잔차 큰 스테레오 depth를 덮어쓰기"는 구현이 간단한 방어책이다.
  - **평가 설계의 교훈**: EndoNeRF는 GT depth를 못 구해 photometric 지표만 냈다. 우리는 치아가 강체이고 **IOS mesh(수십 µm급)와 CBCT 분할 mesh**가 있으므로, 재구성 점군을 IOS에 정합해 depth·표면 오차(mm)를 직접 잴 수 있다. 이것이 수술 쪽 연구보다 유리한 점이다.
- **주의할 점**:
  - **고정 시점 가정**: EndoNeRF는 카메라가 움직이지 않는다고 본다. 로봇 장착 카메라는 움직이고, 대신 로봇 kinematics + hand-eye calibration으로 포즈를 알 수 있다. 포즈를 넣을 수 있게 바꾸고, 환자 머리의 강체 움직임을 "변형"이 아니라 포즈로 처리해야 한다.
  - **변형 대상이 다르다**: 수술은 연조직 변형이 주인공이지만 구강에서는 치아는 강체, 혀·볼·입술·치은만 변형된다. 장면 전체에 displacement field를 주면 치아 형상이 흐물거릴 수 있으므로, 치아 영역은 강체로 고정하는 분리 모델링이 필요하다.
  - **속도**: NeRF MLP 방식이라 시술 중(intraoperative) 업데이트는 불가능하다. 실시간이 필요하면 3DGS 계열(Deform3DGS)을 기본값으로 삼는다.
  - **스테레오 카메라 필요**: 핵심 성능이 스테레오 depth에서 나온다. 단안 구강 카메라라면 monocular depth 또는 IOS 기반 depth를 대체 감독으로 써야 하고, 그 경우 효과는 검증되지 않았다.
  - **라이선스**: 코드에 라이선스가 없으므로 제품 코드에 섞지 말고 연구용 재현·비교에만 쓴다.
- **다음 액션**:
  - [ ] 팬텀(치아 모형 + 도구) 스테레오 녹화 1–2개를 EndoNeRF 형식(images / depth / masks / pose_bounds.npy)으로 만들어, 도구 마스크 유무에 따른 가림 영역 복원 품질 비교 — 담당자 미정 — 기한 미정
  - [ ] 같은 데이터에서 재구성 점군을 IOS mesh에 ICP 정합해 표면 오차(mm) 측정 프로토콜 작성 (수술 쪽 논문에 없는 geometry 지표를 우리 기본 지표로) — 담당자 미정 — 기한 미정
  - [ ] Deform3DGS와 같은 데이터에서 학습 시간·FPS·PSNR 비교해 NeRF 계열을 계속 볼지 결정 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [NeRF (Mildenhall et al., 2020)](../2020/2020_Mildenhall_NeRF.md) | 선행 연구: volume rendering·positional encoding 기반 |
| [Mip-NeRF (Barron et al., 2021)](../2021/2021_Barron_MipNeRF.md) | 배경: NeRF 계열 품질 개선(EndoNeRF는 사용하지 않음) |
| [Instant-NGP (Müller et al., 2022)](../2022/2022_Muller_InstantNGP.md) | 대조: NeRF 학습을 수 초 단위로 줄인 hash encoding. EndoNeRF의 느린 MLP 문제와 대비 |
| [3DGS (Kerbl et al., 2023)](../2023/2023_Kerbl_3DGS.md) | 후속 표현: 수술 재구성이 NeRF에서 3DGS로 넘어가는 계기 |
| [Deform3DGS (Yang et al., 2024)](../2024/2024_Yang_Deform3DGS.md) | 후속 연구: 같은 EndoNeRF 데이터에서 3DGS + per-Gaussian 변형으로 학습 1분·338 FPS. Qi Dou 공동 저자 |
| [2DGS (Huang et al., 2024)](../2024/2024_Huang_2DGS.md) | 관련: 표면 정확도 중심 표현. EndoNeRF가 못 한 geometry 검증을 우리가 할 때 후보 |
| [DentalSplat (2025)](../2025/2025_DentalSplat.md) | 응용 확장: 구강(교합) 사진으로 NVS. 정적 장면·포즈 미지 설정 |
| [DentalGS (2026)](../2026/2026_DentalGS.md) | 응용 확장: IOS prior + 구내 사진 5장 NVS |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../../ios/2022/2022_BenHamadou_Teeth3DS.md) | 우리 쪽 geometry GT 후보: IOS mesh 데이터셋 |
| D-NeRF (Pumarola et al., CVPR 2021) [21] | 직접 기반: canonical + displacement 구조와 학습 설정. 별도 리뷰 없음 |
| E-DSSR (Long et al., MICCAI 2021) [11] | 비교 대상: STTR 스테레오 depth + SurfelWarp 기반 동적 재구성. 별도 리뷰 없음 |
