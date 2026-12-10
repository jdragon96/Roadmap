# [TSegNet] TSegNet: An efficient and accurate tooth segmentation network on 3D dental model

> **한 줄 요약**: dental model point cloud(16,000점)에서 먼저 PointNet++ 기반 거리 인식 투표(distance-aware voting)로 치아 centroid를 검출하고, centroid 주변 4,096점을 잘라 신뢰도 인식 cascade(confidence-aware cascade) 분할로 치아별 마스크와 번호를 얻는 2단계 instance 방법. 결손치·밀집치·교정 장치가 많은 2,000개 모델에서 Mask-MCNet 대비 DSC +6.5%p(91.5 → 98.0), F1 +3.0%p(91.2 → 94.2), 추론 18.1초 → 0.8초를 보고했다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Zhiming Cui, Changjian Li, Nenglun Chen, Guodong Wei, Runnan Chen, Yuanfeng Zhou, Dinggang Shen (교신), Wenping Wang (교신) · The University of Hong Kong, University College London, Shandong University, ShanghaiTech University, Shanghai United Imaging Intelligence, Korea University |
| 학회/저널 · 연도 | Medical Image Analysis, vol. 69, article 101949, 2021년 4월호. **온라인 공개 2020-12-19** (접수 2020-06-29, 수정 2020-11-06, 승인 2020-12-12, PDF 1쪽 Article history). DOI 10.1016/j.media.2020.101949 |
| 링크 | [Paper (DOI)](https://doi.org/10.1016/j.media.2020.101949) · [저자 PDF](https://enigma-li.github.io/projects/tsegNet/paper/TSegNet_MIA_2021.pdf) · [Project page](https://enigma-li.github.io/projects/tsegNet/TSegNet.html) · arXiv: 없음 · Code: 공식 없음(프로젝트 페이지 "Comming Soon..."). 비공식 구현: [ToothGroupNetwork 저장소의 tsegnet](https://github.com/limhoyeon/ToothGroupNetwork) (라이선스 표기 없음), [snake-head/tsegnet](https://github.com/snake-head/tsegnet) (라이선스 표기 없음) · Data: 없음(비공개) |
| 태스크 | dental model 치아 instance segmentation + 치아 번호(ISO 3950 = FDI 표기) 분류 |
| 대상 구조 | 상·하악 치아 crown(개별 instance)과 배경(치은). Fig. 3의 번호 체계는 턱당 14개(제3대구치 미표기) |
| 데이터 | 교정 치료 전후 환자의 dental model 2,000개(상악 1,000 + 하악 1,000), 모델당 약 15만 face / 8만 vertex. 학습 1,500 / 검증 100 / 테스트 400(이상 206 + 정상 194). 스캐너 종류(IOS vs 석고 모델 스캔) 원문 미확인. 비공개 |
| 핵심 지표 | 테스트 400개: DSC_point 98.0% · DSC_surface 98.6% · 번호 F1 94.2% · 0.8초/모델 (Table 3) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#IOS` `#dental-model` `#point-cloud` `#tooth-instance-segmentation` `#centroid-voting` `#PointNet++` `#cascade` `#confidence-map` `#DBSCAN` `#missing-teeth` `#MedIA`

---

## 1. 3줄 요약

1. **문제** — 기존 학습 방법(Xu et al., MeshSegNet, PointNet++ 등)은 "치아가 다 있다"는 가정 아래 점·face를 미리 정한 클래스로 묶는 semantic 방식이라, 교정 환자의 약 70%가 해당하는 치아 교환기·결손치 상황에서 번호가 무너진다. Mask-MCNet(anchor 기반 3D Mask R-CNN)은 해상도 저하와 큰 메모리·느린 속도가 문제다(Sec. 1).
2. **방법** — 치아를 bounding box 대신 **centroid 한 점**으로 표현해 검출 문제를 centroid 회귀로 바꾸고(거리 추정 필터 + Chamfer 손실 + 분리 손실), centroid마다 주변 점을 잘라 **2단 cascade 분할**에서 1단의 점별 신뢰도를 2단 손실 가중치로 써서 경계를 다듬는다.
3. **결과** — DSC_point 98.0%(Mask-MCNet 91.5%, PointNet++ 86.1%), 번호 F1 94.2%, 0.8초/모델(Table 3). 결손·밀집 등 이상 사례 206개에서도 정상 사례와 성능 차이가 작다(Fig. 10).

## 2. 그림으로 보는 논문

> 원문 Figure는 저자 공개 PDF의 페이지(`#page=N`)로 링크했다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: dental mesh<br/>(약 8만 vertex)"] --> B["vertex 균일 샘플링<br/>N = 16,000점, 좌표 3 + 법선 3<br/>unit ball 정규화"]
    B --> C["PointNet++ encoder<br/>M = 256개 subsampled point<br/>각 3 + 256차원"]
    C --> D["Offset 회귀 branch<br/>점 → 최근접 치아 centroid 변위"]
    C --> E["Distance 추정 branch<br/>점 → 최근접 centroid 거리"]
    E --> F["필터: 예측 거리 0.2 이상 점 제거<br/>(구개 등 치아에서 먼 점)"]
    D --> F
    F --> G["회귀된 centroid 후보들<br/>손실: L_D + L_CD + 0.1 x L_S"]
    G --> H["DBSCAN 군집 (eps 0.015)<br/>군집 평균 = 치아 centroid"]
    H --> I["Tooth proposal 생성<br/>centroid 최근접 4,096점 crop<br/>좌표 + 전파 특징 + distance field"]
    I --> S1["분할 S1 (PointNet++)<br/>binary mask + 점별 confidence"]
    S1 --> S2["분할 S2 (cascade)<br/>입력 + S1 결과, 손실 가중치 1 + (1 - confidence)"]
    S2 --> ID["치아 번호 분류<br/>S2 전역 특징 + CE 손실"]
    S2 --> M["proposal 융합<br/>IoU 0.35 초과면 같은 치아로 보고 확률 평균"]
    ID --> M
    M --> O["point 라벨 → mesh 표면으로 보간<br/>출력: 번호 붙은 치아 instance"]
```

- 입력 proposal의 차원이 본문(Sec. 3.2)은 n × (3 + 32 + 1)(전파 특징 32차원), Fig. 2 그림은 n × (3 + 16 + 1)로 **서로 다르다**. 어느 쪽이 실제 구현인지 원문으로는 판단 불가.
- 학습: centroid 네트워크 500 epoch 단독 학습(약 4시간) → 분할 네트워크 연결해 100 epoch 공동 학습(약 18시간), Adam, learning rate 1×10⁻³, GTX 1080Ti 1장(Sec. 3.3).

### 2.2 핵심 Figure 해설

#### Fig. 2 — 2단계 네트워크 구조 ([원문 보기, PDF p.4](https://enigma-li.github.io/projects/tsegNet/paper/TSegNet_MIA_2021.pdf#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 위: 1단계 centroid 예측(encoder → offset·distance map → filter → 예측 centroid)과 2단계 치아 분할(proposal의 ① 좌표 ② 전파 특징 ③ distance field → encoder–decoder 두 번 → predicted mask, weighted map, tooth ID). 아래: PointNet++ encoder(SA-1~3)·decoder(feature propagation) 상세 | 왼쪽 위 "Centroid Prediction", 오른쪽 위 "Tooth Segmentation" 상자. 점선 상자 1·2·3이 proposal 입력 | **검출(어디에 치아가 있나)과 분할(경계가 어디인가)을 분리**한 구조. 치아 수를 미리 고정하지 않으므로 결손치에 자연스럽다 |

#### Fig. 4·5 — centroid 예측의 필터·분리 손실 효과 ([원문 보기, PDF p.6](https://enigma-li.github.io/projects/tsegNet/paper/TSegNet_MIA_2021.pdf#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 4: 거리 필터 없음(a) vs 있음(b). 보라→빨강 점 쌍이 회귀 시작·끝 위치, 아래 행은 그 결과의 분할(빨강 = 잘못된 치아). Fig. 5: 분리 손실이 없으면 하악 절치 사이에 애매한 centroid가 생겨 군집에서 치아 하나를 놓침(점선 상자) | 위 행 = centroid, 아래 행 = 분할 결과 | (1) 구개처럼 치아에서 먼 점은 centroid를 잘 못 맞히므로 **거리 예측으로 걸러야** 한다. (2) 작은 하악 절치가 붙어 있으면 centroid가 두 치아 중간으로 가 하나로 군집된다 → **분리 손실(가장 가까운 GT centroid 거리 / 두 번째 거리)** 로 해결 |

#### Fig. 6·7 — cascade와 confidence 정제 효과 ([원문 보기, PDF p.6](https://enigma-li.github.io/projects/tsegNet/paper/TSegNet_MIA_2021.pdf#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 6: cascade 정제 없음(a) vs 있음(b) — 치아 몸체의 결함이 사라짐. Fig. 7: confidence 정제 없음(a) vs 있음(b) — 빨간 상자 안 경계가 정확해짐 | (a)·(b) 쌍 비교 | 1단 분할에서 **자신 없는 점(주로 치아–치은 경계)** 에 2단이 더 큰 손실 가중치를 주는 방식. 경계가 흐릿한 절치–치은 경계에 효과 |

#### Fig. 9 — 기존 방법과 정성 비교 ([원문 보기, PDF p.7](https://enigma-li.github.io/projects/tsegNet/paper/TSegNet_MIA_2021.pdf#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 상·하악 예시별로 스캔 표면, GT, PointNet++, Harmonic Field(반자동, ‡ 표시), Mask-MCNet, TSegNet. 빨간 점선 원·화살표 = 차이 부위 | 행 = 예시(3행 브래킷, 4행 밀집 치아), 열 = 방법 | PointNet++·Mask-MCNet은 치아 몸체·경계에 얼룩(artifact)이 많고, Harmonic Field는 복잡한 표면에서 치아 몸체를 다 못 잡는다(Sec. 4.3) |

#### Fig. 10 — 정상 vs 이상 사례 성능 (주요 결과 그래프) ([원문 보기, PDF p.8](https://enigma-li.github.io/projects/tsegNet/paper/TSegNet_MIA_2021.pdf#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 테스트셋을 정상 194개·이상 206개로 나눠 (a) DSC_point (b) DSC_surface를 방법별 막대로 비교. 파랑 = 정상, 주황 = 이상 | 세로축 75–100%. 같은 방법의 파랑–주황 간격이 "이상 사례에서 얼마나 떨어지나" | **PointNet++는 이상 사례에서 약 10%p 급락**(그래프상 약 91 → 약 81), Mask-MCNet도 약 4%p 하락, TSegNet은 약 98%대에서 거의 유지. 막대 수치는 본문에 없어 눈대중이며 정확한 값은 원문 미확인 |

#### Fig. 11 — 어려운 사례 결과와 confidence map ([원문 보기, PDF p.9](https://enigma-li.github.io/projects/tsegNet/paper/TSegNet_MIA_2021.pdf#page=9))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 결손·밀집·불규칙 형태 사례(빨간 상자)의 분할 결과, 마지막 행은 이상 사례 4개의 attention(confidence) map | 빨강 = 높은 confidence, 파랑 = 낮은 confidence | 낮은 confidence가 경계에 몰린다 → "경계가 어려운 곳"이라는 가정이 학습으로 확인됨 |

#### Fig. 13·14 — bounding box vs centroid, 결손치 ([원문 보기, PDF p.11](https://enigma-li.github.io/projects/tsegNet/paper/TSegNet_MIA_2021.pdf#page=11))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 13: centroid 모듈만 bounding box 회귀로 바꾸면 소구치 하나가 NMS에서 인접 대구치 박스와 겹쳐 제거되고, 견치는 박스가 치아를 덮지 못해 과소분할. Fig. 14: 정상(a), 빈자리 없이 견치·소구치 결손(b), 빈자리 있는 견치 결손(c) | (a)/(b) 쌍 비교 | 작고 촘촘한 치아에는 **박스보다 centroid가 안정적**. (b)처럼 빈자리 없는 결손은 전역 문맥에 의존하는 semantic 방법(PointNet++)이 특히 어려워하는데, 국소 점에서 centroid를 회귀하는 TSegNet은 견딘다 |

#### Fig. 15 — 실패 사례 ([원문 보기, PDF p.11](https://enigma-li.github.io/projects/tsegNet/paper/TSegNet_MIA_2021.pdf#page=11))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) 비정상 형태 사랑니 검출 실패(갈색 상자) (b) crown이 작은 왜소치(rudimentary tooth) 분할 부정확 | 상자 부위가 실패 영역 | 학습 데이터에 드문 치아(사랑니, 왜소치)에서 실패. 저자는 치아 종류 분포 불균형을 원인으로 봄 |

**실패 사례**: (1) 사랑니 — 형태 변이가 크고 crown 일부만 보여 검출 실패(Fig. 15a). (2) 왜소치 — 보이는 crown이 작아 배경이 치아로 섞임(Fig. 15b). (3) 파라미터 민감도: centroid 후보 수 M을 64로 줄이면 작은 하악 중절치를 놓쳐 성능 급락, 거리 필터 임계 0.2를 바꾸면 누락/과검출(Fig. 12, Sec. 4.4). (4) 학습셋의 번호 체계 그림(Fig. 3)에 제3대구치가 없어 사랑니의 번호 처리 방식은 원문 미확인.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Table 3 (테스트 400개), 평균 DSC_point:

```mermaid
xychart-beta
    title "Table 3 평균 DSC_point (%)"
    x-axis ["PointNet++", "Harmonic Field (반자동)", "Mask-MCNet", "TSegNet"]
    y-axis "DSC_point (%)" 80 --> 100
    bar [86.1, 93.2, 91.5, 98.0]
```

Table 3, 치아 번호 F1 (Harmonic Field는 번호를 내지 못해 제외):

```mermaid
xychart-beta
    title "Table 3 치아 번호 F1 (%)"
    x-axis ["PointNet++", "Mask-MCNet", "TSegNet"]
    y-axis "F1 (%)" 80 --> 100
    bar [87.4, 91.2, 94.2]
```

### 3.2 핵심 수치 표

Table 3 — 기존 방법 비교 (테스트 400개; PointNet++·Mask-MCNet·TSegNet은 같은 좌표 + 법선 입력으로 학습):

| 방법 | DSC_point 평균 ↑ | DSC_point 소구치 | DSC_surface 평균 ↑ | F1 ↑ | 시간 (s) ↓ | 비고 |
| --- | --- | --- | --- | --- | --- | --- |
| PointNet++ | 86.1 | 73.0 | 87.7 | 87.4 | 0.3 | 소구치에서 급락(교환기 환자의 소구치 수 변동) |
| Harmonic Field (Zou et al. 2015) | 93.2 | 95.0 | 93.4 | — | 30.0 | 반자동(사용자 입력 필요), 번호 예측 불가 |
| Mask-MCNet (Zanjani et al. 2019) | 91.5 | 90.1 | 92.5 | 91.2 | 18.1 | anchor 기반, patch로 나눠 처리 |
| **TSegNet** | **98.0** | **98.1** | **98.6** | **94.2** | 0.8 | |

치아 종류별 DSC_point(절치 / 견치 / 소구치 / 대구치): PointNet++ 90.5 / 91.9 / 73.0 / 88.8, Harmonic Field 92.2 / 90.0 / 95.0 / 95.4, Mask-MCNet 91.3 / 92.6 / 90.1 / 91.9, TSegNet 97.9 / 98.2 / 98.1 / 97.9.

지표 정의(Sec. 4.1): DSC_point는 point cloud에서, DSC_surface는 mesh 표면에서 face 면적 가중으로 계산한 Dice. F1은 치아 번호 식별의 macro F1. centroid 검출은 MeanD·MaxD(양방향 평균·최대 최근접 거리, unit ball 정규화 좌표 기준 ×10⁻³)로 평가. **mm 단위 경계 거리(HD 등)는 보고하지 않는다.**

**수치 불일치 메모**:
- 속도 향상 배수: 초록은 "20배", 본문 Sec. 4.3은 Mask-MCNet 대비 "거의 25배", Table 3으로 계산하면 18.1 / 0.8 ≈ 22.6배. 세 값이 서로 다르다.
- 초록의 "Dice +6.5%, F1 +3.0%"는 Mask-MCNet 대비 절대 %p 차이(98.0 − 91.5, 94.2 − 91.2)로 Table 3과 일치한다.
- Proposal 입력 차원: 본문 3 + 32 + 1 vs Fig. 2의 3 + 16 + 1.
- 본문 ablation에서 "bNet_cp-C-CD(-S)"라고 쓴 모델은 Table 1의 "bNet_cp-D-CD(-S)"와 같은 것으로 보인다(표기 오타).
- Table 3 캡션은 "qualitative comparisons"라고 적었지만 내용은 정량 비교다.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 1 — centroid 예측 손실 구성 (분할 네트워크는 baseline 고정):

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| baseline bNet_cp (모든 점을 최근접 centroid로 직접 회귀) | MaxD(Ĉ, C) 86.245 · DSC_point 94.3 / DSC_surface 95.2 | 출발점 |
| + 거리 추정 필터 (D) | MaxD(Ĉ, C) 60.065 · DSC 95.5 / 96.5 | 치아에서 먼 점 제거로 엉뚱한 centroid 감소, DSC +1.2 / +1.3 |
| + Chamfer distance 손실 (CD) | MeanD(C, Ĉ) 2.998 → 2.673, MeanD(Ĉ, C) 9.350 → 6.857 · DSC 95.9 / 96.8 | 양방향 대응으로 누락·과검출 모두 감소 |
| + 분리 손실 (S) | MaxD(Ĉ, C) 42.991 → 14.883 · DSC 96.1 / 96.9 | 수치 이득은 작지만(+0.2 / +0.1) 절치 누락을 막는 효과(Fig. 5) |

Table 2 — 분할 네트워크 구성 (centroid 네트워크는 D-CD-S 고정):

| 제거·변경한 구성요소 | 성능 변화 (DSC_point / DSC_surface / F1) | 해석 |
| --- | --- | --- |
| bNet_seg (단일 PointNet++ 분할) | 96.1 / 96.9 / 92.5 | Table 1 마지막 행과 같은 값(일관) |
| + cascade (bNet_seg-C) | 97.4 / 97.8 / 93.4 | 치아 몸체 결함 제거, F1 +0.9 |
| + confidence 가중 (TSegNet) | **98.0 / 98.6 / 94.2** | 경계 정밀도 개선, DSC +0.6 / +0.8 |

파라미터 민감도(Fig. 12, 그래프만 제시): 입력 점 수 N, proposal 점 수 n(4,096이 최적), centroid 후보 수 M(64면 급락, 256 이상이면 안정), 거리 임계 0.2, DBSCAN 임계 0.015(둔감).

## 4. 방법 핵심

- **입력/출력**: mesh vertex에서 균일 샘플링한 16,000점 × 6차원(좌표 + 법선) → 치아별 instance 마스크 + 치아 번호. point 라벨은 trilinear interpolation으로 mesh 표면에 전달.
- **백본**: PointNet++ (encoder SA 3단 + feature propagation decoder). 분할은 PointNet++ 두 개를 cascade.
- **핵심 아이디어**:
  1. **Centroid 기반 검출**: 박스 대신 centroid 회귀. 거리 추정으로 신뢰 못할 점 제거, Chamfer 손실로 양방향 대응, 분리 손실로 인접 치아 사이 애매한 centroid 억제, DBSCAN으로 중복 제거.
  2. **Proposal 표현**: centroid 최근접 4,096점(전체의 약 1/4)을 잘라, 좌표 + 전파 특징 + distance field(exp(−4·‖ĉ − p‖²))로 "어느 치아를 분할할지" 알려줌.
  3. **Confidence-aware cascade**: S1이 점별 confidence를 비지도로 학습(손실에 confidence 곱 + (1 − confidence)² 정규화), S2가 1 + (1 − confidence) 가중 BCE로 애매한 경계에 집중.
- **손실 함수**: centroid L_cp = L_D(smooth L1) + L_CD(Chamfer) + 0.1·L_S(분리). 분할 L_seg = L_S1(confidence 가중 BCE) + L_S2(가중 BCE) + L_ID(번호 CE).
- **학습 설정**: Adam, lr 1×10⁻³ 고정, 500 + 100 epoch, GTX 1080Ti 1장, 학습 약 4 + 18시간, 추론 0.8초/모델. Augmentation은 원문에 서술 없음(원문 미확인).

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 2,000개 대규모 실제 임상 데이터, 이상 사례 206개를 따로 분석(Fig. 10) | 데이터·코드 비공개. 공식 코드는 "Coming soon" 이후 공개되지 않음 |
| 치아 수를 고정하지 않는 **instance 방식**이라 결손치·교환기에 강함. 3DTeethSeg'22 챌린지 논문에서 Champers 팀 방법이 "largely inspired by TSegNet"이라고 명시했고, 1위 CGIP 팀 저장소(ToothGroupNetwork)도 TSegNet을 비교 모델로 재구현해 포함 | mm 단위 경계 지표 없음. Dice 98%가 경계 정밀도를 보장하지 않음 |
| 0.8초/모델로 빠름(Mask-MCNet 18.1초) | 사랑니·왜소치 등 드문 치아에서 실패. 제3대구치 처리 방식 불명 |
| 각 손실·모듈의 효과를 표와 그림으로 체계적으로 분리 | 16,000점 샘플링 해상도에서 분할 후 보간 → 원 mesh 경계 품질은 보간에 의존 |
| | 초록 "20배" vs 본문 "25배" 등 수치 서술 불일치, 그림–본문 차원 불일치 |

**재현성**: 코드 ☐ (공식 없음. 비공식 구현 2개 — ToothGroupNetwork 내 tsegnet, snake-head/tsegnet — 모두 GitHub 라이선스 표기 없음 → 재배포·상업 이용 불가로 간주해야 함) · 가중치 ☐ · 데이터 ☐ (비공개). 논문 © 2020 Elsevier(저자 PDF는 프로젝트 페이지에 공개).

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **Centroid 검출 → 치아별 crop 분할** 구조는 이후 IOS 치아 instance 분할에서 널리 쓰이는 설계다(3DTeethSeg'22에서도 Champers 팀이 TSegNet을 기반으로 했다고 명시). 로봇 경로 계획에서 "몇 번 치아가 어디 있나"를 결손치에도 견고하게 얻으려면 semantic(MeshSegNet류)보다 이 계열이 맞다.
  - **치아 centroid 자체가 유용한 출력**이다. CBCT–IOS 정합에서 양쪽 치아 centroid를 대응점으로 쓰면 초기 정렬(coarse registration)을 빠르게 잡을 수 있다. CBCT 쪽은 [ToothSeg](../../cbct/2025/2025_ToothSeg.md) 같은 instance 결과로 centroid를 얻고, 같은 FDI 번호끼리 짝지은 뒤 ICP로 정밀 정합하는 흐름이 자연스럽다.
  - Confidence map(Fig. 11)은 "경계가 불확실한 곳"을 알려준다. 로봇 작업 시 낮은 confidence 경계 구간에 안전 마진을 키우거나 사람 확인을 요청하는 규칙에 쓸 수 있다.
  - 비공식 구현(ToothGroupNetwork 저장소)은 Teeth3DS 형식으로 바로 학습해 볼 수 있지만 라이선스가 없으므로 **내부 실험·비교용으로만** 쓰고, 제품 코드는 논문을 보고 직접 구현해야 한다.
- **주의할 점**:
  - 지표가 Dice·F1뿐이라 경계 오차(mm)는 모른다. 치은 경계선 근처 작업에는 우리 데이터로 HD·경계 거리를 직접 재야 한다.
  - 데이터 출처(IOS인지 석고 모델 스캔인지)가 불분명하다. IOS 원본은 구멍·노이즈·혀/볼 점막이 섞여 도메인 차이가 클 수 있다.
  - 사랑니·왜소치·임플란트·보철(크라운) 같은 드문 형태는 검증되지 않았다. 로봇 대상 환자군에 보철이 많다면 별도 검증 필요.
  - 16,000점 샘플링 → 보간 구조라 원 mesh 해상도 경계는 보간 품질에 좌우된다.
- **다음 액션**:
  - [ ] ToothGroupNetwork 저장소의 tsegnet 구현으로 Teeth3DS 학습 후 우리 IOS 10건 평가(치아 누락, 번호 오류, 경계 HD mm) — 담당자 미정 — 기한 미정
  - [ ] IOS 치아 centroid(FDI 번호별)와 CBCT ToothSeg centroid로 초기 정합 → ICP 정밀 정합 프로토타입, 정합 오차(mm) 측정 — 담당자 미정 — 기한 미정
  - [ ] confidence map 기반 "불확실 경계" 표시를 로봇 경로 계획 안전 마진 규칙에 넣을 수 있는지 검토 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Xu et al. (TVCG 2019)](../2018/2018_Xu_ToothSegLabeling.md) | 선행 연구: 수작업 특징 + 2D CNN. TSegNet이 "결손치를 견고하게 처리 못하는 clustering 기반 방법"으로 분류 |
| [MeshSegNet (Lian et al., TMI 2020)](../2020/2020_Lian_MeshSegNet.md) | 선행 연구: mesh 그래프 학습 semantic 분할. 같은 이유로 결손치 약점 지적 |
| [Mask-MCNet (Zanjani et al., 2021)](../2021/2021_Zanjani_MaskMCNet.md) | 직접 비교 대상(Table 3): anchor 기반 3D Mask R-CNN. TSegNet이 정확도·속도 모두 앞섬 |
| [TSGCNet (Zhang et al., 2021)](../2021/2021_Zhang_TSGCNet.md) | 동시대 대안: 2-stream graph semantic 분할(Zhiming Cui 공저) |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../2022/2022_BenHamadou_Teeth3DS.md) | TSegNet의 비공개 데이터 한계를 메우는 공개 IOS 데이터셋 |
| [3DTeethSeg'22 Challenge (2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 후속: 참가팀(Champers) 방법이 TSegNet에서 크게 영감(챌린지 논문 Sec. 4.6). 1위 CGIP 팀 저장소(ToothGroupNetwork)에 TSegNet 재구현 포함 |
| [TSegFormer (Xiong et al., 2023)](../2023/2023_Xiong_TSegFormer.md) | 후속 비교 대상: transformer 기반 IOS 분할 |
| [CrossTooth (2025)](../2025/2025_CrossTooth.md) | 후속: 경계 정밀도 중심 IOS 분할 |
| [PointGroup (Jiang et al., 2020)](../2020/2020_Jiang_PointGroup.md) | 일반 3D instance 분할의 유사 아이디어: 점별 offset으로 중심을 향해 이동시킨 뒤 군집 — TSegNet의 centroid 투표 + DBSCAN과 같은 계열 |
| [ToothNet (Cui et al., CVPR 2019)](../../cbct/2019/2019_Cui_ToothNet.md) | 같은 1저자의 CBCT 치아 instance 분할. CBCT에서도 검출 후 분할 구조 |
| [Cui et al. 2022 — Tooth & Alveolar Bone (CBCT)](../../cbct/2022/2022_Cui_ToothAlveolarBone.md) | 같은 1저자의 후속 CBCT 연구: 치아 centroid·skeleton 기반 instance 분할 + 치조골 |
| [ToothSeg (CBCT, 2025)](../../cbct/2025/2025_ToothSeg.md) | 정합 파트너 후보: CBCT 치아 instance + FDI 번호 → IOS centroid와 번호 대응 정합 |
| [STSR Challenge (CBCT–IOS 정합)](../../cbct/2025/2025_STSRChallenge.md) | 응용 맥락: IOS 치아 분할을 CBCT–IOS 정합에 쓰는 벤치마크 |
