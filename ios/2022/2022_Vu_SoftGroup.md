# [SoftGroup] SoftGroup for 3D Instance Segmentation on Point Clouds

> **한 줄 요약**: PointGroup 계열의 "hard semantic label로 묶기"를 "semantic 점수가 임계값 τ = 0.2를 넘는 모든 클래스로 묶기(soft grouping)"로 바꿔 한 점이 여러 클래스 후보에 들어가게 하고, 그렇게 늘어난 후보를 top-down 정제 단계(instance 분류 + 마스크 + 마스크 점수)로 걸러서, ScanNet v2 test AP50 76.1(이전 최고 HAIS 69.9 대비 +6.2)과 S3DIS Area 5 AP50 66.1(+6.8)을 345 ms/scan 속도로 달성했다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Thang Vu, Kookhoi Kim, Tung M. Luu, Thanh Nguyen, Chang D. Yoo (총 5명) · KAIST |
| 학회/저널 · 연도 | CVPR 2022 (CVF Open Access 쪽수 2708–2715). 공식 README에 Oral로 표기. 확장판 SoftGroup++는 TPAMI 2023(README 표기, 이 리뷰 범위 밖) |
| 링크 | [Paper (CVF)](https://openaccess.thecvf.com/content/CVPR2022/html/Vu_SoftGroup_for_3D_Instance_Segmentation_on_Point_Clouds_CVPR_2022_paper.html) · [arXiv 2203.01509](https://arxiv.org/abs/2203.01509) · [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/2203.01509) · [Code](https://github.com/thangvubk/SoftGroup) (MIT) · Data: [ScanNet](http://www.scan-net.org/), [S3DIS](http://buildingparser.stanford.edu/dataset.html) |
| 태스크 | 3D 포인트 클라우드 semantic instance segmentation (+ 마스크에서 뽑은 3D box로 object detection 평가) |
| 대상 구조 | 실내 장면 물체 instance. ScanNet v2 18개 클래스(bathtub, bed, bookshelf, cabinet, chair, counter, curtain, desk, door, other furniture, picture, fridge, shower curtain, sink, sofa, table, toilet, window), S3DIS 13개 클래스 |
| 데이터 | ScanNet v2: 1,613 scan(train 1,201 / val 312 / hidden test 100) · S3DIS: 6개 area 271개 장면(Area 5 테스트, 6-fold CV) · 둘 다 공개(이용약관 동의 필요). voxel 0.02 m |
| 핵심 지표 | ScanNet v2 test AP50 76.1 (Table 1) · ScanNet v2 val AP/AP50/AP25 46.0/67.6/78.9, box AP50/AP25 59.4/71.6 (Table 3) · S3DIS Area 5 AP/AP50 51.6/66.1, 6-fold 54.4/68.9 (Table 2) · 345 ms/scan, Titan X (Table 4) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#3D-instance-segmentation` `#point-cloud` `#soft-grouping` `#top-down-refinement` `#offset-voting` `#bottom-up` `#sparse-conv` `#ScanNet` `#S3DIS`

---

## 1. 3줄 요약

1. **문제** — PointGroup·HAIS·SSTNet 같은 bottom-up 방법은 점마다 argmax로 한 클래스만 정한 뒤 묶는다. 물체 일부의 클래스가 틀리면(cabinet의 일부가 other furniture로 예측) 그 오류가 instance로 그대로 번져 (1) GT와 겹침이 낮은 instance, (2) 잘못된 클래스 영역에서 생긴 false positive가 나온다.
2. **방법** — (a) **Soft grouping**: 클래스별로 "점수 > τ인 점"을 잘라 그 부분집합 안에서 중심 이동 좌표로 묶는다. 한 점이 여러 클래스 후보에 들어가므로 진짜 클래스의 instance가 온전하게 잡힌다. (b) **Top-down refinement**: 후보마다 backbone feature를 모아 tiny U-Net에 넣고, instance 분류(배경 클래스 포함)·후보 내부 마스크·마스크 점수를 예측해 잘못 생긴 후보는 배경으로 버린다.
3. **결과** — ScanNet v2 hidden test AP50 **76.1**(HAIS 69.9 대비 +6.2, 18개 중 12개 클래스 1위). val에서 baseline 대비 AP/AP50/AP25 +6.5/+6.5/+3.4.

## 2. 그림으로 보는 논문

> 그림 링크는 ar5iv HTML figure anchor와 CVF PDF 페이지(`#page=N`)를 함께 걸었다. ar5iv 버전 표 수치가 CVF 버전과 같음을 확인했다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력 포인트 클라우드<br/>xyz + RGB"] --> V["Voxelize 0.02 m"]
    V --> U["U-Net backbone<br/>Submanifold Sparse Conv"]
    U --> S["Semantic branch<br/>2-layer MLP<br/>점별 클래스 점수 S"]
    U --> O["Offset branch<br/>2-layer MLP<br/>중심까지 offset"]
    S --> SG["Soft grouping<br/>클래스마다 점수 > tau 0.2 인 점만 슬라이스<br/>이동 좌표에서 거리 < b 0.04 m 연결"]
    O --> SG
    SG --> P["instance 후보<br/>모든 클래스 결과의 합집합<br/>전경 + 배경 점 섞임"]
    P --> FE["후보별 backbone feature 추출"]
    U --> FE
    FE --> TU["Tiny U-Net"]
    TU --> C["Classification<br/>N_class + 1 배경"]
    TU --> M["Segmentation<br/>후보 내부 마스크"]
    TU --> MS["Mask scoring<br/>예측 IoU"]
    C --> OUT["최종 instance<br/>신뢰도 = 분류 점수 x 마스크 점수"]
    M --> OUT
    MS --> OUT
```

Bottom-up(점별 예측 → 묶기)으로 후보를 넉넉하게 만들고 top-down(후보 단위 분류·마스크)으로 정리하는 2단 구조다. PointGroup의 ScoreNet이 "점수만" 매겼다면, SoftGroup의 정제 단계는 클래스를 다시 정하고 마스크를 다시 자르고 배경이면 버린다.

### 2.2 핵심 Figure 해설

#### Fig. 1 — SoftGroup 유무에 따른 instance 결과 ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2203.01509#S1.F1) · [CVF PDF p.1](https://openaccess.thecvf.com/content/CVPR2022/papers/Vu_SoftGroup_for_3D_Instance_Segmentation_on_Point_Clouds_CVPR_2022_paper.pdf#page=1))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 같은 semantic 예측에서 SoftGroup 없이/있이 만든 instance 비교 | 위에서부터 semantic GT, semantic 예측, SoftGroup 없는 instance, SoftGroup 있는 instance. 마지막 줄은 semantic 색표 | cabinet 일부가 other furniture로 잘못 예측되면 hard grouping은 cabinet을 잘라 먹고 other furniture false positive를 만든다. SoftGroup은 같은 semantic 예측으로도 cabinet을 온전히 잡는다 |

#### Fig. 2 — 핵심 직관 ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2203.01509#S1.F2) · [CVF PDF p.2](https://openaccess.thecvf.com/content/CVPR2022/papers/Vu_SoftGroup_for_3D_Instance_Segmentation_on_Point_Clouds_CVPR_2022_paper.pdf#page=2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 1의 cabinet 하나를 떼어 soft grouping → classification 흐름 표시 | 위 경로: soft grouping으로 cabinet 전체 instance가 생기고 분류기가 Cabinet으로 판정. 아래 경로: 잘못된 영역에서 생긴 후보를 분류기가 Background로 판정 | "후보는 넉넉하게(recall), 정리는 분류기로(precision)"가 SoftGroup 전체를 한 장으로 요약한다 |

#### Fig. 3 — 전체 구조 ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2203.01509#S1.F3) · [CVF PDF p.3](https://openaccess.thecvf.com/content/CVPR2022/papers/Vu_SoftGroup_for_3D_Instance_Segmentation_on_Point_Clouds_CVPR_2022_paper.pdf#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 왼쪽 bottom-up grouping(U-Net → semantic/offset branch → soft grouping), 오른쪽 top-down refinement(feature extractor → tiny U-Net → 분류/분할/마스크 점수) | 왼쪽에서 오른쪽으로 진행. 가운데 "Instance proposals"가 두 단계의 경계 | backbone·두 branch·이동 좌표 묶기는 PointGroup과 같다. 새로운 것은 묶을 때 쓰는 label(soft)과 오른쪽 정제 단계 두 가지다 |

#### Fig. 4 — 임계값 τ에 따른 semantic recall·precision ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2203.01509#S3.F4) · [CVF PDF p.4](https://openaccess.thecvf.com/content/CVPR2022/papers/Vu_SoftGroup_for_3D_Instance_Segmentation_on_Point_Clouds_CVPR_2022_paper.pdf#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 가로축 τ(0.0–0.5), 세로축 클래스 평균 recall(왼쪽)·precision(오른쪽). 점선은 hard 예측의 값 | τ를 낮출수록 recall은 오르고 precision은 떨어진다 | hard 예측의 recall은 79.1%로, 클래스별로 20% 넘는 점이 진짜 클래스 묶음에 못 들어간다. τ = 0.2에서 precision이 약 50%라 정제 단계가 받는 전경·배경 점 비율이 균형을 이룬다는 것이 τ 선택 근거 |

#### Fig. 5 — ScanNet v2 val 정성 결과 ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2203.01509#S3.F5) · [CVF PDF p.6](https://openaccess.thecvf.com/content/CVPR2022/papers/Vu_SoftGroup_for_3D_Instance_Segmentation_on_Point_Clouds_CVPR_2022_paper.pdf#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| semantic GT, semantic 예측, SoftGroup 없는 instance, SoftGroup 있는 instance, instance GT 5열 | 점선 박스가 semantic 예측이 틀린 영역 | semantic이 틀린 영역에서도 SoftGroup의 instance 마스크는 GT에 가깝다. "semantic을 고치는 것"이 아니라 "semantic 오류가 instance로 번지지 않게 하는 것"이 핵심 |

**실패 사례**: SoftGroup 논문 자체에는 실패 사례 그림이나 한계 절이 없다. 후속 [Mask3D](../2023/2023_Schult_Mask3D.md) 보충자료 Fig. 6이 SoftGroup의 실패 두 가지를 보여준다. (1) U자형 큰 테이블처럼 **크고 비볼록한 물체**는 중심 예측이 어려워 두 조각으로 나뉜다. (2) **나란히 붙은 의자 8개**의 중심이 정확히 안 맞자 군집화가 모두 한 덩어리로 묶었고, 정제 단계가 그 덩어리를 버려서 의자 8개를 전부 놓쳤다. 둘 다 "중심 투표 + 거리 기반 묶기"라는 기하 가정의 한계이며, 치아처럼 촘촘히 붙은 instance에서 그대로 재현될 수 있는 유형이다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

ScanNet v2 hidden test, 평균 AP50 (Table 1, 2021-11-13 벤치마크 기준, 일부 방법만 발췌):

```mermaid
xychart-beta
    title "Table 1 ScanNet v2 test AP50 (%)"
    x-axis ["MTML", "3D-MPA", "PointGroup", "GICN", "DyCo3D", "PE", "OccuSeg", "SSTNet", "HAIS", "SoftGroup"]
    y-axis "AP50 (%)" 50 --> 80
    bar [54.9, 61.1, 63.6, 63.8, 64.1, 64.5, 67.2, 69.8, 69.9, 76.1]
```

Soft grouping 임계값 τ에 따른 ScanNet v2 val AP (Table 6, τ 미사용 = hard 예측 44.3):

```mermaid
xychart-beta
    title "Table 6 tau 별 val AP (%)"
    x-axis ["0.01", "0.1", "0.2", "0.3", "0.4", "0.5"]
    y-axis "AP (%)" 38 --> 48
    line [40.1, 45.3, 46.0, 45.2, 44.7, 43.9]
```

### 3.2 핵심 수치 표

지표: AP = IoU 0.50–0.95(0.05 간격) 평균, AP50·AP25 = IoU 0.5·0.25에서의 AP. S3DIS는 mCov, mWCov, mPrec50, mRec50도 보고.

ScanNet v2 hidden test (Table 1, 평균 AP50과 일부 클래스):

| 방법 | 평균 AP50 ↑ | cabinet | chair | counter | desk | picture |
| --- | --- | --- | --- | --- | --- | --- |
| PointGroup | 63.6 | 50.5 | 79.7 | 11.6 | 38.4 | 47.6 |
| OccuSeg | 67.2 | 57.6 | 84.2 | 47.7 | 52.4 | 45.1 |
| SSTNet | 69.8 | 55.6 | 80.3 | 38.7 | 41.7 | 70.2 |
| HAIS | 69.9 | 67.5 | 80.8 | 27.9 | 46.5 | 55.9 |
| **SoftGroup** | **76.1** | **71.6** | **86.2** | 24.3 | **65.5** | 69.9 |

SoftGroup 논문은 test에서 AP50만 보고한다. 같은 test 서버 기준 AP(mAP)는 [Mask3D](../2023/2023_Schult_Mask3D.md) Table I에 50.4로 실려 있다(SoftGroup 원문에는 없음). counter는 여전히 약하다(24.3, OccuSeg 47.7).

S3DIS (Table 2):

| 설정 | 방법 | AP ↑ | AP50 ↑ | mCov | mWCov | mPrec50 | mRec50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Area 5 | PointGroup | - | 57.8 | - | - | 61.9 | 62.1 |
| Area 5 | SSTNet | 42.7 | 59.3 | - | - | 65.5 | 64.2 |
| Area 5 | HAIS | - | - | 64.3 | 66.0 | 71.1 | 65.0 |
| Area 5 | **SoftGroup** | **51.6** | **66.1** | **66.1** | **68.0** | **73.6** | **66.6** |
| 6-fold | PointGroup | - | 64.0 | - | - | 69.6 | 69.2 |
| 6-fold | SSTNet | 54.1 | 67.8 | - | - | 73.5 | 73.4 |
| 6-fold | HAIS | - | - | 67.0 | 70.4 | 73.2 | 69.4 |
| 6-fold | **SoftGroup** | **54.4** | **68.9** | **69.3** | **71.7** | **75.3** | 69.8 |

ScanNet v2 val, instance 분할과 object detection (Table 3, box는 예측 마스크에서 뽑은 axis-aligned box):

| 방법 | AP50 | AP25 | Box AP50 | Box AP25 |
| --- | --- | --- | --- | --- |
| 3D-MPA | 51.9 | 72.4 | 49.2 | 64.2 |
| PointGroup | 51.7 | 71.3 | 48.9 | 61.5 |
| SSTNet | 64.3 | 74.0 | 52.7 | 62.5 |
| HAIS | 64.4 | 75.6 | 53.1 | 64.3 |
| **SoftGroup** | **67.6** | **78.9** | **59.4** | **71.6** |

추론 시간 (Table 4, ScanNet val, 같은 Titan X): SGPN 158,439 ms · ASIS 181,913 · GSPN 12,702 · 3D-BoNet 9,202 · GICN 8,615 · OccuSeg 1,904 · PointGroup 452 · SSTNet 428 · HAIS 339 · **SoftGroup 345**(점별 예측 152 + soft grouping 123 + top-down 정제 70). 본문은 soft grouping을 132 ms로 적었지만 표의 합(152 + 123 + 70 = 345)은 123과 맞다.

### 3.3 Ablation — 무엇이 효과가 있었나

모두 ScanNet v2 val, AP / AP50 / AP25.

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| Baseline (hard grouping + ScoreNet 순위) | 39.5 / 61.1 / 75.5 | 출발점, 사실상 PointGroup 계열 (Table 5) |
| + soft grouping만 | 41.6 / 63.8 / 79.2 | recall이 늘어 AP25가 특히 상승 |
| + top-down 정제만 | 44.3 / 65.4 / 78.1 | 높은 IoU 구간(AP) 개선 폭이 더 큼 |
| **+ 둘 다 (최종)** | **46.0 / 67.6 / 78.9** | baseline 대비 +6.5 / +6.5 / +3.4 |
| τ = 0.01 | 40.1 / 58.5 / 69.2 | 너무 낮으면 배경 점이 넘쳐 hard 예측(44.3)보다 나쁨 (Table 6) |
| **τ = 0.2 (기본)** | **46.0 / 67.6 / 78.9** | 최적 |
| τ = 0.5 | 43.9 / 64.8 / 77.7 | 너무 높으면 hard 예측과 비슷하거나 더 나쁨 |
| 정제 단계: 분류 branch만 | 41.1 / 64.6 / 79.7 | (Table 7) |
| + 마스크 branch | 45.7 / 68.4 / 79.5 | 높은 IoU 구간 개선, AP50은 이 설정이 최고 |
| + 마스크 점수 branch | 46.0 / 67.6 / 78.9 | AP만 소폭 상승, AP50·AP25는 오히려 하락 |
| instance 클래스를 semantic 다수결로 결정 | 45.0 / 65.6 / 76.2 | 분류 branch로 정하면 46.0 / 67.6 / 78.9 (Table 8) |

Table 6의 τ = 0.4 행은 AP50이 46.1로 적혀 있다. 앞뒤 값(66.8, 64.8)으로 보아 오탈자일 가능성이 크다(CVF·arXiv 양쪽 동일, 원문 그대로 둠).

## 4. 방법 핵심

- **입력/출력**: 장면 전체 포인트 클라우드(좌표 + 색) → instance마다 클래스, 점 마스크, 신뢰도. 학습 시 장면당 최대 250k 점으로 무작위 crop, 추론 시 장면 전체. S3DIS는 1/4 무작위 downsample 후 crop, 추론 시 장면을 4등분해 backbone을 통과시킨 뒤 feature를 합쳐 이후 단계 처리.
- **백본**: Submanifold Sparse Convolution U-Net(PointGroup·HAIS와 같은 계열). 공식 코드는 HAIS 체크포인트를 사전학습 backbone으로 쓴다(README 기준. 논문 본문에는 "구현 세부는 [4, 15]를 따름"이라고만 서술).
- **핵심 아이디어**:
  1. **Soft grouping**: 클래스 j마다 s_ij > τ인 점 부분집합을 만들고, 그 안에서 이동 좌표 거리 < b인 점끼리 연결해 후보를 만든 뒤 모든 클래스의 후보를 합친다. 한 점이 여러 후보에 들어갈 수 있다. 부분집합 단위라 빠르다.
  2. **Top-down 정제**: 후보 IoU > 0.5면 양성(가장 IoU 높은 GT에 할당), 나머지는 음성. 분류 branch는 N_class + 1(배경) 분류, 분할 branch는 후보 안 전경/배경 점 마스크, 마스크 점수 branch는 예측 마스크의 IoU를 회귀. 최종 신뢰도 = 분류 점수 × 마스크 점수.
  3. **Instance 클래스는 분류 branch가 정한다**: 점별 semantic의 다수결이 아니라 instance 전체 feature로 한 번에 분류(Table 8에서 +1.0 AP).
- **손실 함수**: L = L_semantic(CE) + L_offset(L1, instance 위 점만) + L_class(CE) + L_mask(BCE, 양성 후보만) + L_mask_score(L2, 양성 후보만).
- **학습 설정**: PyTorch, 120k iteration, Adam, batch 4, lr 0.001 + cosine annealing, voxel 0.02 m, 묶기 bandwidth b = 0.04 m, τ = 0.2. 학습 GPU 종류·학습 시간은 논문에 없음(원문 미확인). README: 리팩터링 후 4 GPU 분산 학습으로 ScanNet 학습이 약 10시간, 추론 288 ms/scan(Titan X).

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 아이디어가 단순하다(argmax → 임계값). 기존 PointGroup 계열 파이프라인에 거의 그대로 끼워 넣을 수 있다 | 여전히 중심 투표 + 거리 묶기다. 크고 비볼록한 물체, 촘촘히 붙은 같은 클래스 물체에서 실패한다(Mask3D 보충자료 Fig. 6) |
| bottom-up(빠름)과 top-down(정확한 instance 단위 판단)의 장점을 합쳤고, 345 ms로 HAIS와 비슷한 속도 | τ, b 같은 손 튜닝 하이퍼파라미터가 남아 있다. τ가 너무 낮거나 높으면 hard 예측보다 나빠진다(Table 6) |
| 구성요소별 기여를 Table 5–8에서 깔끔하게 분리해 보였다 | 실패 사례·한계 분석이 논문에 없다 |
| ScanNet·S3DIS 둘 다 코드·학습 모델 공개(MIT), spconv 2.x로 리팩터링돼 지금도 돌리기 쉽다 | 한 점이 여러 후보에 들어가므로 최종 출력에서 instance끼리 겹칠 수 있다. 겹침 처리 방식은 원문 미확인 |
| 마스크에서 box를 뽑아 detection 지표까지 보고(Table 3) | Table 6 τ = 0.4 행 오탈자, 본문·표의 soft grouping 시간 불일치(132 vs 123 ms) 같은 작은 오류 |

**재현성**: 코드 ☑ (MIT) · 가중치 ☑ (ScanNet v2, S3DIS, STPLS3D, Google Drive. HAIS 사전학습 backbone도 spconv 2.x로 변환해 제공) · 데이터 ☑ (ScanNet·S3DIS 공개. ScanNet 이용약관은 "non-commercial research and educational purposes" 한정). 의존성 spconv는 Apache-2.0.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **FDI 번호 혼동 문제에 정확히 맞는 처방이다.** IOS 치아 분할에서 흔한 오류는 "한 치아 안에서 일부 점은 14번, 일부는 15번으로 예측"되는 것이다(인접 소구치, 좌우 대칭 치아, 결손치 옆 치아). hard label로 묶으면 치아가 둘로 쪼개지거나 가짜 치아가 생긴다. SoftGroup 방식이면 (a) 점수가 τ를 넘는 여러 번호 후보로 묶어 치아 전체를 하나의 후보로 잡고, (b) **치아 단위 분류기가 번호를 한 번에 정한다**(Table 8: 점 다수결 대비 +1.0 AP). 치아 번호를 점 단위가 아니라 instance 단위로 정해야 한다는 근거로 쓸 수 있다.
  - **Top-down 정제 = 치아별 crop 후 정밀 분할**. 치과 쪽 [TSegNet](../2020/2020_Cui_TSegNet.md)이 중심을 찾은 뒤 치아 주변을 따로 정밀 분할하는 것과 같은 2단 구조다. SoftGroup은 이 2단을 한 네트워크로 end-to-end 학습하고 backbone feature를 재사용한다는 점이 다르다. [Mask-MCNet](../2021/2021_Zanjani_MaskMCNet.md) 같은 proposal 기반 방법과 비교하면, SoftGroup은 box가 아니라 "점 집합 후보"를 쓴다. 표면에만 점이 있는 IOS에서도 같은 이유(표면 점만으로는 좋은 3D box를 만들기 어렵다, 본문 3.2)가 적용된다.
  - **마스크 점수(예측 IoU)**는 치아별 신뢰도로 쓸 수 있다. 로봇 동작 전 "신뢰도 낮은 치아는 사람 확인" 규칙의 입력값 후보.
  - 코드가 MIT이고 spconv 2.x 기반이라 IOS 베이스라인을 세우기에 PointGroup 원본보다 훨씬 쉽다. README에 custom dataset 가이드가 있다.
- **주의할 점**:
  - **촘촘히 붙은 instance에서의 실패 유형**(Mask3D 보충 Fig. 6의 의자 8개가 한 덩어리 → 정제 단계가 통째로 버림)은 치열에서 그대로 일어날 수 있다. 치아는 접촉점으로 맞닿아 있고 중심 간 거리가 작다. 이 경우 "덩어리를 버리는" 정제 동작이 **치아 여러 개를 한꺼번에 놓치는** 결과로 이어진다. 로봇 안전 관점에서는 누락이 가장 위험하므로, 고정 개수(악궁당 최대 16개)와 번호 순서를 이용한 누락 검사를 후처리로 붙여야 한다.
  - **스케일 재조정**: voxel 2 cm, b = 4 cm는 방 크기 기준. IOS는 mm 단위라 voxel·b를 치아 크기·메시 정점 간격에 맞게 다시 정해야 한다. τ = 0.2의 근거(precision 약 50%)도 클래스 수(치아 FDI 번호 + 잇몸)와 클래스 분포가 다르니 Fig. 4 같은 recall–precision 곡선을 우리 데이터로 다시 그려 정할 것.
  - 한 점이 여러 후보에 들어가므로 최종 출력에서 두 치아 마스크가 겹칠 수 있다. 치아별 메시 분할을 로봇 경로 계획에 넘기려면 겹침 해소 규칙(점마다 신뢰도 최대 instance 하나만)이 필요하다.
  - **라이선스**: 코드 MIT, spconv Apache-2.0이라 상업 이용 가능(고지 유지). 공개 가중치는 ScanNet(비상업 연구·교육 한정)·S3DIS로 학습돼 상업 제품에 그대로 쓰면 안 되고, 실내 장면용이라 치아에는 의미도 없다. backbone 초기화에 쓰는 HAIS 체크포인트도 ScanNet 학습분이다. 우리 데이터로 처음부터 학습하는 경로를 기본으로 잡을 것.
- **다음 액션**:
  - [ ] SoftGroup 코드베이스에 IOS 데이터 로더(메시 정점 = 점, 좌표 + 법선) 추가, Teeth3DS 일부로 hard vs soft grouping 비교 — 담당자 미정 — 기한 미정
  - [ ] 치아 번호를 점 다수결 vs 분류 branch로 정했을 때 FDI 번호 정확도 비교(Table 8 재현) — 담당자 미정 — 기한 미정
  - [ ] 붙은 치아가 한 후보로 묶여 통째로 버려지는 사례 빈도 측정, 고정 개수·순서 기반 누락 검사 후처리 설계 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [PointGroup (Jiang et al., CVPR 2020)](../2020/2020_Jiang_PointGroup.md) | 선행 연구: SoftGroup의 backbone·offset·이동 좌표 묶기의 원형. hard label 묶기의 한계가 SoftGroup의 출발점 |
| [Mask3D (Schult et al., ICRA 2023)](../2023/2023_Schult_Mask3D.md) | 후속·비교: 중심 투표와 묶기를 버린 query 기반. ScanNet test mAP 50.4(SoftGroup) → 56.6. 보충자료에서 SoftGroup 실패 사례 분석 |
| [OneFormer3D (Kolodiazhnyi et al., 2024)](../2024/2024_Kolodiazhnyi_OneFormer3D.md) | 후속 계열: query 기반 통합 3D 분할 |
| [SegDINO3D (2025)](../2026/2026_SegDINO3D.md) | 후속 계열: 최신 3D instance 분할 |
| [TSegNet (Cui et al., 2021)](../2020/2020_Cui_TSegNet.md) | 치과 적용: 치아 중심 예측 → 치아별 분할의 2단 구조. SoftGroup의 bottom-up + top-down과 대응 |
| [Mask-MCNet (Zanjani et al., 2021)](../2021/2021_Zanjani_MaskMCNet.md) | 치과 대조: proposal(detection) 기반 IOS 치아 instance 분할 |
| [BATISNet (2025)](../2025/2025_BATISNet.md) | 치과 대조: 초록 기준 proposal-free, learnable dental query + 인접 치아 boundary-aware loss. 상세는 해당 리뷰 참고 |
| [MeshSegNet (Lian et al., 2020)](../2020/2020_Lian_MeshSegNet.md) | 치과 대조: 메시 셀 단위로 치아 번호를 semantic class로 예측. hard label 혼동 문제가 그대로 있는 방식 |
| [TSGCNet (Zhang et al., 2021)](../2021/2021_Zhang_TSGCNet.md) | 치과 대조: 좌표·법선 2-stream graph 기반 semantic 분할 |
| [Xu et al. 2019 — Tooth Segmentation and Labeling](../2018/2018_Xu_ToothSegLabeling.md) | 치과 선행 연구 |
| [TSegFormer (Xiong et al., 2023)](../2023/2023_Xiong_TSegFormer.md) | 치과: Transformer 기반 IOS 분할 |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../2022/2022_BenHamadou_Teeth3DS.md) | 데이터셋: IOS 치아 분할·번호 공개 데이터 |
| [3DTeethSeg22 Challenge (Ben-Hamadou et al., 2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 벤치마크: Teeth3DS 기반 챌린지 |
| [CrossTooth (2025)](../2025/2025_CrossTooth.md) | 치과 최신: IOS 치아 분할 |
| [3DTeethSAM (Lu et al., 2025)](../2026/2026_Lu_3DTeethSAM.md) | 치과 최신: SAM 계열 foundation model 활용 |
| [TSegAgent (2026)](../2026/2026_TSegAgent.md) | 치과 최신: 학습 없이 foundation model 기반 분할 |
