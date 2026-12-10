# [PointGroup] PointGroup: Dual-Set Point Grouping for 3D Instance Segmentation

> **한 줄 요약**: 점마다 semantic label과 "instance 중심까지의 offset"을 함께 예측한 뒤, 원래 좌표(P)와 offset으로 옮긴 좌표(Q) 두 집합에서 각각 같은 클래스 점을 BFS로 묶고, ScoreNet 점수 + NMS로 후보를 골라서, ScanNet v2 test AP50 63.6(이전 최고 54.9 대비 +8.7)을 달성한 bottom-up 3D instance segmentation의 기준 방법.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Li Jiang, Hengshuang Zhao, Shaoshuai Shi, Shu Liu, Chi-Wing Fu, Jiaya Jia (총 6명) · The Chinese University of Hong Kong, SmartMore |
| 학회/저널 · 연도 | CVPR 2020 (CVF Open Access 쪽수 4867–4876) |
| 링크 | [Paper (CVF)](https://openaccess.thecvf.com/content_CVPR_2020/html/Jiang_PointGroup_Dual-Set_Point_Grouping_for_3D_Instance_Segmentation_CVPR_2020_paper.html) · [arXiv 2004.01658](https://arxiv.org/abs/2004.01658) · [ar5iv HTML](https://ar5iv.labs.arxiv.org/html/2004.01658) · [Code](https://github.com/dvlab-research/PointGroup) (현재 JIA-Lab-research/PointGroup으로 이전, Apache-2.0) · Data: [ScanNet](http://www.scan-net.org/), [S3DIS](http://buildingparser.stanford.edu/dataset.html) |
| 태스크 | 3D 포인트 클라우드 semantic instance segmentation (점별 클래스 + instance ID) |
| 대상 구조 | 실내 장면의 물체 instance. ScanNet v2 18개 클래스(bathtub, bed, bookshelf, cabinet, chair, counter, curtain, desk, door, other furniture, picture, refrigerator, shower curtain, sink, sofa, table, toilet, window), S3DIS 13개 클래스. wall·floor 같은 stuff 클래스는 군집화에서 제외 |
| 데이터 | ScanNet v2: 1,613 scan(train 1,201 / val 312 / test 100), RGB-D 재구성 메시의 정점(점) · S3DIS: 6개 area 271개 장면(Area 5 테스트, 6-fold CV) · 둘 다 공개(이용약관 동의 필요). voxel 0.02 m |
| 핵심 지표 | ScanNet v2 test AP50 63.6 (Table 1) · ScanNet v2 val AP/AP50/AP25 34.8/56.9/71.3 (Table 2·3) · S3DIS Area 5 AP50 57.8, 6-fold AP50 64.0 / mPrec50 69.6 / mRec50 69.2 (Table 5) · 평균 추론 491 ms/scene, Titan Xp (Table 4) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#3D-instance-segmentation` `#point-cloud` `#bottom-up` `#offset-voting` `#center-shift` `#dual-set-clustering` `#ScoreNet` `#sparse-conv` `#ScanNet` `#S3DIS`

---

## 1. 3줄 요약

1. **문제** — 3D instance 분할은 2D보다 한참 뒤처져 있었다(ScanNet test AP50 최고 54.9). 원래 좌표로만 같은 클래스 점을 묶으면 붙어 있는 같은 클래스 물체(벽에 나란히 걸린 그림 두 장)가 하나로 합쳐진다.
2. **방법** — 점마다 instance 중심까지의 offset을 예측해 점들을 중심 쪽으로 "당겨서" 물체 사이 빈 공간(void space)을 넓힌다. 그리고 원래 좌표 P와 이동한 좌표 Q 양쪽에서 군집을 만들어(dual-set) 서로의 약점을 보완하고, ScoreNet이 후보 군집의 품질(IoU)을 점수화한 뒤 NMS로 중복을 지운다.
3. **결과** — ScanNet v2 test AP50 **63.6**(MTML 54.9 대비 절대 +8.7, 상대 +15.8%), 18개 클래스 중 13개 1위. S3DIS 6-fold AP50 64.0(SGPN 54.4 대비 +9.6).

## 2. 그림으로 보는 논문

> 그림 링크는 ar5iv HTML의 figure anchor와 CVF PDF 페이지(`#page=N`)를 함께 걸었다. ar5iv 버전의 표 수치는 CVF 버전과 같음을 확인했다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력 포인트 클라우드<br/>N개 점: xyz + RGB"] --> V["Voxelize<br/>0.02 m"]
    V --> U["Backbone<br/>Sparse conv U-Net<br/>SSC + SC"]
    U --> F["점별 feature F"]
    F --> S["Semantic branch<br/>MLP, CE loss<br/>argmax로 hard label"]
    F --> O["Offset branch<br/>중심까지 offset o_i<br/>L1 + direction loss"]
    O --> Q["이동 좌표 Q = P + O"]
    S --> CP["군집화 on P<br/>반경 r = 3 cm 안 같은 label 점을 BFS<br/>50점 이하 군집 버림"]
    S --> CQ["군집화 on Q<br/>같은 알고리즘"]
    Q --> CQ
    CP --> SN["ScoreNet<br/>군집별 voxelize, 작은 U-Net<br/>max-pool, MLP + sigmoid"]
    CQ --> SN
    SN --> N["NMS<br/>IoU 0.3"]
    N --> OUT["최종 instance<br/>클래스 = 군집 점들의 semantic label"]
```

Stuff 클래스(wall, floor)로 예측된 점은 군집화 전에 visited 처리해서 아예 묶지 않는다(Algorithm 1). 그래서 instance의 클래스는 군집을 만든 semantic label 그대로다. 별도의 instance 분류기가 없다는 점이 뒤에서 SoftGroup이 고친 지점이다.

### 2.2 핵심 Figure 해설

#### Fig. 2 — 네트워크 구조 ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2004.01658#S2.F2) · [CVF PDF p.3](https://openaccess.thecvf.com/content_CVPR_2020/papers/Jiang_PointGroup_Dual-Set_Point_Grouping_for_3D_Instance_Segmentation_CVPR_2020_paper.pdf#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) backbone + 두 branch, (b) dual-set 군집화, (c) ScoreNet + NMS의 3단 구조 | 왼쪽 U-Net에서 나온 feature F가 semantic(S)·offset(O) 두 갈래로 갈라지고, 가운데에서 P와 Q=P+O 두 좌표 집합으로 각각 군집 C_p, C_q를 만든 뒤, 오른쪽 ScoreNet이 군집 점수 S_c를 낸다 | 전체가 "점별 예측 → 규칙 기반 묶기 → 학습된 점수로 고르기"다. 묶는 단계(BFS)는 학습되지 않는 휴리스틱이고 반경 r이 핵심 하이퍼파라미터다 |

#### Algorithm 1 — 군집화 ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2004.01658#alg1) · [CVF PDF p.4](https://openaccess.thecvf.com/content_CVPR_2020/papers/Jiang_PointGroup_Dual-Set_Point_Grouping_for_3D_Instance_Segmentation_CVPR_2020_paper.pdf#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 반경 r 안에서 같은 semantic label을 가진 미방문 점을 queue로 넓혀 가는 BFS 군집화 | 입력: 좌표 X(P 또는 Q), label S, 반경 r, 최소 점 수 N_θ. 출력: 점 수가 N_θ를 넘는 군집 집합 | 반경 r 이웃은 미리 병렬로 찾아 둔다(ball query). r보다 멀리 떨어진 같은 클래스 물체는 묶이지 않는다. 즉 "물체 사이에 r보다 큰 틈이 있다"는 가정 위에 서 있다 |

#### Fig. 3 — (a) ScoreNet 구조, (b) 점-중심 거리 분포 ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2004.01658#S3.F3) · [CVF PDF p.5](https://openaccess.thecvf.com/content_CVPR_2020/papers/Jiang_PointGroup_Dual-Set_Point_Grouping_for_3D_Instance_Segmentation_CVPR_2020_paper.pdf#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) M개 군집을 각각 voxelize → 공유 가중치 작은 U-Net → 군집별 max-pool → MLP + sigmoid로 점수. (b) ScanNet train+val에서 점과 자기 instance 중심 사이 거리 히스토그램 | (b)의 가로축이 거리(m), 대부분 0–1 m에 몰려 있다 | 큰 물체의 경계 점은 중심에서 멀어 offset 크기를 정확히 맞히기 어렵다 → 크기와 무관한 direction loss(음의 cosine)를 추가한 근거. ScoreNet은 0/1이 아닌 IoU 기반 soft label로 학습 |

#### Table 1 — ScanNet v2 test AP50 ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2004.01658#S3.T1) · [CVF PDF p.6](https://openaccess.thecvf.com/content_CVPR_2020/papers/Jiang_PointGroup_Dual-Set_Point_Grouping_for_3D_Instance_Segmentation_CVPR_2020_paper.pdf#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 2019-11-15 기준 ScanNet 벤치마크 test AP50, 18개 클래스별 | 행 = 방법, 첫 열 = 평균 AP50, 나머지 = 클래스별 | 평균 63.6으로 1위, 13/18 클래스 1위. 다만 counter는 11.6으로 여전히 매우 낮다(큰 평면형 물체) |

#### Fig. 4 — P만 / Q만 / 둘 다 군집화한 결과 비교 (정성) ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2004.01658#S4.F4) · [CVF PDF p.7](https://openaccess.thecvf.com/content_CVPR_2020/papers/Jiang_PointGroup_Dual-Set_Point_Grouping_for_3D_Instance_Segmentation_CVPR_2020_paper.pdf#page=7))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 같은 장면에서 (i) P만, (ii) Q만, (iii) P+Q로 학습·추론한 instance 예측과, 마지막 열에 (iii)의 결과를 이동 좌표 Q로 그린 그림(stuff 점 제외) | instance마다 다른 색. 벽에 나란히 걸린 그림들을 주목 | (i)은 그림 여러 장을 한 instance로 합친다. (ii)는 그림을 잘 나누지만 물체 경계가 부정확하다. (iii)이 둘의 장점을 합친다. 마지막 열은 offset이 점들을 중심에 촘촘히 모아 instance 사이 틈을 만든다는 것을 직접 보여준다 |

#### Fig. 5 — ScanNet v2(위)·S3DIS(아래) 정성 결과 ([원문 보기 ar5iv](https://ar5iv.labs.arxiv.org/html/2004.01658#S4.F5) · [CVF PDF p.8](https://openaccess.thecvf.com/content_CVPR_2020/papers/Jiang_PointGroup_Dual-Set_Point_Grouping_for_3D_Instance_Segmentation_CVPR_2020_paper.pdf#page=8))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 입력, semantic GT, semantic 예측, instance GT, instance 예측 5열 | semantic은 클래스 색, instance는 instance별 임의 색 | 저자 서술: 3D 기하 정보를 잘 잡아 정밀한 instance 마스크를 낸다. 성공 사례 위주 그림이라 실패 분석용은 아니다 |

**실패 사례**: (1) P만 쓰면 가까이 붙은 같은 클래스 물체(그림, 의자)가 한 instance로 합쳐진다(Fig. 4 (i), 본문 4.2.2). (2) Q만 쓰면 큰 물체(curtain, counter)의 경계 점 offset이 부정확해 경계가 잘린다(Fig. 4 (ii)). (3) 반경 r이 작으면 점 밀도가 낮은 부분에서 군집이 자라지 못하고, 크면 가까운 같은 클래스 물체를 합친다(Table 3). (4) 결론에서 저자 스스로 "semantic 예측 오류가 instance 묶기에 그대로 전파되는 문제"를 남은 과제로 적었다. hard label로 묶으므로 한 물체의 일부가 다른 클래스로 예측되면 그 부분은 떨어져 나간다. 이 한계가 [SoftGroup](../2022/2022_Vu_SoftGroup.md)의 출발점이다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

ScanNet v2 hidden test, 평균 AP50 (Table 1, 2019-11-15 벤치마크 기준):

```mermaid
xychart-beta
    title "Table 1 ScanNet v2 test AP50 (%)"
    x-axis ["SGPN", "3D-BEVIS", "R-PointNet", "DPC", "3D-SIS", "MASC", "PanopticFusion", "3D-BoNet", "MTML", "PointGroup"]
    y-axis "AP50 (%)" 0 --> 70
    bar [14.3, 24.8, 30.6, 35.5, 38.2, 44.7, 47.8, 48.8, 54.9, 63.6]
```

군집화 좌표 집합 ablation, ScanNet v2 val AP50 (Table 2):

```mermaid
xychart-beta
    title "Table 2 군집화 좌표 집합별 val AP50 (%)"
    x-axis ["P only", "Q only", "P and Q"]
    y-axis "AP50 (%)" 45 --> 60
    bar [50.7, 52.9, 56.9]
```

### 3.2 핵심 수치 표

지표: AP = IoU 0.50–0.95(0.05 간격) 평균, AP50·AP25 = IoU 0.5·0.25에서의 AP. S3DIS는 추가로 mPrec50·mRec50(IoU 0.5, score 0.2 미만 군집 제거 후).

ScanNet v2 test (Table 1, 평균 AP50과 일부 클래스 AP50):

| 방법 | 평균 AP50 ↑ | chair | picture | counter | 비고 |
| --- | --- | --- | --- | --- | --- |
| SGPN | 14.3 | 27.5 | 1.4 | 2.9 | |
| 3D-SIS | 38.2 | 57.7 | 7.5 | 1.3 | RGB 다시점 + 기하 |
| MASC | 44.7 | 63.3 | 32.7 | 0.2 | |
| 3D-BoNet | 48.8 | 48.4 | 12.5 | 9.8 | box 기반 top-down |
| MTML | 54.9 | 64.7 | 18.2 | 0.4 | 이전 최고 |
| **PointGroup** | **63.6** | **79.7** | **47.6** | **11.6** | 13/18 클래스 1위 |

PointGroup 논문은 ScanNet test에서 AP50만 보고한다. 같은 test 서버 기준 AP(mAP)는 후속 논문 [Mask3D](../2023/2023_Schult_Mask3D.md) Table I에 40.7로 실려 있다(PointGroup 원문에는 없음).

S3DIS (Table 5):

| 설정 | 방법 | AP50 ↑ | mPrec50 ↑ | mRec50 ↑ |
| --- | --- | --- | --- | --- |
| Area 5 | SGPN | - | 36.0 | 28.7 |
| Area 5 | ASIS | - | 55.3 | 42.4 |
| Area 5 | **PointGroup** | **57.8** | **61.9** | **62.1** |
| 6-fold | SGPN | 54.4 | 38.2 | 31.2 |
| 6-fold | PartNet | - | 56.4 | 43.4 |
| 6-fold | ASIS | - | 63.6 | 47.5 |
| 6-fold | 3D-BoNet | - | 65.6 | 47.6 |
| 6-fold | **PointGroup** | **64.0** | **69.6** | **69.2** |

추론 시간 (Table 4, ScanNet val에서 무작위 4개 장면을 Titan Xp로 100회 측정한 평균, ms):

| 장면 | 점 수 | 전체 | backbone + 2 branch | ball query P / 군집 P | ball query Q / 군집 Q | ScoreNet | NMS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 239,261 | 865 | 332 | 95 / 16 | 95 / 70 | 176 | 82 |
| 2 | 45,557 | 261 | 177 | 5 / 2 | 5 / 5 | 52 | 14 |
| 3 | 186,857 | 567 | 281 | 44 / 9 | 45 / 31 | 95 | 62 |
| 4 | 60,071 | 271 | 180 | 6 / 3 | 7 / 15 | 55 | 6 |
| 평균 | 132,937 | **491** | 243 | 38 / 8 | 38 / 30 | 95 | 41 |

Q에서의 군집화가 P보다 느리다(이동한 점들이 촘촘해 이웃이 많아짐). 시간이 점 수와 장면 복잡도에 따라 크게 달라진다(261–865 ms).

### 3.3 Ablation — 무엇이 효과가 있었나

모두 ScanNet v2 val.

| 제거·변경한 구성요소 | 성능 변화 (AP / AP50 / AP25) | 해석 |
| --- | --- | --- |
| 원래 좌표 P만 군집화 | 28.3 / 50.7 / 65.9 | 붙은 같은 클래스 물체가 합쳐짐 (Table 2) |
| 이동 좌표 Q만 군집화 | 32.8 / 52.9 / 67.7 | 분리는 좋아지나 큰 물체 경계 offset 부정확 |
| **P와 Q 둘 다 (최종)** | **34.8 / 56.9 / 71.3** | 두 집합의 후보를 ScoreNet + NMS로 고르면 상보적 |
| 반경 r = 2 cm | 28.5 / 50.1 / 65.1 | 점 밀도 낮은 부분에서 군집이 못 자람 (Table 3) |
| **r = 3 cm (기본)** | **34.8 / 56.9 / 71.3** | 최적 |
| r = 4 cm | 33.7 / 55.2 / 70.0 | 가까운 물체 합침 위험 증가 |
| r = 5 cm | 34.2 / 55.2 / 69.9 | |
| ScoreNet 대신 instance 내부 평균 semantic 확률을 점수로 | 30.2 / 51.9 / 68.9 | ScoreNet이 AP +4.6. 군집 "품질"을 따로 학습하는 것이 중요 (본문 4.2.2) |

offset loss를 L1만 쓴 경우와 direction loss를 더한 경우의 비교 수치는 원문에 없다(원문 미확인).

## 4. 방법 핵심

- **입력/출력**: 장면 전체 포인트 클라우드(xyz + RGB) → 점별 semantic label + instance ID. 학습 시 장면당 최대 250k 점(넘으면 무작위 crop), 테스트 시 crop 없이 장면 전체 입력. S3DIS는 밀도가 높아 crop 전에 1/4로 무작위 subsample.
- **백본**: voxel 0.02 m로 voxelize한 뒤 Submanifold Sparse Convolution(SSC)·Sparse Convolution(SC)으로 만든 U-Net([13] Graham et al. 절차), voxel feature를 다시 점으로 복원.
- **핵심 아이디어**:
  1. **Offset branch**: 점마다 자기 instance 중심(instance 점들의 평균 좌표)까지의 3D 벡터를 회귀. VoteNet의 vote와 비슷하지만 일부 seed가 아니라 모든 점이 offset을 낸다.
  2. **Dual-set 군집화**: P에서의 군집은 경계가 정확하고, Q에서의 군집은 붙은 물체를 잘 나눈다. 두 결과를 그냥 합쳐 후보로 쓰고 고르는 일은 ScoreNet에 맡긴다.
  3. **ScoreNet**: 군집 단위로 다시 voxelize해 작은 U-Net에 넣고 max-pool한 feature로 점수를 낸다. 목표값은 GT와의 최대 IoU로 만든 soft label(IoU < 0.25 → 0, IoU > 0.75 → 1, 그 사이 선형).
- **손실 함수**: L = L_sem(CE) + L_o_dir(offset 방향 음의 cosine, MTML [23] 방식) + L_o_reg(offset L1, instance 위의 점만) + L_c_score(ScoreNet BCE, soft label).
- **학습 설정**: Adam, base lr 0.001. 군집 반경 r = 0.03 m, 최소 군집 점 수 N_θ = 50, NMS IoU 0.3. GPU 종류·학습 epoch/iteration·batch size는 원문 미확인(추론 측정만 Titan Xp). 공식 README의 공개 체크포인트는 ScanNet val 35.2/57.1/71.4(mAP/mAP50/mAP25)로, 논문 val 수치(34.8/56.9/71.3)와 약간 다르다.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| 구조가 단순하고 직관적이다. "점을 중심으로 당긴 다음 묶는다"는 아이디어가 이후 HAIS·SoftGroup·SSTNet 등 거의 모든 bottom-up 3D instance 방법과 치과 IOS 분할(TSegNet 계열)의 기본 틀이 됐다 | 군집화가 학습되지 않는 BFS라서 반경 r, 최소 점 수, NMS 임계값 같은 손 튜닝 값에 민감하다(Table 3). 데이터 스케일이 바뀌면 다시 맞춰야 한다 |
| Dual-set 효과를 정량(Table 2)·정성(Fig. 4)으로 분명히 보였다 | semantic hard label로 묶기 때문에 semantic 오류가 instance 오류로 그대로 전파된다(저자도 결론에서 인정) |
| ScoreNet으로 군집 품질을 학습 기반으로 평가(+4.6 AP) | instance 클래스를 따로 분류하지 않는다. 한 물체의 클래스가 섞여 예측되면 조각난다 |
| 코드와 ScanNet 학습 체크포인트 공개 | 추론 시간이 장면 크기에 따라 261–865 ms로 출렁인다. 학습 하이퍼파라미터(epoch, batch) 서술이 부족하다 |
| ScanNet·S3DIS 두 데이터셋에서 큰 폭 개선 | 큰 평면형·비볼록 물체(counter AP50 11.6)는 중심 offset이 잘 안 맞는다. 중심이라는 기하 가정의 한계 |

**재현성**: 코드 ☑ (Apache-2.0, 저장소는 dvlab-research → JIA-Lab-research로 이전) · 가중치 ☑ (ScanNet v2 학습 모델 1개, Google Drive) · 데이터 ☑ (ScanNet·S3DIS 공개, 단 ScanNet 이용약관은 "non-commercial research and educational purposes"만 허용). 코드는 수정된 spconv 1.0에 의존해서 최신 CUDA/PyTorch에서 빌드가 어렵다(README 기준). 실사용은 spconv 2.x로 다시 짠 SoftGroup 코드베이스가 더 현실적이다.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **"점별 offset → 중심 주변으로 모으기 → 묶기"는 IOS 치아 분할에 거의 그대로 옮겨진다.** 치아는 크기가 비슷하고(대략 수 mm–1 cm 단위) 볼록한 편인 instance라서, 실내 물체보다 오히려 중심 기반 표현이 잘 맞는다. 치과 쪽 [TSegNet](../2020/2020_Cui_TSegNet.md)이 치아 중심점(centroid)을 먼저 예측하고 치아별로 분할하는 구조인데, 같은 계열의 생각이다. PointGroup은 그 일반형으로서 "왜 중심으로 모으면 붙은 instance가 갈라지는가"를 가장 깔끔하게 보여준다.
  - **Dual-set이 IOS에서 더 중요한 이유**: 실내 장면은 물체 사이에 빈 공간이 있다는 가정(void space)이 대체로 맞지만, IOS 메시에서는 **이웃 치아가 접촉점에서 맞닿고 모든 치아가 잇몸 표면으로 이어져 있다.** semantic을 "치아 / 잇몸" 2-class로 두면 원래 좌표 P에서의 BFS는 치열 전체를 한 덩어리로 묶는다. 이동 좌표 Q에서의 군집화가 사실상 필수다. 잇몸은 PointGroup의 stuff 클래스(wall/floor)처럼 군집화에서 빼면 된다.
  - **ScoreNet(군집별 IoU 예측)**은 로봇에 특히 쓸모가 있다. 치아마다 "이 분할을 얼마나 믿을 수 있나"를 숫자로 받아, 낮은 점수의 치아는 로봇 동작 전에 사람 확인을 요청하는 안전 게이트로 쓸 수 있다.
- **주의할 점**:
  - **스케일 재조정**: r = 3 cm, voxel 2 cm, 점-중심 거리 0–1 m(Fig. 3b)는 모두 방 크기 기준이다. IOS는 mm 단위이고 치아 사이 틈이 거의 없으므로 voxel 크기·반경 r·최소 점 수를 치아 크기와 메시 정점 간격에 맞춰 처음부터 다시 정해야 한다. Table 3처럼 r에 민감하니 ablation을 꼭 돌릴 것.
  - **고정 개수·순서 정보를 안 쓴다**: 치아는 악궁당 최대 16개, FDI 번호 순서로 줄지어 있다는 강한 사전지식이 있는데 PointGroup은 이를 전혀 쓰지 않는다. 클래스가 "치아" 하나뿐이면 번호(FDI)를 붙이는 단계를 따로 만들어야 하고, 반대로 FDI 32개를 semantic class로 두면 좌우 대칭 치아·인접 소구치의 hard label 혼동이 instance를 쪼갠다(이 문제는 [SoftGroup](../2022/2022_Vu_SoftGroup.md)의 soft grouping이 다룬다). CBCT 쪽 [ToothSeg](../../cbct/2025/2025_ToothSeg.md)의 동적계획법 번호 순서 최적화 같은 후처리를 붙이는 것을 검토.
  - **경계 정확도**: Fig. 4 (ii)처럼 큰 물체 경계 점의 offset이 부정확하다. 치아에서는 대구치의 치은 경계·인접면 경계가 여기에 해당하고, 로봇 작업에는 이 경계 정밀도가 가장 중요하다. 경계 보강(boundary-aware loss 등, 예: [BATISNet](../2025/2025_BATISNet.md))을 같이 봐야 한다.
  - **라이선스**: 코드 Apache-2.0이라 상업 이용·수정은 고지 조건만 지키면 가능하다. 공개 체크포인트는 ScanNet(비상업 연구·교육 한정 약관)으로 학습됐고 실내 장면용이라 치아에는 쓸모도 없다. 우리 데이터 또는 라이선스를 확인한 IOS 데이터([Teeth3DS](../2022/2022_BenHamadou_Teeth3DS.md))로 새로 학습해야 한다.
- **다음 액션**:
  - [ ] Teeth3DS 일부로 "치아/잇몸 semantic + offset + Q-군집화" 베이스라인을 SoftGroup 코드베이스(spconv 2.x)로 구성하고, P only / Q only / P+Q를 비교 — 담당자 미정 — 기한 미정
  - [ ] IOS 스케일에 맞는 voxel 크기·반경 r·최소 점 수 sweep (Table 3 방식) — 담당자 미정 — 기한 미정
  - [ ] ScoreNet 점수와 실제 치아 IoU의 상관을 측정해 "사람 확인 요청" 임계값 후보 정하기 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [SoftGroup (Vu et al., CVPR 2022)](../2022/2022_Vu_SoftGroup.md) | 후속 연구: PointGroup의 hard semantic 묶기를 soft score 묶기 + top-down 정제로 고침. ScanNet test AP50 63.6 → 76.1 |
| [Mask3D (Schult et al., ICRA 2023)](../2023/2023_Schult_Mask3D.md) | 대조: offset/중심 투표와 군집화 휴리스틱을 버리고 instance query로 마스크를 직접 예측 |
| [OneFormer3D (Kolodiazhnyi et al., 2024)](../2024/2024_Kolodiazhnyi_OneFormer3D.md) | 후속 계열: query 기반 통합 3D 분할 |
| [SegDINO3D (2025)](../2026/2026_SegDINO3D.md) | 후속 계열: 최신 3D instance 분할 |
| [TSegNet (Cui et al., 2021)](../2020/2020_Cui_TSegNet.md) | 치과 적용: 치아 중심점 예측 후 치아별 분할. PointGroup과 같은 "중심 기반" 계열 |
| [Mask-MCNet (Zanjani et al., 2021)](../2021/2021_Zanjani_MaskMCNet.md) | 치과 대조: proposal(detection) 기반 top-down IOS 치아 instance 분할 |
| [BATISNet (2025)](../2025/2025_BATISNet.md) | 치과 대조: 초록 기준 proposal-free, learnable dental query + boundary-aware loss. 상세는 해당 리뷰 참고 |
| [MeshSegNet (Lian et al., 2020)](../2020/2020_Lian_MeshSegNet.md) | 치과 대조: 메시 셀 단위 semantic(치아 번호) 분할. instance를 semantic class로 푸는 방식 |
| [TSGCNet (Zhang et al., 2021)](../2021/2021_Zhang_TSGCNet.md) | 치과 대조: 좌표·법선 2-stream graph 기반 semantic 분할 |
| [Xu et al. 2019 — Tooth Segmentation and Labeling](../2018/2018_Xu_ToothSegLabeling.md) | 치과 선행 연구: IOS 치아 분할·라벨링 초기 딥러닝 |
| [TSegFormer (Xiong et al., 2023)](../2023/2023_Xiong_TSegFormer.md) | 치과: Transformer 기반 IOS 분할 |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../2022/2022_BenHamadou_Teeth3DS.md) | 데이터셋: IOS 치아 분할·번호 공개 데이터 |
| [3DTeethSeg22 Challenge (Ben-Hamadou et al., 2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | 벤치마크: Teeth3DS 기반 챌린지 결과 비교 |
| [CrossTooth (2025)](../2025/2025_CrossTooth.md) | 치과 최신: IOS 치아 분할 |
| [3DTeethSAM (Lu et al., 2025)](../2026/2026_Lu_3DTeethSAM.md) | 치과 최신: SAM 계열 foundation model 활용 |
| [TSegAgent (2026)](../2026/2026_TSegAgent.md) | 치과 최신: 학습 없이 foundation model 기반 분할 |
| [ToothSeg (CBCT, 2025)](../../cbct/2025/2025_ToothSeg.md) | 다른 모달리티 참고: 치열 번호 순서를 동적계획법으로 최적화하는 후처리 |
