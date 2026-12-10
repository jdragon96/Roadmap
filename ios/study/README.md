# IOS 치아 분할 처음부터 배우기

구강 스캐너(IOS, Intraoral Scanner)로 얻은 치열 3D mesh에서 치아를 하나씩 나누고 FDI 번호를 붙이는 딥러닝을 처음 배우는 사람을 위한 학습 자료입니다. 스캔 데이터와 치아 번호 체계부터 point cloud 딥러닝, 3D instance segmentation, foundation model 활용과 2026년 최신 동향까지 순서대로 다룹니다. 모든 장은 [학습 자료 작성 규칙](../../StudyGuideRules.md)에 따라 **워밍업 문제 → 그림 → 직관 → 개념 → 수식 → 손계산 → 코드 → 연습문제** 순서로 되어 있습니다.

## 학습 순서

```mermaid
flowchart TD
    subgraph P1["1부 데이터"]
        C0["0장 큰 그림"] --> C1["1장 구강 스캔 데이터"]
        C1 --> C2["2장 치아 해부와 FDI 번호"]
        C1 --> C3["3장 mesh 기하"]
    end
    subgraph P2["2부 3D 딥러닝"]
        C4["4장 PointNet 계열"] --> C5["5장 graph와 mesh 신경망"]
        C5 --> C9["9장 Transformer와 sparse conv"]
    end
    subgraph P3["3부 instance 분할"]
        C6["6장 3D instance 분할"] --> C7["7장 손실 함수와 평가 지표"]
        C7 --> C8["8장 치아 분할 파이프라인"]
    end
    subgraph P4["4부 최신 흐름"]
        C10["10장 foundation model 활용"]
        C11["11장 벤치마크와 데이터"]
        C12["12장 후속 활용"]
        C13["13장 2026 최신 동향"]
    end
    C2 --> C6
    C3 --> C4
    C5 --> C6
    C8 --> C10
    C9 --> C10
    C8 --> C11
    C8 --> C12
    C10 --> C13
    C11 --> C13
    C12 --> C13
    C13 --> C14["14장 실습 로드맵"]
```

## 목차

| 장 | 제목 | 핵심 질문 | 소요 시간 |
| --- | --- | --- | --- |
| 0 | [IOS 치아 분할 큰 그림](00_Overview.md) | IOS 치아 분할은 무엇이고, 왜 로봇에 필요한가? | 30분 |
| 1 | [구강 스캔 데이터](01_IOSData.md) | 구강 스캐너는 어떻게 3D를 만들고, mesh 파일에는 무엇이 들어 있는가? | 50분 |
| 2 | [치아 해부와 FDI 번호](02_FDINumbering.md) | 치아 번호는 어떻게 매기고, 무엇이 헷갈리는가? | 40분 |
| 3 | [mesh 기하](03_MeshGeometry.md) | 법선, 곡률, 이웃은 어떻게 계산하고 왜 분할에 중요한가? | 50분 |
| 4 | [PointNet 계열](04_PointNet.md) | 순서가 없는 점 집합을 신경망은 어떻게 입력받는가? | 60분 |
| 5 | [graph와 mesh 신경망](05_GraphMeshNets.md) | 이웃 관계를 쓰면 무엇이 좋아지는가? | 50분 |
| 6 | [3D instance 분할](06_InstanceSegmentation.md) | 같은 종류의 물체 여러 개를 어떻게 하나씩 나누는가? | 60분 |
| 7 | [손실 함수와 평가 지표](07_LossAndMetrics.md) | mIoU, AP, TSA·TLA·TIR은 무엇을 재는가? | 50분 |
| 8 | [치아 분할 파이프라인](08_ToothSegPipelines.md) | 중심 검출, 치아별 crop, 경계 정제는 어떻게 이어지는가? | 50분 |
| 9 | [Transformer와 sparse conv](09_TransformersSparseConv.md) | 큰 point cloud를 효율적으로 처리하는 두 가지 방법은? | 50분 |
| 10 | [foundation model 활용](10_FoundationModels.md) | SAM, DINO, VLM을 3D 치아 분할에 어떻게 쓰는가? | 50분 |
| 11 | [벤치마크와 데이터](11_BenchmarksData.md) | Teeth3DS로 어떻게 공정하게 실험하고, 라이선스는 어떤가? | 40분 |
| 12 | [후속 활용](12_Downstream.md) | 분할 결과를 CBCT 정합, 로봇 경로, 교정 계획에 어떻게 쓰는가? | 40분 |
| 13 | [2026 최신 동향](13_Trends2026.md) | 지금 연구는 어디로 가고 있는가? | 40분 |
| 14 | [실습 로드맵](14_HandsOn.md) | 공개 데이터와 코드로 무엇부터 돌려 보는가? | 40분 |
| - | [용어집](Glossary.md) | 모든 장의 용어 정의 | - |

## 시작하기 전 자가진단

| 문제 | 막히면 복습할 것 |
| --- | --- |
| 두 벡터 (1, 0, 0)과 (0, 1, 0)의 외적은? | 외적 |
| 점 (0, 0, 0)과 (3, 4, 0) 사이 거리는? | 유클리드 거리 |
| 집합 {3, 1, 2}에 max를 적용한 결과는 원소 순서를 바꾸면 달라지는가? | 순서 불변 함수 |
| 정답 마스크와 예측 마스크의 교집합이 30, 합집합이 40이면 IoU는? | IoU |

<details><summary>정답</summary>

- (0, 0, 1)
- 5
- 달라지지 않는다 (max는 순서에 무관)
- 0.75

</details>

## 함께 보면 좋은 자료

- 논문 리뷰 목록: [ios/README.md](../README.md). 각 장의 "더 알아보기"에서 해당 리뷰로 연결됩니다.
- CBCT 분할은 [CBCT 학습 자료](../../cbct/study/README.md), 영상 합성은 [NVS 학습 자료](../../nvs/study/README.md)를 보세요.
