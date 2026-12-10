# CBCT 분할 처음부터 배우기

치과용 CBCT(Cone-Beam CT)에서 치아, 악골, 하치조관(IAC)을 분할하는 딥러닝을 처음 배우는 사람을 위한 학습 자료입니다. CBCT 영상이 만들어지는 원리부터 U-Net, nnU-Net, 치아 번호 부여, 가는 관 구조 분할, foundation model과 2026년 최신 동향까지 순서대로 다룹니다. 모든 장은 [학습 자료 작성 규칙](../../StudyGuideRules.md)에 따라 **워밍업 문제 → 그림 → 직관 → 개념 → 수식 → 손계산 → 코드 → 연습문제** 순서로 되어 있습니다.

## 학습 순서

```mermaid
flowchart TD
    subgraph P1["1부 데이터"]
        C0["0장 큰 그림"] --> C1["1장 CBCT 영상의 원리"]
        C1 --> C2["2장 의료 영상 데이터 다루기"]
    end
    subgraph P2["2부 분할 기초"]
        C3["3장 분할 문제의 종류"] --> C4["4장 CNN과 U-Net"]
        C4 --> C5["5장 손실 함수와 평가 지표"]
        C5 --> C6["6장 nnU-Net"]
        C6 --> C7["7장 패치 학습과 추론"]
    end
    subgraph P3["3부 치과 특화"]
        C8["8장 치아 instance와 FDI 번호"]
        C9["9장 하치조관과 가는 구조"]
        C12["12장 CBCT와 IOS 융합"]
    end
    subgraph P4["4부 최신 흐름"]
        C10["10장 Transformer와 foundation model"]
        C11["11장 라벨이 적을 때"]
        C13["13장 2026 최신 동향"]
    end
    C2 --> C3
    C7 --> C8
    C7 --> C9
    C7 --> C10
    C10 --> C11
    C8 --> C12
    C11 --> C13
    C12 --> C13
    C9 --> C13
    C13 --> C14["14장 실습 로드맵"]
```

## 목차

| 장 | 제목 | 핵심 질문 | 소요 시간 |
| --- | --- | --- | --- |
| 0 | [CBCT 분할 큰 그림](00_Overview.md) | CBCT 분할은 무엇이고, 왜 로봇 수술에 필요한가? | 30분 |
| 1 | [CBCT 영상의 원리](01_CBCTImaging.md) | X선 사진 수백 장이 어떻게 3D 볼륨이 되고, 어떤 아티팩트가 생기는가? | 50분 |
| 2 | [의료 영상 데이터 다루기](02_MedicalImageData.md) | DICOM, NIfTI, voxel 간격, 좌표계, 정규화는 어떻게 다루는가? | 50분 |
| 3 | [분할 문제의 종류](03_SegmentationBasics.md) | semantic, instance, panoptic 분할은 무엇이 다른가? | 40분 |
| 4 | [CNN과 U-Net](04_CNN_UNet.md) | 3D 합성곱과 U-Net 구조는 어떻게 voxel마다 라벨을 붙이는가? | 60분 |
| 5 | [손실 함수와 평가 지표](05_LossAndMetrics.md) | Dice, HD95, ASSD는 무엇을 재고, 왜 서로 다른 답을 내는가? | 60분 |
| 6 | [nnU-Net](06_nnUNet.md) | 왜 새 구조보다 설정이 중요하고, nnU-Net은 무엇을 자동으로 정하는가? | 50분 |
| 7 | [패치 학습과 추론](07_PatchInference.md) | GPU 메모리에 안 들어가는 볼륨을 어떻게 학습하고 예측하는가? | 40분 |
| 8 | [치아 instance와 FDI 번호](08_ToothInstanceFDI.md) | 붙어 있는 치아를 하나씩 나누고 번호를 붙이려면? | 60분 |
| 9 | [하치조관과 가는 구조](09_IACThinStructures.md) | 가늘고 끊기기 쉬운 관은 왜 어렵고 어떻게 다루는가? | 50분 |
| 10 | [Transformer와 foundation model](10_TransformersFoundation.md) | Swin UNETR, SAM 계열은 CBCT에서 얼마나 쓸모 있는가? | 50분 |
| 11 | [라벨이 적을 때](11_LabelEfficient.md) | semi-supervised, few-shot, 능동 학습은 어떻게 라벨을 아끼는가? | 50분 |
| 12 | [CBCT와 IOS 융합](12_CBCT_IOS_Fusion.md) | 두 영상을 어떻게 정합하고 합쳐서 쓰는가? | 50분 |
| 13 | [2026 최신 동향](13_Trends2026.md) | 지금 연구는 어디로 가고 있는가? | 40분 |
| 14 | [실습 로드맵](14_HandsOn.md) | 공개 모델과 데이터로 무엇부터 돌려 보는가? | 40분 |
| - | [용어집](Glossary.md) | 모든 장의 용어 정의 | - |

## 시작하기 전 자가진단

| 문제 | 막히면 복습할 것 |
| --- | --- |
| 512 × 512 × 400 크기의 float32 볼륨은 몇 MB인가? | 메모리 계산 (4바이트 × 개수) |
| 집합 A = {1, 2, 3, 4}, B = {3, 4, 5}의 교집합 크기와 합집합 크기는? | 집합 |
| 3개 값 [2, 1, 0]에 softmax를 적용하면 가장 큰 확률은 약 얼마인가? | softmax |
| 3×3 필터로 합성곱을 두 번 하면 출력 한 칸이 보는 입력 범위는? | 합성곱 |

<details><summary>정답</summary>

- 약 400 MB (512 × 512 × 400 × 4 = 419,430,400 바이트, 1 MB = 2^20 바이트 기준)
- 교집합 2, 합집합 5
- 약 0.665
- 5×5

</details>

## 함께 보면 좋은 자료

- 논문 리뷰 목록: [cbct/README.md](../README.md). 각 장의 "더 알아보기"에서 해당 리뷰로 연결됩니다.
- 구강 스캔 분할은 [IOS 학습 자료](../../ios/study/README.md), 영상 합성은 [NVS 학습 자료](../../nvs/study/README.md)를 보세요.
