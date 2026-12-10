# IOS 치아 Instance Segmentation 논문 리뷰

구강 스캔(IOS: 치열의 3D mesh·point cloud)에서 치아를 하나씩 분리하고 FDI 번호를 붙이는 논문 12편과, 그 바탕이 되는 범용 3D point cloud instance segmentation 논문 5편을 [PaperReviewTemplate](../PaperReviewTemplate.md)에 따라 분석했습니다. 폴더는 **정식 게재 연도**(저널은 온라인 공개일, 학회는 개최 연도) 기준이며, 프리프린트만 있으면 arXiv v1 연도를 따릅니다.

## 흐름 한눈에 보기

```mermaid
flowchart LR
    subgraph GEN["범용 3D instance segmentation"]
        PG["PointGroup 2020<br/>offset voting"] --> SG["SoftGroup 2022<br/>soft grouping"]
        SG --> M3D["Mask3D 2023<br/>query 기반 mask"]
        M3D --> OF["OneFormer3D 2024<br/>통합 transformer"]
        OF --> SD["SegDINO3D 2026<br/>2D foundation feature"]
    end
    subgraph IOS["IOS 치아 분할"]
        XU["Xu 2018<br/>수작업 특징 + 2D CNN"] --> MSN["MeshSegNet 2020<br/>mesh graph"]
        MSN --> TSG["TSGCNet 2021<br/>좌표·법선 2-stream"]
        TSN["TSegNet 2020<br/>중심 투표 + 치아별 crop"]
        MMC["Mask-MCNet 2021<br/>3D box proposal"]
        TSG --> TSF["TSegFormer 2023<br/>transformer"]
        TSF --> CT["CrossTooth 2025<br/>경계 보존"]
        BAT["BATISNet 2025<br/>learnable query"]
        SAM["3DTeethSAM 2026<br/>SAM2 다시점"] --> AG["TSegAgent 2026<br/>SAM3 zero-shot + VLM"]
    end
    subgraph BENCH["벤치마크"]
        T3D["Teeth3DS 2022"] --> CH["3DTeethSeg'22 2023"]
    end
    PG -. "중심 투표" .-> TSN
    M3D -. "query 기반" .-> BAT
    CH --> CT
    CH --> SAM
```

## IOS 치아 분할 (12편)

| 연도 | 논문 | 방식 | 핵심 결과 | 코드·데이터 |
| --- | --- | --- | --- | --- |
| 2018 | [Xu](2018/2018_Xu_ToothSegLabeling.md) · TVCG | 수작업 특징 + 2D CNN + graph cut | 면적 기준 정확도 99.06% | 비공개 · ⚠ 본문 미확인 |
| 2020 | [MeshSegNet](2020/2020_Lian_MeshSegNet.md) · TMI | Mesh cell 단위 graph 학습 | 재평가 DSC 0.943 (후속 논문 기준) | 코드 MIT · ⚠ 본문 미확인 |
| 2020 | [TSegNet](2020/2020_Cui_TSegNet.md) · MedIA | 중심 투표 → 치아별 분할 | DSC 98.0%, 번호 F1 94.2%, 0.8 s | 비공식 구현만 |
| 2021 | [Mask-MCNet](2021/2021_Zanjani_MaskMCNet.md) · Neurocomputing | 3D Mask R-CNN | mIoU 0.98, 14.6 s | 비공개 |
| 2021 | [TSGCNet](2021/2021_Zhang_TSGCNet.md) · CVPR | 좌표·법선 2-stream GCN | mIoU 88.99 (8클래스) | 코드 (라이선스 없음) |
| 2022 | [Teeth3DS](2022/2022_BenHamadou_Teeth3DS.md) · arXiv | 공개 벤치마크 1,800 스캔 | 치아 23,999개 FDI 라벨 | ⚠ CC BY-NC-ND |
| 2023 | [3DTeethSeg'22](2023/2023_BenHamadou_3DTeethSeg22.md) · arXiv | 챌린지 보고서 | 1위 CGIP Score 0.9539 | 우승 코드 (라이선스 없음) |
| 2023 | [TSegFormer](2023/2023_Xiong_TSegFormer.md) · MICCAI | Transformer + 곡률 기반 손실 | mIoU 94.34 (16,000 스캔) | 코드 MIT |
| 2025 | [CrossTooth](2025/2025_CrossTooth.md) · CVPR | 경계 보존 다운샘플링 + 다시점 이미지 | mIoU 95.86, Boundary IoU 82.06 | 일부 공개 (라이선스 없음) |
| 2025 | [BATISNet](2025/2025_BATISNet.md) · arXiv | Learnable query instance 분할 | mIoU 84.42, mAP 81.93 | 없음 |
| 2026 | [3DTeethSAM](2026/2026_Lu_3DTeethSAM.md) · AAAI | SAM2 + adapter, 다시점 렌더링 | Teeth3DS T-mIoU 91.90 | 코드·가중치 (라이선스 없음) |
| 2026 | [TSegAgent](2026/2026_TSegAgent.md) · arXiv | SAM3 zero-shot + VLM 번호 부여 | 학습 없이 mIoU 93.37 | Apache-2.0, ⚠ SAM3·외부 VLM API 필요 |

## 범용 3D instance segmentation (5편)

| 연도 | 논문 | 방식 | 핵심 결과 (ScanNet) | 코드 라이선스 |
| --- | --- | --- | --- | --- |
| 2020 | [PointGroup](2020/2020_Jiang_PointGroup.md) · CVPR | Offset 투표 + 이중 군집화 | test AP50 63.6 | Apache-2.0 |
| 2022 | [SoftGroup](2022/2022_Vu_SoftGroup.md) · CVPR | Soft grouping + top-down 정제 | test AP50 76.1 | MIT |
| 2023 | [Mask3D](2023/2023_Schult_Mask3D.md) · ICRA | Transformer query → mask | test mAP 56.6 | MIT |
| 2024 | [OneFormer3D](2024/2024_Kolodiazhnyi_OneFormer3D.md) · CVPR | instance·semantic·panoptic 통합 | test mAP50 80.1 | ⚠ CC BY-NC |
| 2026 | [SegDINO3D](2026/2026_SegDINO3D.md) · AAAI | 2D 검출 모델 feature 융합 | ScanNet200 val mAP 40.2 | Apache-2.0 (DINO-X는 API) |

> ScanNet 사전학습 가중치는 ScanNet 이용 약관상 비상업용입니다. 범용 모델은 구조만 가져오고 IOS 데이터로 다시 학습해야 합니다.

## 목적별로 먼저 볼 논문

| 목적 | 먼저 볼 논문 | 이유 |
| --- | --- | --- |
| 공개 데이터로 바로 실험 | Teeth3DS → 3DTeethSeg'22 | 표준 벤치마크와 평가 지표(TSA, TLA, TIR), 우승 코드 |
| 치아별 분리와 FDI 번호 | TSegNet, 3DTeethSAM | 중심 검출 후 분할하는 구조, Teeth3DS 최고 수준 |
| 치아-잇몸 경계 정확도 | CrossTooth | 경계 IoU를 직접 개선, 로봇 경로 계획에 중요 |
| 라벨 없이 시작 | TSegAgent | 학습 없이 SAM3로 분할 (번호 부여 완전 정답률은 자체 데이터 52%) |
| 상용 가능한 구조 선택 | Mask3D, SoftGroup, TSegFormer | 코드가 MIT 라이선스 |

## 공통 시사점

- **IOS 치아 분할의 흐름은 범용 3D 분할을 따라왔습니다.** 중심 투표(PointGroup → TSegNet), query 기반 mask(Mask3D → BATISNet), 2D foundation model 활용(SegDINO3D, 3DTeethSAM → TSegAgent) 순서입니다.
- **치아는 일반 물체와 조건이 다릅니다.** 개수가 최대 32개로 정해져 있고 치열궁을 따라 순서가 있으며, 서로 붙어 있습니다. 번호 순서 제약과 경계 처리를 따로 넣은 방법이 좋은 성능을 냅니다.
- **좌우 구분과 번호 부여가 가장 어렵습니다.** CBCT와 마찬가지로 영역 분할보다 FDI 번호 부여의 오류가 큽니다 ([CBCT ToothSeg](../cbct/2025/2025_ToothSeg.md) 참고).
- **라이선스를 반드시 확인해야 합니다.** Teeth3DS는 CC BY-NC-ND라 상업적으로 쓰려면 Udini와 별도 계약이 필요합니다. 라이선스 파일이 없는 저장소는 기본 저작권이 적용되므로 그대로 쓸 수 없습니다.
- **CBCT와 함께 쓰는 방향을 고려해야 합니다.** IOS는 치관 표면이 정밀하고 CBCT는 치근과 뼈를 봅니다. IOS 치아 분할 결과는 CBCT-IOS 정합([STSR 2025](../cbct/2025/2025_STSRChallenge.md))과 구강 사진 기반 NVS([DentalGS](../nvs/2026/2026_DentalGS.md))의 기준으로도 쓰입니다.
