# CBCT Segmentation 논문 리뷰

치과용 CBCT에서 치아, 악골, 하치조관(IAC)을 분할하는 딥러닝 논문 15편을 [PaperReviewTemplate](../PaperReviewTemplate.md)에 따라 분석했습니다. 폴더는 **최초 공식 공개 연도**(온라인 게재일, 프리프린트만 있으면 arXiv v1 날짜) 기준으로 나눴습니다.

## 흐름 한눈에 보기

```mermaid
timeline
    title CBCT Segmentation 연구 흐름
    2019 : ToothNet - 첫 딥러닝 치아 instance 분할
    2020 : Jaskari - 하악관 분할, coarse 라벨 637개
    2021 : Shaheen - 3단 3D U-Net 치아 번호 부여
         : Wang - 2D MS-D로 턱과 치아 동시 분할
    2022 : Cui - 4,938 스캔 다기관 검증
         : Cipriano - IAN dense 라벨 공개
    2023 : 3D-U-SAM - SAM 기반 few-shot
    2024 : ToothFairy - IAC 챌린지
         : DentalSegmentator - 공개 nnU-Net 모델
         : STS 2023 - semi-supervised 챌린지
    2025 : ToothFairy2 - 42클래스 공개 데이터셋
         : ToothSeg - 치아 instance와 FDI 번호
         : STSR 2025 - 근관 분할과 CBCT-IOS 정합
    2026 : ToothFairy2 Challenge - nnU-Net 계열 우승
         : AACNet - 경계 영역 cascade 보정
```

## 연도별 목록

| 연도 | 논문 | 대상 구조 | 핵심 결과 | 코드·가중치·데이터 |
| --- | --- | --- | --- | --- |
| 2019 | [ToothNet](2019/2019_Cui_ToothNet.md) · CVPR | 치아 instance + 번호 | DSC 92.37%, 번호 정확도 96.85% (테스트 8개) | 비공개 |
| 2020 | [Jaskari](2020/2020_Jaskari_MandibularCanal.md) · Sci Rep | 하악관 | ASSD 0.45 mm, DSC 0.57–0.58 | 비공개 |
| 2021 | [Shaheen](2021/2021_Shaheen_MultiClassTooth.md) · J Dent | 치아 32개 번호별 | DSC 0.90, HD95 0.56 mm, 번호 96.6% | 상용 서비스만 |
| 2021 | [Wang](2021/2021_Wang_MulticlassOrthodontics.md) · JDR | 턱 + 치아 | DSC 턱 0.934, 치아 0.945 | 네트워크 구현만 (GPL-3.0) |
| 2022 | [Cui](2022/2022_Cui_ToothAlveolarBone.md) · Nat Commun | 치아 instance + 치조골 | 외부 12개 기관에서 치아 92.5%, 치조골 93.8% | 연구용 코드, 50 스캔 |
| 2022 | [Cipriano](2022/2022_Cipriano_IANLabelPropagation.md) · CVPR | 하치조신경관 | DSC 0.56 → 0.79 | 코드 (라이선스 없음), 가중치·Maxillo 데이터 |
| 2023 | [3D-U-SAM](2023/2023_Zhang_3D-U-SAM.md) · arXiv | 치아 (binary) | 라벨 10개로 DSC 91.04% | 없음 · ⚠ v2·v3 철회 |
| 2024 | [ToothFairy](2024/2024_Bolelli_ToothFairy.md) · IEEE TMI | IAC | 1위 DSC 0.796, HD95 4.49 mm | 코드 MIT, 데이터 ⚠ CC BY-NC-SA (비상업) |
| 2024 | [DentalSegmentator](2024/2024_Dot_DentalSegmentator.md) · J Dent | 상·하악, 상·하 치아, 하악관 | DSC 92.2% (내부), 94.2% (외부) | **가중치 CC BY 4.0**, Slicer 확장 |
| 2024 | [STS 2023](2024/2024_Wang_STSChallenge.md) · arXiv | 치아 (semi-supervised) | 1위 DSC 84.42% (라벨 12개) | 데이터 공개 (라이선스 표기 불일치) |
| 2025 | [ToothFairy2](2025/2025_Bolelli_ToothFairy2.md) · CVPR | 42클래스 악안면 구조 | nnU-Net ResEnc 개선판 DSC 84.99% | 데이터 ⚠ CC BY-NC-SA (비상업) |
| 2025 | [ToothSeg](2025/2025_ToothSeg.md) · IEEE JBHI | 치아 instance + FDI | Panoptic Dice 89.32 | 코드 Apache-2.0, 가중치 |
| 2025 | [STSR 2025](2025/2025_STSRChallenge.md) · arXiv | 치아 + 근관, CBCT-IOS 정합 | Instance DSC 0.6668 | CC BY-NC-ND · ⚠ 보고서 수치 불일치 많음 |
| 2026 | [ToothFairy2 Challenge](2026/2026_Bolelli_ToothFairy2Challenge.md) · MedIA | 42클래스 | 1위 DSC 0.925, IAC HD95 약 1.5 mm | 코드 MIT, 참가팀 가중치 |
| 2026 | [AACNet](2026/2026_AACN_ToothSeg.md) · arXiv | 39클래스 (치아, IAC, 상악동) | DSC 90.17%, HD95 3.63 mm | 코드 Apache-2.0 (가중치 없음) |

> 지표 정의와 테스트셋이 논문마다 달라 수치끼리 직접 비교할 수 없습니다. 각 리뷰의 3장을 참고하세요.

## 대상 구조별로 먼저 볼 논문

| 필요한 것 | 먼저 볼 논문 | 이유 |
| --- | --- | --- |
| 바로 돌려볼 베이스라인 | DentalSegmentator | 가중치·3D Slicer 확장 공개, 다기관 외부 검증 |
| 치아 + 악골 + 좌우 IAC를 한 모델로 | ToothFairy2 → ToothFairy2 Challenge | 공개 42클래스 데이터와 우승 레시피(nnU-Net ResEnc, L/R mirroring 제거) |
| 치아 개별 분리와 FDI 번호 | ToothSeg | 코드·가중치 공개, 번호 순서 self-correction |
| IAC 안전 마진 | ToothFairy, Cipriano, Jaskari | 경계 오차와 관 끝부분(이공 근처) 오차 특성 |
| 라벨이 적을 때 | STS 2023, 3D-U-SAM | semi-supervised와 few-shot의 현재 한계 |

## 공통 시사점

- **nnU-Net 계열이 기준선입니다.** 2024년 이후 챌린지 상위권은 대부분 nnU-Net 변형이었고, 새 구조보다 설정(mirroring, patch 크기, 후처리)의 효과가 컸습니다.
- **좌우 구분이 필요하면 L/R mirroring augmentation을 꺼야 합니다.** 좌우 IAC와 FDI 번호가 뒤섞이는 주원인입니다 (ToothFairy2).
- **IAC는 여전히 가장 어려운 구조입니다.** 최상위 모델도 관 끊김·분기 오류가 있고, HD95만으로는 최악의 5% 경계 오차를 볼 수 없습니다. 로봇의 안전 경계는 모델 출력만으로 정하지 말고 별도 검증을 거쳐야 합니다.
- **라이선스를 먼저 확인해야 합니다.** ToothFairy 계열 데이터는 공식 다운로드 페이지 기준 CC BY-NC-SA(비상업, 논문·챌린지 페이지의 CC BY-SA 표기와 다름)이고 학습한 가중치의 파생물 해당 여부도 따져야 합니다. 그 밖에 CC BY-NC-ND 데이터(STSR), 라이선스가 없는 저장소는 제품에 쓰기 전에 법무 검토가 필요합니다.
