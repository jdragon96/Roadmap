# Novel View Synthesis 논문 리뷰

사진 몇 장에서 새 시점 영상을 만드는 NVS(Novel View Synthesis) 논문 17편을 [PaperReviewTemplate](../PaperReviewTemplate.md)에 따라 분석했습니다. NVS에 맞게 "대상 구조"는 대상 장면으로, "핵심 지표"는 PSNR·SSIM·LPIPS와 학습 시간·렌더링 FPS로 바꿔 적었습니다. 폴더는 **정식 게재 연도** 기준이며, 프리프린트만 있으면 arXiv v1 연도를 따릅니다.

## 흐름 한눈에 보기

```mermaid
flowchart LR
    subgraph OPT["장면별 최적화"]
        NeRF["NeRF 2020"] --> Mip["Mip-NeRF 2021"]
        NeRF --> NGP["Instant-NGP 2022"]
        Mip --> Zip["Zip-NeRF 2023"]
        NGP --> Zip
        NGP --> GS["3DGS 2023"]
        GS --> MipS["Mip-Splatting 2024"]
        GS --> TwoD["2DGS 2024"]
    end
    subgraph FF["Feed-forward"]
        PS["pixelSplat 2024"] --> MVS["MVSplat 2024"]
        MVS --> Any["AnySplat 2025"]
        MVS --> LGTM["LGTM 2026"]
        LVSM["LVSM 2025 geometry-free"]
    end
    subgraph MED["의료·치과"]
        Endo["EndoNeRF 2022"] --> D3["Deform3DGS 2024"]
        DS["DentalSplat 2025"] --> DG["DentalGS 2026"]
    end
    Zip --> CAT["CAT3D 2024 생성형"]
    GS --> PS
    NeRF --> Endo
    GS --> D3
    GS --> DS
```

## 연도별 목록

| 연도 | 논문 | 분류 | 핵심 결과 | 코드 라이선스 |
| --- | --- | --- | --- | --- |
| 2020 | [NeRF](2020/2020_Mildenhall_NeRF.md) · ECCV | 장면별 최적화 | Blender PSNR 31.01, 학습 1–2일 | MIT |
| 2021 | [Mip-NeRF](2021/2021_Barron_MipNeRF.md) · ICCV | Anti-aliasing | Multiscale 오차 60% 감소 | Apache-2.0 |
| 2022 | [Instant-NGP](2022/2022_Muller_InstantNGP.md) · SIGGRAPH | 해시 인코딩 | 5분 학습으로 PSNR 33.18 | ⚠ NVIDIA 연구용 |
| 2022 | [EndoNeRF](2022/2022_Wang_EndoNeRF.md) · MICCAI | 수술 내시경, 변형 | PSNR 29.83 | 라이선스 없음 |
| 2023 | [Zip-NeRF](2023/2023_Barron_ZipNeRF.md) · ICCV | Grid + anti-aliasing | Mip-NeRF 360 PSNR 28.54, 학습 24배 단축 | Apache-2.0 |
| 2023 | [3DGS](2023/2023_Kerbl_3DGS.md) · SIGGRAPH | Gaussian splatting | PSNR 27.21, **134 FPS** | ⚠ Inria 비상업 |
| 2024 | [Mip-Splatting](2024/2024_Yu_MipSplatting.md) · CVPR | 3DGS anti-aliasing | 줌 인 PSNR 27.37 (3DGS 23.25) | ⚠ Inria 비상업 |
| 2024 | [2DGS](2024/2024_Huang_2DGS.md) · SIGGRAPH | 표면 복원 | DTU Chamfer 0.80 (3DGS 1.96) | ⚠ Inria 비상업 |
| 2024 | [CAT3D](2024/2024_Gao_CAT3D.md) · NeurIPS | Multi-view diffusion | 3-view PSNR 16.62 | 미공개 |
| 2024 | [pixelSplat](2024/2024_Charatan_pixelSplat.md) · CVPR | Feed-forward, 2장 | RE10K PSNR 26.09 | MIT |
| 2024 | [MVSplat](2024/2024_Chen_MVSplat.md) · ECCV | Feed-forward, cost volume | RE10K PSNR 26.39, 22 fps | MIT |
| 2024 | [Deform3DGS](2024/2024_Yang_Deform3DGS.md) · MICCAI | 수술 내시경, 변형 | PSNR 37.90, 학습 64초, 339 FPS | ⚠ Inria 비상업 |
| 2025 | [LVSM](2025/2025_Jin_LVSM.md) · ICLR | Geometry-free transformer | RE10K PSNR 29.67 | ⚠ CC BY-NC-SA |
| 2025 | [AnySplat](2025/2025_AnySplat.md) · SIGGRAPH Asia | Pose-free feed-forward | 16-view PSNR 21.85, 0.8 s | MIT (VGGT 가중치 확인 필요) |
| 2025 | [DentalSplat](2025/2025_DentalSplat.md) · CollaborateCom | 구강 사진, pose-free | 6시점 PSNR 28.41 | 미공개 |
| 2026 | [DentalGS](2026/2026_DentalGS.md) · AAAI | 구강 사진 5장 + IOS prior | PSNR 26.20 | 미공개 |
| 2026 | [LGTM](2026/2026_LGTM.md) · ICLR | 4K feed-forward | 4K PSNR 24.49, 175 ms | ⚠ Apple 연구용 가중치 |

> 데이터셋과 평가 프로토콜이 논문마다 달라 PSNR을 서로 직접 비교할 수 없습니다. 각 리뷰의 3장을 참고하세요.

## 목적별로 먼저 볼 논문

| 목적 | 먼저 볼 논문 | 이유 |
| --- | --- | --- |
| 구강 사진 몇 장으로 새 시점 만들기 | DentalGS → DentalSplat | 실제 구강 사진 사용, IOS mesh를 포즈·초기 형상 prior로 활용 |
| 실시간 렌더링 디지털 트윈 | 3DGS → Mip-Splatting | 100 FPS 이상, 근접·원거리 촬영이 섞일 때 aliasing 대응 |
| 정확한 표면을 뽑아 IOS·CBCT와 비교 | 2DGS | 3DGS 대비 표면 오차를 절반 이하로 줄임 |
| 로봇 카메라 2~수 장에서 즉시 복원 | MVSplat → AnySplat | 장면별 최적화 없이 1초 이내, AnySplat은 포즈도 필요 없음 |
| 움직이는 조직, 도구 가림 | Deform3DGS, EndoNeRF | 변형 모델과 도구 마스크 처리 |
| VLA 관측 영상 증강 | LVSM, MVSplat | 빠른 새 시점 생성 (LVSM은 3D를 출력하지 않음) |

## 공통 시사점

- **라이선스를 가장 먼저 확인해야 합니다.** 3DGS 계열 공식 코드(3DGS, Mip-Splatting, 2DGS, Deform3DGS)는 모두 Inria 비상업 라이선스입니다. 제품에 쓰려면 Apache-2.0인 [`gsplat`](https://github.com/nerfstudio-project/gsplat)으로 재구현하고 법무 검토를 받는 것이 현실적입니다. LVSM, LGTM 가중치와 DUSt3R도 비상업용입니다.
- **로봇이라는 점이 장점입니다.** 구강 내부는 텍스처가 적고 젖어 있어 COLMAP 포즈 추정이 실패하기 쉬운데, 로봇 기구학으로 카메라 포즈를 직접 얻을 수 있습니다.
- **구강 장면은 일반 벤치마크와 다릅니다.** 타액에 의한 반사, 카메라와 함께 움직이는 조명, 환자 움직임, 도구 가림은 대부분의 방법이 가정하는 "정적 장면, 고정 조명"을 깨뜨립니다. 실내·부동산 영상으로 학습한 feed-forward 모델은 구강 데이터로 파인튜닝해야 합니다.
- **기하 오차를 mm로 재야 합니다.** 리뷰한 의료·치과 논문 중 기하 오차를 mm로 보고한 곳은 없습니다. 우리는 IOS·CBCT를 기준 형상으로 쓸 수 있으므로, 복원 결과를 정합해 mm 단위로 평가하는 것이 차별점이 됩니다.
- **생성형 방법은 지어낼 수 있습니다.** CAT3D 같은 diffusion 기반 방법은 보이지 않는 부분을 그럴듯하게 만들어 냅니다. 시각화에는 쓸 수 있지만, 진단이나 로봇 경로 계획에 쓰는 형상에는 쓰면 안 됩니다.
