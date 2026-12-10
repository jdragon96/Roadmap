# NVS 용어집

모든 장에 나오는 용어를 모았습니다. 영문으로 시작하는 용어를 먼저, 한글 용어를 가나다순으로 정렬했습니다. 같은 용어가 여러 장에 나오면 모두 링크했습니다.

| 용어 | 정의 | 나오는 장 |
| --- | --- | --- |
| 2D Gaussian Splatting (2DGS) | 납작한 2D Gaussian 원판으로 장면을 표현해 정확한 표면과 법선을 얻는 방법 (SIGGRAPH 2024) | [9장](09_GSVariants.md) |
| 2D Mip filter | 화면 2D 공분산에 픽셀 크기 분산을 더하고 불투명도를 행렬식 비로 줄여 총량을 보존하는 필터 | [9장](09_GSVariants.md) |
| 3D cache (3D cache) | GEN3C가 쓰는 깊이 기반 점군. 새 카메라에서 렌더링해 생성의 조건으로 써서 보인 부분을 3D로 고정 | [13장](13_Trends2026.md) |
| 3D Gaussian | 중심 `mu_k`, 공분산 `Sigma_k`, 불투명도, 색 계수를 가진 타원체 모양의 흐릿한 덩어리. 3DGS의 기본 단위 | [3장](03_3DRepresentations.md) |
| 3D Gaussian Splatting (3DGS) | 장면을 이방성 3D Gaussian 집합으로 표현하고 화면에 투영해 깊이순 alpha 블렌딩으로 렌더링하는 명시적 방법 | [8장](08_3DGS.md) |
| 3D smoothing filter | 학습 카메라의 최대 샘플링 비율로 Gaussian 3D 공분산에 최소 분산을 더해 너무 가는 Gaussian을 막는 필터 | [9장](09_GSVariants.md) |
| 3D 기하 foundation model (3D geometry foundation model) | 대규모 데이터로 사전학습해 여러 장의 사진에서 카메라·깊이·점군을 한 번의 추론으로 예측하는 범용 모델 (VGGT, π³, MapAnything 등) | [13장](13_Trends2026.md) |
| 3D 표현 (3D representation) | 공간의 각 위치에 대한 정보(표면, 거리, 밀도, 색)를 컴퓨터에 저장하는 방식 | [3장](03_3DRepresentations.md) |
| 3DGRT (3D Gaussian Ray Tracing) | BVH와 GPU ray tracing 하드웨어로 Gaussian을 광선 추적해 반사·굴절 같은 2차 광선을 지원하는 방법 (SIGGRAPH Asia 2024) | [9장](09_GSVariants.md) |
| 3DGUT | EWA의 1차 근사 대신 unscented transform으로 투영해 어안·rolling shutter 카메라를 지원하는 Gaussian 렌더링 (2025, CVPR) | [9장](09_GSVariants.md) |
| 4D Gaussian (4D Gaussian) | 시간 축까지 포함해 움직이는 장면을 표현하는 Gaussian. 4DGT는 단안 영상에서 이를 한 번에 예측 | [13장](13_Trends2026.md) |
| 4D Gaussian / deformable Gaussian | 시간에 따라 위치·회전·스케일이 변하는 Gaussian 표현의 총칭 | [12장](12_DynamicAndMedical.md) |
| accuracy (기하) | 복원 점에서 기준 형상까지의 평균 최근접 거리. 엉뚱한 점이 있으면 커짐 | [6장](06_Metrics.md) |
| anchor 기반 Gaussian (anchor-based Gaussians) | 격자 위 anchor에 feature를 두고 작은 MLP가 주변 Gaussian을 생성하는 구조 (Scaffold-GS, HAC) | [9장](09_GSVariants.md) |
| Attention | 각 token이 다른 token과의 유사도로 가중 평균을 내어 정보를 가져오는 연산 | [10장](10_FeedForward.md) |
| Beer–Lambert 법칙 (Beer–Lambert law) | 매질을 지나는 빛이 밀도와 거리에 대해 지수적으로 줄어든다는 법칙 | [4장](04_VolumeRendering.md) |
| BVH (bounding volume hierarchy) | 물체들을 감싸는 상자를 계층으로 묶어 광선 교차 검사를 빠르게 하는 자료 구조 | [9장](09_GSVariants.md) |
| camera-to-world (c2w) | 카메라 좌표를 월드 좌표로 옮기는 변환. 마지막 열이 카메라 위치. w2c의 역행렬 | [1장](01_Camera.md) |
| Canonical 공간 (canonical space) | 동적 장면의 기준 형상 하나를 담는 공간. 시각별 형상은 여기에 변형을 더해 얻음 | [12장](12_DynamicAndMedical.md) |
| Chamfer distance (CD) | 두 점 집합 사이 양방향 최근접 거리의 평균. 정의(제곱 여부, 합/평균)가 논문마다 다름 | [6장](06_Metrics.md) |
| Chamfer 거리 (Chamfer distance, CD) | 두 점군(표면) 사이 최근접 거리의 평균. 낮을수록 형상이 정확 | [9장](09_GSVariants.md), [14장](14_HandsOn.md) |
| clone / split / prune | 작은 Gaussian 복제 / 큰 Gaussian 분할 / 투명한 Gaussian 삭제 | [8장](08_3DGS.md) |
| Co-located light | 카메라와 같은 위치에 붙어 함께 움직이는 광원 (구강 카메라 조명) | [12장](12_DynamicAndMedical.md) |
| COLMAP | 널리 쓰이는 incremental SfM·MVS 소프트웨어 (Schönberger & Frahm, CVPR 2016) | [2장](02_CameraPose.md) |
| completeness (기하) | 기준 형상에서 복원 점까지의 평균 최근접 거리. 빠진 부분이 있으면 커짐 | [6장](06_Metrics.md) |
| Cost volume | 모든 픽셀 × 모든 깊이 후보의 매칭 비용(또는 유사도)을 쌓은 H × W × D 배열 | [10장](10_FeedForward.md) |
| depth distortion 손실 | 한 광선 위 요소들의 깊이가 흩어져 있으면 벌을 줘 한 표면으로 모으는 정규화 | [9장](09_GSVariants.md) |
| Diffusion 모델 (diffusion model) | 이미지에 잡음을 단계적으로 섞는 과정을 거꾸로 학습해, 잡음에서 시작해 이미지를 생성하는 모델 | [11장](11_Generative.md) |
| dilation (3DGS) | 3DGS가 화면 2D 공분산에 고정 분산 0.3을 더하는 연산. 줌 아웃 시 번짐·밝아짐의 원인 | [9장](09_GSVariants.md) |
| downweighting (Zip-NeRF) | 샘플 가우시안이 격자 칸보다 클 때 그 레벨 feature를 erf 함수로 줄이는 방법 | [7장](07_FastAndAntiAliased.md) |
| DUSt3R, VGGT | 사진 여러 장에서 포즈·깊이·점군을 신경망 한 번 계산으로 예측하는 학습 모델 (CVPR 2024, CVPR 2025) | [2장](02_CameraPose.md) |
| DVGO (Direct Voxel Grid Optimization) | 밀도 격자와 feature 격자, 얕은 MLP로 NeRF를 빠르게 학습한 방법 (CVPR 2022) | [7장](07_FastAndAntiAliased.md) |
| Epipolar transformer | 한 사진의 픽셀 특징을 다른 사진의 epipolar line 위 샘플들과 attention으로 비교해 대응점과 깊이를 찾는 구조 (pixelSplat) | [10장](10_FeedForward.md) |
| erosion | 줌 인 시 지나치게 얇은 Gaussian 때문에 구조가 가늘어지거나 끊기는 아티팩트 | [9장](09_GSVariants.md) |
| EWA 스플래팅 (Elliptical Weighted Average splatting) | 투영을 Gaussian 중심에서 1차 근사해 3D 공분산을 2D 공분산 J R Σ Rᵀ Jᵀ로 바꾸는 방법 | [8장](08_3DGS.md) |
| F-score (기하) | 거리 임계값 tau 안에 드는 점 비율로 만든 정밀도·재현율의 조화평균 | [6장](06_Metrics.md) |
| Feed-forward 복원 (feed-forward / generalizable reconstruction) | 미리 학습한 신경망이 사진 몇 장에서 한 번의 계산으로 3D 표현이나 새 시점 영상을 내는 방식 | [0장](00_Overview.md), [10장](10_FeedForward.md) |
| floater | 시점 간 불일치를 설명하려고 빈 공간에 생기는 반투명한 가짜 밀도 덩어리 | [5장](05_NeRF.md), [8장](08_3DGS.md) |
| Forward noising | 깨끗한 이미지에 정해진 스케줄로 Gaussian 잡음을 섞는 과정, `x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) epsilon` | [11장](11_Generative.md) |
| FPS (frames per second) | 초당 렌더링 프레임 수. 렌더링 속도 지표 | [6장](06_Metrics.md) |
| frustum culling | 카메라 시야 밖에 있는 요소를 렌더링 전에 버리는 과정 | [8장](08_3DGS.md) |
| Geometry-free NVS | 3D 표현이나 3D 구조 없이 Transformer가 목표 시점 이미지를 직접 출력하는 방법 (LVSM) | [11장](11_Generative.md) |
| GOF (Gaussian Opacity Fields) | Gaussian이 만드는 불투명도 장의 등위면에서 mesh를 뽑는 방법 (SIGGRAPH Asia 2024) | [9장](09_GSVariants.md) |
| gsplat | nerfstudio 팀의 Apache-2.0 Gaussian splatting CUDA 래스터화 라이브러리 | [8장](08_3DGS.md) |
| Hallucination | 관측에 근거하지 않은 내용을 그럴듯하게 만들어 내는 현상 | [11장](11_Generative.md) |
| Hand-eye calibration | 로봇 손끝과 거기에 붙은 카메라 사이의 고정 변환 `T_ee_cam`을 구하는 보정. `AX = XB` 형태 | [2장](02_CameraPose.md) |
| ICP (Iterative Closest Point) | 최근접점 대응과 강체 변환 추정을 반복해 두 점군을 정합하는 방법 | [12장](12_DynamicAndMedical.md), [14장](14_HandsOn.md) |
| IOS prior | 환자의 구강 스캔(IOS) 형상을 포즈 추정·초기 형상의 사전 정보로 쓰는 것 (DentalGS) | [12장](12_DynamicAndMedical.md) |
| Kabsch 알고리즘 (Kabsch algorithm) | 대응점이 주어졌을 때 제곱 거리 합을 최소로 하는 회전·이동을 SVD로 한 번에 구하는 방법 | [14장](14_HandsOn.md) |
| KHR_gaussian_splatting (glTF extension) | glTF 2.0에 Gaussian 위치·회전·스케일·불투명도·SH를 속성으로 담는 Khronos 확장 | [9장](09_GSVariants.md), [13장](13_Trends2026.md) |
| Light field | 공간을 지나는 광선마다 색을 저장한 표현. 1990년대 3D 모델 없는 렌더링의 바탕 | [0장](00_Overview.md) |
| LPIPS (Learned Perceptual Image Patch Similarity) | 사전학습 신경망 특징의 차이로 잰 지각적 거리. 낮을수록 좋음 | [6장](06_Metrics.md) |
| Marching cubes | 격자 위 함수 값에서 특정 값(예: SDF 0)인 곳을 이어 삼각형 mesh를 뽑는 알고리즘 | [3장](03_3DRepresentations.md) |
| Mesh (다각형 메시) | 꼭짓점 좌표와 꼭짓점을 잇는 삼각형 목록으로 표면을 나타내는 표현. IOS 출력 형식 | [3장](03_3DRepresentations.md) |
| Mip-Splatting | 3D smoothing filter와 2D Mip filter로 3DGS의 줌 인·아웃 아티팩트를 고친 방법 (CVPR 2024) | [9장](09_GSVariants.md) |
| MSE (mean squared error) | 픽셀 값 차이의 제곱 평균 | [6장](06_Metrics.md) |
| Multi-view diffusion | 여러 시점 이미지를 시점 간 attention으로 한꺼번에 생성해 서로 일관되게 만드는 diffusion 모델 (CAT3D) | [11장](11_Generative.md) |
| multisampling (Zip-NeRF) | 원뿔대 하나를 평균·분산이 같은 6개 점으로 대신해 격자를 조회하고 평균하는 방법 | [7장](07_FastAndAntiAliased.md) |
| NeRF (Neural Radiance Field) | 위치와 방향을 받아 밀도와 색을 내는 MLP로 장면을 표현하고 볼륨 렌더링으로 학습하는 방법 | [5장](05_NeRF.md) |
| normal consistency 손실 | 원판 법선이 렌더된 depth 기울기 법선과 같아지게 하는 정규화 | [9장](09_GSVariants.md) |
| Nyquist 한계 (Nyquist limit) | 간격 Δ로 샘플링하면 주기 2Δ보다 짧은 변화는 담을 수 없다는 표본화 이론의 한계 | [7장](07_FastAndAntiAliased.md) |
| Occupancy | 위치가 물체 안이면 1, 밖이면 0(또는 확률)을 내는 함수 | [3장](03_3DRepresentations.md) |
| occupancy grid | 공간 칸마다 "밀도가 있는가"를 비트로 기록해 빈 공간 건너뛰기에 쓰는 격자 (Instant-NGP는 128³) | [7장](07_FastAndAntiAliased.md) |
| OpenCV 관례 (OpenCV convention) | 카메라 x 오른쪽, y 아래, z 앞. COLMAP과 이 과정의 기본 | [1장](01_Camera.md) |
| OpenGL 관례 (OpenGL/Blender convention) | 카메라 x 오른쪽, y 위, z 뒤 (카메라는 -z를 봄). NeRF Blender 데이터, nerfstudio | [1장](01_Camera.md) |
| Plane sweep | 기준 카메라 앞에 깊이 후보 평면을 세우고 각 깊이에서 다른 사진으로 재투영해 유사도를 비교하는 깊이 추정 방법 | [10장](10_FeedForward.md) |
| Plenoxels | 신경망 없이 희소 복셀에 밀도와 SH 계수를 저장해 최적화한 방법 (CVPR 2022) | [7장](07_FastAndAntiAliased.md) |
| Plücker 광선 좌표 (Plücker ray coordinates) | 광선을 방향 `d`와 moment `m = o × d`의 6개 숫자로 나타낸 표현. 광선 위 원점 선택과 무관 | [11장](11_Generative.md) |
| PnP (Perspective-n-Point) | 알려진 3D 점과 대응 픽셀로 카메라의 `R, t`를 구하는 문제 | [2장](02_CameraPose.md) |
| Pointmap | 이미지의 각 픽셀에 대응하는 3D 좌표를 담은 H × W × 3 배열 (DUSt3R, VGGT의 출력) | [10장](10_FeedForward.md) |
| popping | 시점이 바뀔 때 정렬 순서가 바뀌어 Gaussian이 갑자기 나타나거나 사라지는 아티팩트 | [8장](08_3DGS.md) |
| prefiltering | 샘플링 전에 픽셀 크기에 맞춰 신호를 미리 평균(저역통과)해 aliasing을 막는 방법 | [7장](07_FastAndAntiAliased.md) |
| pruning | 렌더링 기여도가 작은 Gaussian을 지워 개수를 줄이는 압축 기법 | [9장](09_GSVariants.md) |
| PSNR (peak signal-to-noise ratio) | `10·log10(MAX^2 / MSE)`. dB 단위, 높을수록 좋음 | [6장](06_Metrics.md) |
| Radiance field | 위치와 보는 방향을 받아 밀도 `sigma`와 색 `c`를 내는 함수 | [3장](03_3DRepresentations.md) |
| radix sort | 키의 자릿수별로 정렬하는 알고리즘. 3DGS는 GPU에서 (타일 번호, 깊이) 키를 한 번에 정렬 | [8장](08_3DGS.md) |
| RANSAC (Random Sample Consensus) | 무작위 표본으로 모델을 반복 추정해 가장 많은 데이터가 동의하는 모델을 고르고 이상치를 버리는 방법 | [2장](02_CameraPose.md) |
| ray-splat 교차 (ray-splat intersection) | 픽셀 광선과 원판 평면의 정확한 교점을 구해 원판 좌표에서 Gaussian을 평가하는 방법 | [9장](09_GSVariants.md) |
| Raymap | 이미지의 픽셀마다 광선 정보(예: Plücker 6채널)를 담은 지도. 카메라 조건으로 쓰임 | [11장](11_Generative.md) |
| real-to-sim (real-to-sim) | 실제 환경을 촬영해 시뮬레이터 안에 같은 환경을 복원하고 로봇 정책을 평가·학습하는 방식 | [13장](13_Trends2026.md) |
| RMSE (root mean square error) | 오차 제곱 평균의 제곱근. 큰 오차에 민감한 요약 값 | [12장](12_DynamicAndMedical.md) |
| rolling shutter | 센서가 줄마다 다른 시각에 노출되는 방식. 움직이는 카메라에서 줄마다 포즈가 다름 | [9장](09_GSVariants.md) |
| SH 증류 (SH distillation) | 높은 degree SH 모델의 렌더 결과를 낮은 degree 모델이 따라 하도록 학습해 색 계수를 줄이는 기법 | [9장](09_GSVariants.md) |
| SIFT (Scale-Invariant Feature Transform) | 크기·회전 변화에 강한 특징점 검출과 128차원 기술자 (Lowe 2004) | [2장](02_CameraPose.md) |
| Soft-argmin | 비용에 softmax 가중치를 주어 깊이 후보의 가중 평균으로 깊이를 구하는 미분 가능한 선택 방법 | [10장](10_FeedForward.md) |
| splatfacto | nerfstudio의 3DGS 학습 방법. 내부에서 gsplat 사용 | [9장](09_GSVariants.md) |
| SPZ (.spz) | Niantic이 공개한 Gaussian splat 압축 파일 형식 (MIT). .ply보다 약 10배 작다고 밝힘 | [9장](09_GSVariants.md) |
| SSIM (structural similarity) | 창 안의 밝기·대비·구조 유사도를 곱한 지표. 높을수록 좋음 | [6장](06_Metrics.md) |
| Structure-from-Motion (SfM) | 사진만으로 카메라 포즈와 3D 점을 함께 구하는 방법. 배율은 정해지지 않음 | [2장](02_CameraPose.md) |
| SuGaR | Gaussian을 표면에 붙도록 정규화하고 Poisson 재구성으로 mesh를 만드는 방법 (CVPR 2024) | [9장](09_GSVariants.md) |
| supersampling | 픽셀당 광선을 여러 개 쏘아 평균해 aliasing을 줄이는 방법. 비용이 광선 수에 비례 | [7장](07_FastAndAntiAliased.md) |
| surfel | 위치·법선·크기를 가진 작은 표면 원판 요소 | [9장](09_GSVariants.md) |
| test-time training (TTT) | 추론 중에도 작은 기억 모듈을 경사 하강 몇 단계로 갱신하는 방법. 긴 입력을 선형 비용으로 처리 | [13장](13_Trends2026.md) |
| Transformer | attention 층을 여러 개 쌓은 신경망 구조 | [10장](10_FeedForward.md) |
| TSDF 융합 (TSDF fusion) | 여러 시점의 깊이 지도를 잘린 SDF(truncated SDF) 격자에 누적해 표면을 만드는 방법 | [3장](03_3DRepresentations.md), [9장](09_GSVariants.md) |
| unscented transform (UT) | 분포를 시그마 점 몇 개로 대표해 비선형 함수에 통과시킨 뒤 평균·공분산을 다시 맞추는 근사 | [9장](09_GSVariants.md), [13장](13_Trends2026.md) |
| Voxel (volume element) | 공간을 정육면체 칸으로 나눈 3D 격자의 한 칸. CBCT 저장 형식 | [3장](03_3DRepresentations.md) |
| world model (world model) | 행동이나 카메라 입력에 따라 다음 장면을 계속 생성하는 생성 모델 | [11장](11_Generative.md), [13장](13_Trends2026.md) |
| world-to-camera (w2c) | 월드 좌표를 카메라 좌표로 옮기는 변환 `[R｜t]`. 카메라 위치는 `-R^T t` | [1장](01_Camera.md) |
| z-aliasing | 카메라가 광축 방향으로 움직일 때 얇은 물체가 깜빡이며 사라지는 거리 방향 aliasing | [7장](07_FastAndAntiAliased.md) |
| 가려짐 (occlusion) | 앞의 물체가 뒤의 물체를 가려 일부 시점에서 보이지 않는 현상 | [0장](00_Overview.md) |
| 가중치 (weight, w_i) | 빛이 i번째 구간에서 끝날 확률 `T_i·alpha_i`. 색·깊이 평균에 쓰임 | [4장](04_VolumeRendering.md) |
| 겹침 비율 (overlap, rho) | 이웃한 두 사진이 공유하는 화면 비율. 특징점 매칭과 삼각측량에 필요 | [14장](14_HandsOn.md) |
| 계층적 샘플링 (hierarchical sampling) | coarse 렌더링의 가중치를 확률분포로 써서 fine 샘플을 표면 근처에 더 뽑는 방법 | [5장](05_NeRF.md) |
| 광도 손실 (photometric loss) | 렌더링한 픽셀 색과 실제 사진 픽셀 색의 차이(주로 제곱 오차)로 정의한 손실 | [5장](05_NeRF.md) |
| 광선 (ray) | 원점 `o`와 단위 방향 `d`로 정한 반직선 `r(t) = o + t·d` | [1장](01_Camera.md) |
| 광학 두께 (optical depth) | 밀도를 광선을 따라 적분한 값. 투과율은 exp(-광학 두께) | [4장](04_VolumeRendering.md) |
| 교차 편광 (cross-polarization) | 조명과 렌즈 앞 편광 필터를 서로 수직으로 두어 정반사를 걸러 내는 촬영 기법 | [14장](14_HandsOn.md) |
| 구간 길이 (delta_i) | i번째 샘플에서 다음 샘플까지의 거리 `t_(i+1) - t_i` | [4장](04_VolumeRendering.md) |
| 구면 조화 함수 (spherical harmonics, SH) | 구 위의 함수를 나타내는 기저. 3DGS는 degree 0~3(16개)으로 시선 방향에 따른 색을 표현 | [8장](08_3DGS.md) |
| 기대 깊이 (expected depth) | 가중치로 샘플 깊이를 평균한 값 `sum w_i·t_i` | [4장](04_VolumeRendering.md) |
| 기본 행렬 (essential matrix, E) | 정규화 좌표에서 두 카메라의 상대 포즈를 담은 3×3 행렬 `E = [t]x R`. 픽셀 좌표판은 fundamental matrix F | [2장](02_CameraPose.md) |
| 깊이 (depth) | 카메라 z축 방향으로 잰 점까지의 거리. 광선을 따라 잰 거리와 다름 | [1장](01_Camera.md) |
| 깊이 오차 (depth error) | 렌더링 깊이와 기준 깊이의 픽셀별 차이 평균 (mm 등) | [6장](06_Metrics.md) |
| 내부 파라미터 (intrinsics, K) | 초점 거리 `f_x, f_y`와 주점 `c_x, c_y`로 카메라 좌표를 픽셀로 바꾸는 3×3 행렬 | [1장](01_Camera.md) |
| 노출·초점 고정 (AE/AF lock) | 촬영 중 자동 노출·자동 초점·자동 화이트밸런스가 바뀌지 않게 잠그는 설정 | [14장](14_HandsOn.md) |
| 누적 불투명도 (accumulated opacity, accumulation) | 가중치의 합 `1 - T_(N+1)`. 광선이 장면 안에서 막힐 확률 | [4장](04_VolumeRendering.md) |
| 다시점 일관성 (multi-view consistency) | 여러 시점에서 같은 3D 형상이 보이도록 하는 성질. NeRF는 밀도를 위치에만 의존하게 해 강제 | [5장](05_NeRF.md) |
| 다해상도 해시 인코딩 (multiresolution hash encoding) | 좌표를 여러 해상도 격자에 놓고 꼭짓점을 해시 테이블의 학습 가능한 feature로 바꿔 보간·연결하는 입력 인코딩 (Instant-NGP) | [7장](07_FastAndAntiAliased.md) |
| 대응점 (correspondence) | 두 사진에서 같은 3D 점이 찍힌 픽셀 쌍 | [2장](02_CameraPose.md) |
| 도구 마스크 (tool mask) | 수술 도구 등 장면에 속하지 않는 물체 픽셀을 표시해 학습에서 제외하는 마스크 | [12장](12_DynamicAndMedical.md) |
| 도메인 차이 (domain gap) | 학습 데이터와 실제 사용 데이터의 분포 차이로 성능이 떨어지는 현상 | [10장](10_FeedForward.md) |
| 동적 장면 (dynamic scene) | 촬영 중 형상이나 외관이 시간에 따라 변하는 장면 | [12장](12_DynamicAndMedical.md) |
| 동차 좌표 (homogeneous coordinates) | 좌표에 값 하나를 더 붙여 쓰고, 0이 아닌 배수를 같은 점으로 보는 표기. 이동과 투영을 행렬 곱으로 씀 | [1장](01_Camera.md) |
| 디지털 트윈 (digital twin) | 실제 대상(구강)을 3D로 복원해 컴퓨터 안에서 원하는 시점으로 볼 수 있게 만든 복제본 | [0장](00_Overview.md) |
| 렌더링 (rendering) | 3D 장면 표현을 정해진 카메라에서 본 2D 영상으로 바꾸는 계산 | [0장](00_Overview.md) |
| 렌즈 왜곡 (lens distortion) | 실제 렌즈가 핀홀 모델에서 벗어나 직선이 휘어 보이는 현상. 방사 왜곡 `k_1, k_2, k_3`, 접선 왜곡 `p_1, p_2` | [1장](01_Camera.md) |
| 마할라노비스 거리 (Mahalanobis distance) | 공분산으로 정규화한 거리 sqrt(dᵀΣ⁻¹d). "표준편차 몇 배 떨어졌는가" | [8장](08_3DGS.md) |
| 명시적 격자 (explicit grid) | 밀도·색·feature를 신경망 대신 격자 꼭짓점에 직접 저장하는 표현 (Plenoxels, DVGO) | [7장](07_FastAndAntiAliased.md) |
| 명시적 표현 (explicit representation) | 위치별 값을 직접 저장하는 표현 (점군, mesh, voxel, 3D Gaussian) | [3장](03_3DRepresentations.md) |
| 모션 블러 (motion blur, beta) | 노출 동안 카메라가 움직여 생기는 번짐. 픽셀 단위로 `s tau f_x / z` | [14장](14_HandsOn.md) |
| 모아레 (moiré) | 촘촘한 반복 무늬를 성기게 샘플링할 때 생기는 가짜 물결무늬 | [7장](07_FastAndAntiAliased.md) |
| 밀도 (density, sigma) | 단위 길이당 빛이 막힐 비율. 0 이상, 단위 1/길이 | [4장](04_VolumeRendering.md) |
| 반사광 (specular highlight) | 매끈하거나 젖은 표면에서 거울처럼 반사된 밝은 점. 시점과 조명에 따라 표면 위 위치가 바뀜 | [12장](12_DynamicAndMedical.md) |
| 방출–흡수 모델 (emission–absorption model) | 산란을 무시하고 빛의 흡수와 방출만 다루는 볼륨 렌더링 모델. NeRF 계열이 사용 | [4장](04_VolumeRendering.md) |
| 배율 모호성 (scale ambiguity) | 사진만으로는 장면의 실제 크기를 알 수 없어 SfM 결과가 임의 배율로만 정해지는 성질 | [2장](02_CameraPose.md) |
| 번들 조정 (bundle adjustment, BA) | 모든 카메라와 3D 점을 함께 조정해 재투영 오차 제곱합을 최소화하는 최적화 | [2장](02_CameraPose.md) |
| 벡터 양자화 (vector quantization) | 비슷한 벡터를 코드북의 대표 벡터로 묶고 번호만 저장하는 압축 | [9장](09_GSVariants.md) |
| 변형장 (deformation field) | 시각 t에서 각 점이 canonical 위치에서 얼마나 움직였는지 주는 함수 | [12장](12_DynamicAndMedical.md) |
| 볼륨 렌더링 (volume rendering) | 광선 위 각 지점의 밀도와 색을 투과율로 가중 합해 픽셀 색을 구하는 방법 | [4장](04_VolumeRendering.md) |
| 부호 있는 거리 함수 (signed distance function, SDF) | 가장 가까운 표면까지의 거리를 안쪽 음수, 밖 양수로 내는 함수. 표면은 0인 곳 | [3장](03_3DRepresentations.md) |
| 불투명도 (opacity, alpha) | 한 구간이 빛을 막는 비율. `alpha_i = 1 - exp(-sigma_i·delta_i)` | [4장](04_VolumeRendering.md) |
| 빈 공간 건너뛰기 (empty space skipping) | 밀도가 없는 영역의 샘플에서 MLP 호출을 생략해 렌더링을 빠르게 하는 기법 | [7장](07_FastAndAntiAliased.md) |
| 삼각측량 (triangulation) | 두 장 이상의 사진에서 같은 점으로 향하는 광선의 교점으로 3D 점을 구하는 계산 | [2장](02_CameraPose.md) |
| 삼선형 보간 (trilinear interpolation) | voxel 사이 위치의 값을 이웃 8칸 값의 가중 평균으로 구하는 방법 | [3장](03_3DRepresentations.md), [7장](07_FastAndAntiAliased.md) |
| 상각 비용 (amortization) | 큰 학습 비용을 많은 장면에 나눠 갚는 관점. 장면 수가 손익분기점을 넘어야 feed-forward가 이득 | [13장](13_Trends2026.md) |
| 새 시점 합성 (Novel View Synthesis, NVS) | 영상 여러 장과 카메라 정보로 찍지 않은 카메라 위치에서 본 영상을 만드는 문제 | [0장](00_Overview.md) |
| 샘플링 비율 (sampling rate) | 카메라가 장면 길이당 찍는 픽셀 수. 초점 거리 / 깊이 | [9장](09_GSVariants.md) |
| 생성형 NVS (generative NVS) | diffusion 등 생성 모델로 보이지 않는 시점을 만들어 내는 방식. 내용을 지어낼 수 있음 | [0장](00_Overview.md), [11장](11_Generative.md) |
| 손-눈 보정 (hand-eye calibration) | 로봇 팔 끝과 그 위에 붙은 카메라 사이의 고정 변환을 구하는 보정 | [12장](12_DynamicAndMedical.md) |
| 손익분기 장면 수 (break-even, N_star) | 장면별 최적화와 feed-forward의 총 비용이 같아지는 장면 수, `C_train / (t_opt − t_ff)` | [13장](13_Trends2026.md) |
| 순서 등변성 (permutation equivariance) | 입력 순서를 섞으면 출력도 똑같이 섞일 뿐 각 입력에 대한 답은 변하지 않는 성질. π³은 기준 시점 없이 이 성질을 가짐 | [13장](13_Trends2026.md) |
| 스케일 모호성 (scale ambiguity) | 장면과 카메라 이동을 함께 s배 해도 사진이 같아 사진만으로는 절대 크기를 정할 수 없는 성질 | [10장](10_FeedForward.md) |
| 스트리밍 복원 (streaming / recurrent reconstruction) | 내부 상태를 프레임마다 갱신하며 영상이 들어오는 대로 3D를 누적 복원하는 방식 (CUT3R 등) | [13장](13_Trends2026.md) |
| 스펙트럴 편향 (spectral bias) | 신경망이 느리게 변하는 저주파 함수부터 먼저 배우는 경향 | [5장](05_NeRF.md) |
| 스플래팅 (splatting) | 3D 기본 요소를 화면에 투영해 2D 발자국으로 "뿌려" 그리는 렌더링 방식 | [8장](08_3DGS.md) |
| 시그마 점 (sigma point) | unscented transform에서 분포를 대표하도록 고른 점. n차원이면 2n + 1개 | [9장](09_GSVariants.md), [13장](13_Trends2026.md) |
| 시야각 (field of view, FOV) | 카메라가 볼 수 있는 각도 범위. `fov_x = 2·atan(W / (2·f_x))` | [1장](01_Camera.md) |
| 시차 (parallax, disparity) | 카메라가 움직일 때 점이 영상 위에서 움직이는 양. 평행 이동이면 `f·b/Z` | [0장](00_Overview.md) |
| 신경 방사장 (neural radiance field) | 3D 위치와 시선 방향 → 밀도, 색을 출력하는 신경망 함수 | [5장](05_NeRF.md) |
| 알파 합성 (alpha compositing) | 반투명한 층을 앞에서 뒤로(또는 뒤에서 앞으로) 불투명도에 따라 겹치는 연산 | [4장](04_VolumeRendering.md) |
| 암묵적 표현 (implicit representation) | 위치를 입력받아 값을 계산하는 함수로 저장하는 표현 (SDF, occupancy, NeRF MLP) | [3장](03_3DRepresentations.md) |
| 야코비안 (Jacobian) | 함수의 1차 편미분 행렬. 3DGS에서는 카메라 좌표 → 픽셀 투영의 국소 선형 근사 | [8장](08_3DGS.md) |
| 양의 준정부호 (positive semi-definite, PSD) | 모든 벡터 v에 대해 vᵀΣv ≥ 0인 행렬. 유효한 공분산의 조건 | [8장](08_3DGS.md) |
| 어안 렌즈 (fisheye lens) | 시야가 아주 넓고 왜곡이 큰 렌즈. 핀홀 모델로 표현되지 않음 | [9장](09_GSVariants.md) |
| 에일리어싱 (aliasing) | 샘플 간격보다 빠르게 변하는 신호가 가짜 저주파로 둔갑하는 현상. 계단 현상, 모아레, 지글거림으로 보임 | [7장](07_FastAndAntiAliased.md) |
| 에피폴라 제약 (epipolar constraint) | 대응점이 상대 사진의 에피폴라 선 위에 있어야 한다는 조건 `x2^T E x1 = 0` | [2장](02_CameraPose.md) |
| 엔트로피 부호화 (entropy coding) | 값의 확률을 예측해 자주 나오는 값에 짧은 비트를 주는 무손실 압축 | [9장](09_GSVariants.md) |
| 역변환 샘플링 (inverse transform sampling) | 누적분포(CDF)에 균일 난수를 대응시켜 원하는 분포의 샘플을 뽑는 방법 | [5장](05_NeRF.md) |
| 역투영 (unprojection, back-projection) | 픽셀을 카메라 중심에서 나가는 광선 `(o, d)`로 바꾸는 계산 | [1장](01_Camera.md) |
| 외부 파라미터 (extrinsics, R, t) | 월드 좌표를 카메라 좌표로 옮기는 회전과 이동 (world → camera) | [1장](01_Camera.md) |
| 원뿔 추적 (cone tracing) | 픽셀마다 두께 없는 광선 대신 픽셀 크기만큼 퍼지는 원뿔을 쏘는 방법 (Mip-NeRF) | [7장](07_FastAndAntiAliased.md) |
| 원뿔대 (conical frustum) | 원뿔을 광선 방향 구간으로 자른 조각. Mip-NeRF는 이를 가우시안으로 근사 | [7장](07_FastAndAntiAliased.md) |
| 위치 인코딩 (positional encoding, gamma) | 좌표를 여러 주파수의 sin, cos 값으로 바꿔 MLP가 고주파 디테일을 배우게 하는 고정 함수 | [5장](05_NeRF.md) |
| 유사 변환 정합 (Sim(3), Umeyama) | 회전·이동에 스케일까지 함께 추정하는 정합. 스케일이 임의인 COLMAP 결과를 mm 기준에 맞출 때 씀 | [14장](14_HandsOn.md) |
| 이방성 Gaussian (anisotropic Gaussian) | 방향마다 퍼진 정도가 달라 타원체 모양이 되는 Gaussian | [8장](08_3DGS.md) |
| 이중선형 보간 (bilinear interpolation) | 2D 격자 칸의 네 꼭짓점 값을 위치에 따른 가중 평균으로 섞어 칸 안의 값을 구하는 방법 | [7장](07_FastAndAntiAliased.md) |
| 자기 증류 (self-distillation) | 같은 모델의 한 출력(예: 비디오 RGB)을 교사로 삼아 다른 출력(예: 3DGS 디코더)을 학습시키는 방법 (Lyra) | [13장](13_Trends2026.md) |
| 장면별 최적화 (per-scene optimization) | 장면 하나의 사진만으로 3D 표현을 처음부터 맞추는 NVS 방식 (NeRF, 3DGS) | [0장](00_Overview.md), [5장](05_NeRF.md), [10장](10_FeedForward.md) |
| 재투영 오차 (reprojection error) | 추정한 3D 점을 추정한 카메라로 투영한 픽셀과 관측 픽셀 사이의 거리 | [2장](02_CameraPose.md) |
| 적응적 밀도 제어 (adaptive density control) | 학습 중 gradient와 불투명도를 보고 Gaussian을 복제·분할·삭제해 개수를 조절하는 과정 | [8장](08_3DGS.md) |
| 절대 궤적 오차 (absolute trajectory error, ATE) | 정합 후 대응하는 카메라 중심 사이 거리의 평균. 포즈 정확도를 mm로 비교 | [14장](14_HandsOn.md) |
| 점군 (point cloud) | 3D 점 좌표(와 색, 법선)의 목록 | [3장](03_3DRepresentations.md) |
| 정기구학 (forward kinematics) | 로봇 관절 값으로 손끝(end-effector)의 포즈를 계산하는 것 | [2장](02_CameraPose.md) |
| 정합 (registration, ICP) | 두 형상을 같은 좌표계로 맞추는 과정. ICP는 최근접 점 거리를 반복 최소화하는 대표 방법 | [6장](06_Metrics.md), [12장](12_DynamicAndMedical.md) |
| 조건화 (conditioning) | 생성 모델에 입력 사진, 카메라 광선 같은 추가 정보를 넣어 원하는 결과를 생성하게 하는 것 | [11장](11_Generative.md) |
| 조기 종료 (early ray termination) | 남은 투과율이 충분히 작아지면 뒤쪽 샘플 계산을 멈추는 최적화 | [4장](04_VolumeRendering.md), [7장](07_FastAndAntiAliased.md) |
| 주점 (principal point) | 광축이 영상면과 만나는 픽셀 위치 `(c_x, c_y)` | [1장](01_Camera.md) |
| 중앙 깊이 (median depth) | 가중치 누적합이 처음 0.5를 넘는 깊이. 반투명 잡음에 강함 | [4장](04_VolumeRendering.md) |
| 촬영 폭 (footprint, F) | 작업 거리 z에서 화면 한 변이 덮는 실제 길이, `2 z tan(phi/2)` | [14장](14_HandsOn.md) |
| 층화 샘플링 (stratified sampling) | 구간을 N칸으로 나누고 칸마다 무작위 위치 하나를 뽑는 샘플링 | [5장](05_NeRF.md) |
| 치아 모형 (typodont) | 치아와 악궁을 본뜬 실습용 모형. 환자 없이 촬영·복원 파이프라인을 검증하는 데 씀 | [14장](14_HandsOn.md) |
| 카메라 보정 (camera calibration) | 체커보드 등을 찍어 내부 파라미터와 왜곡 계수를 구하는 과정 | [1장](01_Camera.md) |
| 카메라 제어 비디오 생성 (camera-controlled video generation) | 카메라 궤적을 조건으로 그 궤적을 따라 찍은 듯한 영상을 생성하는 비디오 diffusion 방식 | [11장](11_Generative.md), [13장](13_Trends2026.md) |
| 카메라 포즈 추정 (camera pose estimation) | 각 사진을 찍은 카메라의 `R, t`(필요하면 `K`)를 구하는 문제 | [2장](02_CameraPose.md) |
| 쿼터니언 (quaternion) | 3D 회전을 숫자 4개로 나타내는 방법. 길이 1로 정규화해 회전 행렬로 바꿈 | [8장](08_3DGS.md) |
| 타일 래스터라이저 (tile-based rasterizer) | 화면을 16×16 타일로 나누고 (타일, 깊이) 키로 한 번 정렬해 타일별로 블렌딩하는 3DGS 렌더러 | [8장](08_3DGS.md) |
| 테스트 시점 (held-out view) | 학습에 쓰지 않고 평가용으로 남겨 둔 사진과 그 포즈 | [6장](06_Metrics.md) |
| 통합 위치 인코딩 (integrated positional encoding, IPE) | 가우시안 영역에 대한 위치 인코딩의 기댓값. 주파수 2^l 성분에 exp(−½·4^l·σ²)를 곱해 고주파를 줄임 | [7장](07_FastAndAntiAliased.md) |
| 투과율 (transmittance, T) | 카메라에서 출발한 광선이 어떤 깊이까지 막히지 않고 살아남을 확률 (0~1) | [4장](04_VolumeRendering.md) |
| 투영 행렬 (projection matrix, P) | `P = K[R｜t]`. 월드 점을 동차 픽셀 좌표로 바꾸는 3×4 행렬 | [1장](01_Camera.md) |
| 특징점과 기술자 (keypoint, descriptor) | 주변과 구별되는 점과, 그 주변 모양을 요약한 숫자 벡터 | [2장](02_CameraPose.md) |
| 평가용 시점 (held-out view) | 학습에 쓰지 않고 새 시점 품질 측정에만 쓰는 사진. gsplat 기본은 8장마다 1장 | [14장](14_HandsOn.md) |
| 포즈 없는 복원 (pose-free reconstruction) | 카메라 내·외부 파라미터 입력 없이 사진만으로 형상(과 포즈)을 예측하는 방식 | [10장](10_FeedForward.md) |
| 픽셀 정렬 Gaussian (pixel-aligned Gaussians) | 입력 사진의 픽셀마다 그 광선 위 예측 깊이에 Gaussian 하나를 두는 방식. 개수 = H × W × 뷰 수 | [10장](10_FeedForward.md) |
| 핀홀 카메라 모델 (pinhole camera model) | 모든 빛이 카메라 중심 한 점을 지난다고 보는 카메라 모델 | [1장](01_Camera.md) |
| 해시 충돌 (hash collision) | 서로 다른 격자 꼭짓점이 해시 테이블의 같은 칸을 공유하는 현상 | [7장](07_FastAndAntiAliased.md) |
| 핸드-아이 보정 (hand-eye calibration) | 로봇 끝단과 카메라 사이의 고정 변환 `T_ee_cam`을 구하는 보정 | [14장](14_HandsOn.md) |
