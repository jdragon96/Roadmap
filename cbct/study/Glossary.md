# CBCT 분할 용어집

모든 장에 나오는 용어를 모았습니다. 영문으로 시작하는 용어를 먼저, 한글 용어를 가나다순으로 정렬했습니다. 같은 용어가 여러 장에 나오면 모두 링크했습니다.

| 용어 | 정의 | 나오는 장 |
| --- | --- | --- |
| 3D U-Net | U-Net의 모든 연산을 3D로 바꾼 볼륨 분할 네트워크 | [4장](04_CNN_UNet.md) |
| 3d_fullres / 3d_lowres | nnU-Net의 원해상도 3D 설정 / 거칠게 리샘플한 저해상도 3D 설정 | [6장](06_nnUNet.md) |
| 4·8-이웃, 6·18·26-이웃 (connectivity) | 2D·3D에서 "붙어 있다"로 보는 이웃의 범위 | [3장](03_SegmentationBasics.md) |
| 5-fold 교차검증 (5-fold cross-validation) | 데이터를 5등분해 한 조각씩 검증용으로 돌려 가며 5번 학습·평가하는 방법 | [6장](06_nnUNet.md) |
| 510(k) | 미국 FDA의 의료기기 시판 전 신고 절차. 기존 허가 제품과 실질적 동등성을 보임 | [13장](13_Trends2026.md) |
| affine | voxel 인덱스를 환자 좌표 mm로 바꾸는 4×4 행렬 | [2장](02_MedicalImageData.md) |
| argmax | 확률이 가장 큰 클래스 번호를 고르는 연산 | [3장](03_SegmentationBasics.md) |
| ASSD (average symmetric surface distance) | 양방향 표면 최단거리 전체의 평균 | [5장](05_LossAndMetrics.md) |
| attention (self-attention) | query와 key의 내적을 √d로 나눠 softmax한 가중치로 value를 평균해 토큰을 갱신하는 연산 | [10장](10_TransformersFoundation.md) |
| batch normalization (BN) | 배치 안 여러 샘플의 통계로 특징을 정규화하는 층. 배치가 작으면 불안정 | [4장](04_CNN_UNet.md) |
| Beer–Lambert 법칙 (Beer–Lambert law) | X선 세기가 지나간 길의 감쇠 계수 적분에 대해 지수적으로 줄어든다는 법칙 | [1장](01_CBCTImaging.md) |
| border-core 분할 (border-core segmentation) | 개체 내부(core)와 경계(border)를 따로 예측해 core의 연결 성분으로 개체를 나누고 경계를 다시 붙이는 instance 방법 | [8장](08_ToothInstanceFDI.md) |
| border-core 표현 (border-core representation) | 치아를 배경·경계·중심 3클래스로 예측해 맞닿은 개체를 분리하는 방법 (ToothSeg) | [3장](03_SegmentationBasics.md) |
| bottleneck | U-Net에서 해상도가 가장 낮고 수용 영역이 가장 넓은 가운데 단계 | [4장](04_CNN_UNet.md) |
| cascade (3d_cascade_fullres) | 3d_lowres 예측을 추가 입력 채널로 받아 원해상도에서 다듬는 2단계 설정 | [6장](06_nnUNet.md) |
| CBCT (Cone-Beam Computed Tomography) | 원뿔 모양 X선 빔과 평판 검출기를 한 바퀴 돌려 3D 볼륨을 얻는 치과용 CT | [0장](00_Overview.md) |
| clDice (centerline Dice) | 예측 뼈대가 정답 안에 있는 비율(Tprec)과 정답 뼈대가 예측 안에 있는 비율(Tsens)의 조화평균. 끊김과 가지를 잡는 위상 지표 | [9장](09_IACThinStructures.md) |
| clip (windowing) | 정해진 범위 밖의 강도를 경계값으로 자르는 처리 | [2장](02_MedicalImageData.md) |
| cone beam 아티팩트 (cone-beam artifact) | FDK 근사 때문에 회전 중심 평면에서 먼 단면에 생기는 왜곡 | [1장](01_CBCTImaging.md) |
| confirmation bias | 모델이 자기 오류를 pseudo-label로 다시 학습해 오류가 굳는 현상 | [11장](11_LabelEfficient.md) |
| consistency 정규화 (consistency regularization) | 같은 입력에 서로 다른 변형을 주어도 예측이 같도록 하는 라벨 없는 손실 | [11장](11_LabelEfficient.md) |
| cross-entropy (CE) | voxel마다 정답 클래스 확률의 `-log`를 평균한 손실 | [5장](05_LossAndMetrics.md) |
| CT 정규화 (CT normalization, nnU-Net) | 학습셋 전경 밝기의 0.5~99.5 백분위로 자른 뒤 전경 평균·표준편차로 z-score | [6장](06_nnUNet.md) |
| dataset fingerprint | 학습 데이터의 크기, voxel 간격, 모달리티, 전경 밝기 통계 요약 | [6장](06_nnUNet.md) |
| dataset.json | nnU-Net 데이터셋의 채널 이름, 라벨 번호, 학습 케이스 수, 파일 확장자를 적는 파일 | [14장](14_HandsOn.md) |
| Deep Expansion (deep label propagation) | sparse 라벨과 영상을 입력해 dense 라벨을 예측하는 학습형 라벨 확장 (Cipriano 2022) | [9장](09_IACThinStructures.md) |
| deep supervision | 디코더의 여러 해상도 출력에 모두 손실을 거는 학습 방법 | [6장](06_nnUNet.md) |
| DeepSDF | 형상을 부호 거리 함수(SDF)로 표현하도록 학습한 신경망. 거친 mesh를 그럴듯한 형상으로 투영하는 데 씀 | [12장](12_CBCT_IOS_Fusion.md) |
| dense 라벨 (dense label) | 구조 전체 voxel을 표시한 3D 라벨 | [9장](09_IACThinStructures.md) |
| Dice + CE 손실 | soft Dice 손실과 cross-entropy를 1:1로 더한 nnU-Net 기본 손실 | [5장](05_LossAndMetrics.md) |
| Dice 계수 (Dice similarity coefficient, DSC) | 2 × (P∩G 크기) / (P 크기 + G 크기). 부피 겹침 지표 | [5장](05_LossAndMetrics.md) |
| DICOM (Digital Imaging and Communications in Medicine) | slice 파일마다 픽셀과 tag 메타데이터를 담는 의료 영상 표준 형식 | [2장](02_MedicalImageData.md) |
| FDI 번호 (FDI notation, ISO 3950) | 사분면(1~4, 유치 5~8)과 정중선부터의 치아 위치(1~8)로 치아를 두 자리 숫자로 부르는 체계 | [8장](08_ToothInstanceFDI.md) |
| FDI 표기법 (FDI notation) | 사분면 번호(1~4)와 정중선에서 센 치아 순번(1~8)으로 치아를 부르는 국제 표준 (예: 36) | [0장](00_Overview.md) |
| FDK 알고리즘 (Feldkamp–Davis–Kress) | 필터 역투영을 cone beam에 맞게 확장한 CBCT 표준 재구성 알고리즘 | [1장](01_CBCTImaging.md) |
| flood fill | 한 점에서 출발해 조건에 맞는 이웃을 차례로 칠해 나가는 알고리즘 | [3장](03_SegmentationBasics.md) |
| Focal loss | 잘 맞힌 쉬운 voxel의 벌점을 줄여 어려운 voxel에 집중하는 CE 변형 | [5장](05_LossAndMetrics.md) |
| foundation model | 대규모 데이터로 미리 학습해 새 과제에 적은 데이터나 prompt로 적응하는 범용 모델 | [10장](10_TransformersFoundation.md) |
| FOV (Field of View) | 재구성되는 촬영 범위. 작은·중간·큰 FOV로 나눔 | [1장](01_CBCTImaging.md) |
| Gaussian 가중치 (Gaussian importance weighting) | 패치 가운데 1, 가장자리 약 e^-8인 가중치로 겹친 예측을 가중 평균하는 방법. sigma = patch/8 | [7장](07_PatchInference.md) |
| gray value | CBCT voxel 값. 장비·FOV·위치에 따라 달라지며 HU로 보정되어 있지 않음 | [1장](01_CBCTImaging.md) |
| Hausdorff 거리 (Hausdorff distance, HD) | 두 표면 사이 양방향 최단거리의 최댓값. 가장 나쁜 경계 오차 | [5장](05_LossAndMetrics.md) |
| HD95 | 양방향 최단거리의 95번째 백분위. 방향별로 구해 최댓값을 쓰는 방식과 합쳐 구하는 방식이 있음 | [5장](05_LossAndMetrics.md) |
| HU (Hounsfield unit) | 물 0, 공기 -1000이 되도록 감쇠 계수를 보정한 CT 값. CBCT gray value와 다름 | [1장](01_CBCTImaging.md) |
| human-in-the-loop | 모델 초안을 사람이 고치고, 고친 라벨로 모델을 다시 학습하는 반복 루프 | [11장](11_LabelEfficient.md) |
| ICP (Iterative Closest Point) | 최근접 점을 대응으로 삼고 Kabsch로 변환을 갱신하는 과정을 반복하는 표면 정합 방법 | [12장](12_CBCT_IOS_Fusion.md) |
| ImageOrientationPatient | DICOM tag (0020,0037). 행 방향·열 방향 단위 벡터 6개 값 | [2장](02_MedicalImageData.md) |
| ImagePositionPatient | DICOM tag (0020,0032). slice 첫 픽셀 중심의 LPS 위치 (mm) | [2장](02_MedicalImageData.md) |
| instance F1 | 매칭된 쌍(TP), 짝 없는 예측(FP), 짝 없는 정답(FN)으로 계산한 개체 단위 F1 = 2TP/(2TP+FP+FN) | [8장](08_ToothInstanceFDI.md) |
| instance normalization (IN) | 샘플 하나, 채널 하나의 모든 voxel 통계로 정규화하는 층. nnU-Net 기본 | [4장](04_CNN_UNet.md) |
| instance 분할 (instance segmentation) | 셀 수 있는 개체마다 서로 다른 id와 마스크를 주는 분할 | [3장](03_SegmentationBasics.md) |
| IoU (Intersection over Union, Jaccard) | (P∩G 크기) / (P∪G 크기). Dice = 2IoU/(1+IoU) | [5장](05_LossAndMetrics.md) |
| IoU 매칭 (IoU matching) | 예측 개체와 정답 개체를 IoU가 큰 쌍부터 1:1로 짝짓고 기준값을 넘으면 같은 개체로 보는 절차 | [8장](08_ToothInstanceFDI.md) |
| jump | 어떤 층 출력에서 한 칸 옆으로 갈 때 입력에서 옮겨 가는 칸 수. stride를 곱해 누적 | [4장](04_CNN_UNet.md) |
| Kabsch 알고리즘 (Kabsch algorithm) | 대응을 아는 점 쌍에서 무게중심 제거, 교차 공분산의 SVD로 최적 회전과 평행이동을 한 번에 구하는 방법 | [12장](12_CBCT_IOS_Fusion.md) |
| label map (라벨 맵) | 볼륨과 크기가 같고 voxel마다 클래스 번호를 담은 정수 배열 | [0장](00_Overview.md) |
| LeakyReLU | 음수 입력에 0 대신 작은 기울기(예: 0.01)를 주는 활성화 함수 | [4장](04_CNN_UNet.md) |
| logit | 신경망 마지막 층이 클래스마다 내놓는 정규화 전 점수 | [3장](03_SegmentationBasics.md) |
| LPS 좌표계 (LPS) | +x 환자 왼쪽, +y 뒤쪽, +z 머리 쪽. DICOM·ITK 관례 | [2장](02_MedicalImageData.md) |
| marching cubes | voxel 마스크나 밝기 볼륨에서 등위면을 따라 삼각형 mesh를 만드는 알고리즘 | [12장](12_CBCT_IOS_Fusion.md) |
| max pooling | 작은 칸(예: 2×2×2) 중 최댓값만 남겨 크기를 줄이는 학습 파라미터 없는 연산 | [4장](04_CNN_UNet.md) |
| mean teacher | student 가중치의 지수이동평균으로 만든 teacher의 예측을 라벨 없는 데이터의 목표로 쓰는 semi-supervised 방법 | [11장](11_LabelEfficient.md) |
| median shape | target spacing으로 리샘플한 학습 볼륨 크기의 축별 중앙값. 패치 크기의 출발점 | [6장](06_nnUNet.md) |
| MedSAM | 의료 영상-마스크 약 157만 쌍으로 SAM을 다시 학습한 2D 박스 prompt 모델 (Nat Commun 2024) | [10장](10_TransformersFoundation.md) |
| MedSAM2 | SAM2를 3D 의료 영상과 비디오에 맞게 미세조정한 모델(2025, 프리프린트) | [13장](13_Trends2026.md) |
| MHA (MetaImage) | 배열과 원점·간격·방향 행렬을 담는 ITK 계열 형식. ToothFairy2 배포 형식 | [2장](02_MedicalImageData.md) |
| mirroring augmentation | 영상을 좌우 등으로 뒤집는 데이터 증강. 좌우 구분 라벨이 있으면 꺼야 함 | [8장](08_ToothInstanceFDI.md) |
| multi-class / multi-label | voxel마다 클래스 하나(배타) / 클래스별로 독립적으로 속함 여부(겹침 허용) | [3장](03_SegmentationBasics.md) |
| NIfTI | 볼륨 배열과 RAS affine을 파일 하나에 담는 형식 (`.nii.gz`) | [2장](02_MedicalImageData.md) |
| nnInteractive | 점·scribble·박스·lasso를 받는 3D promptable 분할 모델 (DKFZ, 2025 프리프린트) | [10장](10_TransformersFoundation.md), [13장](13_Trends2026.md) |
| nnU-Net (no-new-Net) | 표준 U-Net을 고정하고 데이터셋 특성에서 설정을 자동으로 정하는 분할 프레임워크 | [6장](06_nnUNet.md) |
| nnUNetTrainerNoMirroring | 학습 증강과 추론 TTA의 mirroring을 모두 끄는 nnU-Net v2 trainer 클래스 | [14장](14_HandsOn.md) |
| NSD (normalized surface Dice, surface Dice) | 허용 오차 tau 안에 드는 표면점의 비율 | [5장](05_LossAndMetrics.md) |
| one-hot 인코딩 (one-hot encoding) | 정수 라벨을 정답 클래스만 1인 길이 C 벡터로 바꾸는 표현 | [3장](03_SegmentationBasics.md) |
| overlap (겹침 비율) | 이웃 패치가 겹치는 비율. step = patch × (1 − overlap), nnU-Net 기본 0.5 | [7장](07_PatchInference.md) |
| padding (채우기) | 입력 테두리에 덧대는 칸(보통 0). k=3, pad=1, stride 1이면 크기 유지 | [4장](04_CNN_UNet.md) |
| panoptic Dice | 매칭된 개체 평균 Dice(TP Dice)와 instance F1의 곱. 번호까지 맞아야 매칭하면 multiclass panoptic Dice | [8장](08_ToothInstanceFDI.md) |
| panoptic quality (PQ) | 짝지어진 instance 쌍의 평균 IoU × 짝짓기 F1. instance 분할 지표 | [5장](05_LossAndMetrics.md) |
| panoptic 분할 (panoptic segmentation) | thing에는 id까지, stuff에는 클래스만 주어 모든 voxel을 설명하는 분할 | [3장](03_SegmentationBasics.md) |
| partial 라벨 (partial label) | 일부 구조만 라벨된 데이터. 라벨 없는 영역은 손실에서 빼야(ignore) 함 | [11장](11_LabelEfficient.md) |
| patch embedding | 영상 patch의 voxel을 펴서 선형 변환으로 토큰 벡터를 만드는 단계 | [10장](10_TransformersFoundation.md) |
| PixelSpacing | DICOM tag (0028,0030). slice 안 [행 간격, 열 간격] (mm) | [2장](02_MedicalImageData.md) |
| point-to-plane ICP | 대응 점 사이 거리 대신 상대 점 법선 방향 거리를 줄이는 ICP 변형. 평평한 면에서 빨리 수렴 | [12장](12_CBCT_IOS_Fusion.md) |
| precision (정밀도) | 예측 중 맞은 비율 (P∩G 크기 / P 크기). FP에 민감 | [5장](05_LossAndMetrics.md) |
| promptable 분할 (promptable segmentation) | 점, 박스, scribble 같은 사용자 입력(prompt)을 받아 해당 대상의 마스크를 내는 분할 | [10장](10_TransformersFoundation.md) |
| pseudo-label | 모델 예측 중 확신도가 기준 이상인 부분을 정답처럼 써서 다시 학습하는 라벨 | [11장](11_LabelEfficient.md) |
| query, key, value (Q, K, V) | 같은 토큰에 서로 다른 학습 행렬을 곱해 만든 세 벡터. 질문, 주제, 전달 내용 역할 | [10장](10_TransformersFoundation.md) |
| RAS 좌표계 (RAS) | +x 환자 오른쪽, +y 앞쪽, +z 머리 쪽. NIfTI·nibabel 관례 | [2장](02_MedicalImageData.md) |
| recall (재현율, sensitivity) | 정답 중 찾은 비율 (P∩G 크기 / G 크기). FN에 민감 | [5장](05_LossAndMetrics.md) |
| region-based training | 클래스 대신 겹치는 영역을 sigmoid 출력으로 학습하는 nnU-Net 설정 | [6장](06_nnUNet.md) |
| RescaleSlope / RescaleIntercept | DICOM tag (0028,1053)/(0028,1052). 저장값을 출력값으로 바꾸는 기울기와 절편 | [2장](02_MedicalImageData.md) |
| ResEnc (Residual Encoder U-Net) | 인코더에 residual 블록을 넣은 nnU-Net 변형. GPU 예산별 M, L, XL 프리셋 | [6장](06_nnUNet.md) |
| ResEnc preset | nnU-Net의 residual encoder U-Net 기본 설정 묶음. M(9–11 GB), L(24 GB), XL(40 GB) GPU용 | [14장](14_HandsOn.md) |
| SAM (Segment Anything Model) | 자연 영상 1,100만 장·마스크 11억 개로 학습한 2D promptable 분할 모델 (ICCV 2023) | [10장](10_TransformersFoundation.md) |
| SAM-Med3D | 3D 의료 볼륨용으로 SAM 구조를 바꿔 학습한 점 prompt 모델 (프리프린트) | [10장](10_TransformersFoundation.md) |
| self-correction | 독립적인 두 예측(semantic, instance)을 확률로 대조해 병합·오검출·번호 순서 오류를 고치는 후처리 (ToothSeg) | [8장](08_ToothInstanceFDI.md) |
| semantic 분할 (semantic segmentation) | voxel마다 클래스 하나를 붙이는 분할. 개체 구분 없음 | [3장](03_SegmentationBasics.md) |
| semi-supervised 학습 (semi-supervised learning) | 라벨 있는 데이터의 지도 손실과 라벨 없는 데이터의 비지도 손실을 함께 최소화하는 학습 | [11장](11_LabelEfficient.md) |
| series | 같은 촬영에서 나온 slice 묶음. SeriesInstanceUID로 구분 | [2장](02_MedicalImageData.md) |
| sigmoid | 실수를 0~1 확률로 바꾸는 함수. multi-label에서 클래스마다 사용 | [3장](03_SegmentationBasics.md) |
| skip connection (U-Net) | 인코더의 고해상도 특징을 디코더에 이어 붙여(concat) 경계 위치 정보를 전달하는 연결 | [4장](04_CNN_UNet.md) |
| SliceThickness | DICOM tag (0018,0050). slice의 명목 두께. slice 간격과 다를 수 있음 | [2장](02_MedicalImageData.md) |
| sliding window 추론 (sliding window inference) | 겹치는 패치로 볼륨을 훑으며 예측하고 위치별로 합치는 추론 방법 | [7장](07_PatchInference.md) |
| soft Dice 손실 (soft Dice loss) | 확률과 정답의 곱으로 계산한 미분 가능한 Dice를 1에서 뺀 손실 | [5장](05_LossAndMetrics.md) |
| softmax | logit을 합이 1인 클래스 확률로 바꾸는 함수 | [3장](03_SegmentationBasics.md) |
| sparse 라벨 (sparse label) | 일부 slice나 선만 표시한 불완전한 라벨. 예: panoramic 위 관 윗선 | [9장](09_IACThinStructures.md) |
| splitter / merger | 한 개체가 둘 이상으로 쪼개지는 오류 / 두 개체가 하나로 합쳐지는 오류 | [8장](08_ToothInstanceFDI.md) |
| stage | U-Net에서 같은 해상도를 유지하는 합성곱 블록 묶음. stage 수 = 다운샘플 횟수 + 1 | [4장](04_CNN_UNet.md) |
| stride (보폭) | 커널을 한 번에 옮기는 칸 수. 2이면 출력 크기가 약 절반 | [4장](04_CNN_UNet.md) |
| strided convolution | stride 2 합성곱으로 크기를 줄이며 무엇을 남길지도 학습하는 다운샘플 방법 | [4장](04_CNN_UNet.md) |
| Swin UNETR | patch 2³ 토큰을 7³ 창 안에서만 attention하고 창을 밀어 가며 섞는 Swin Transformer encoder 기반 3D 분할 모델 | [10장](10_TransformersFoundation.md) |
| target spacing | 모든 볼륨을 맞출 voxel 간격. nnU-Net은 축별 중앙값 사용 | [6장](06_nnUNet.md) |
| test-time augmentation (TTA) | 추론 때 입력을 뒤집는 등 변형해 여러 번 예측하고 되돌려 평균하는 방법 | [7장](07_PatchInference.md) |
| thing / stuff | 셀 수 있는 개체(치아)와 셀 수 없는 영역(뼈, 배경) | [3장](03_SegmentationBasics.md) |
| ToothFairy3 | 532 볼륨, 77 클래스(치수강, 절치관, 설측관 추가) CBCT 데이터셋과 MICCAI 2025 챌린지. CC BY-NC-SA 4.0 | [13장](13_Trends2026.md) |
| TotalSegmentator | nnU-Net 기반으로 CT의 104개(v2는 117개) 구조를 분할하는 공개 모델 | [10장](10_TransformersFoundation.md) |
| transposed convolution | 크기를 2배 등으로 키우는 학습 가능한 업샘플 층 | [4장](04_CNN_UNet.md) |
| trimmed ICP | 거리가 먼 대응(이상치)을 버리고 변환을 추정하는 ICP 변형 | [12장](12_CBCT_IOS_Fusion.md) |
| Tversky 손실 (Tversky loss) | FP와 FN에 다른 가중치(alpha, beta)를 주는 Dice 일반화 손실 | [5장](05_LossAndMetrics.md) |
| U-Mamba2 | U-Net에 Mamba2 상태공간 모델 블록을 넣은 CBCT 분할 모델. ToothFairy3 1위 솔루션으로 보고(2025, 프리프린트) | [13장](13_Trends2026.md) |
| U-Net | 인코더–디코더 구조에 같은 해상도 특징을 이어 붙이는 skip connection을 둔 분할 CNN | [4장](04_CNN_UNet.md) |
| UNETR | ViT encoder(patch 16³, 12층)와 CNN decoder를 skip으로 잇는 3D 분할 모델 (WACV 2022) | [10장](10_TransformersFoundation.md) |
| VISTA3D | 127개 클래스 자동 분할과 클릭 기반 상호작용 분할을 함께 하는 3D CT 모델 (CVPR 2025) | [10장](10_TransformersFoundation.md), [13장](13_Trends2026.md) |
| z-score 정규화 (z-score normalization) | 평균을 빼고 표준편차로 나눠 평균 0, 표준편차 1로 맞추는 처리 | [2장](02_MedicalImageData.md) |
| 가중치 공유 (weight sharing) | 같은 커널을 모든 위치에 재사용해 위치가 달라도 같은 패턴에 같은 반응을 내는 성질 | [4장](04_CNN_UNet.md) |
| 강체 정합 (rigid registration) | 크기 변화 없이 회전 R과 평행이동 t만으로 한 데이터를 다른 데이터 좌표계에 맞추는 것 | [12장](12_CBCT_IOS_Fusion.md) |
| 거리 변환 (distance transform) | 모든 voxel에서 가장 가까운 대상 voxel까지의 거리를 한 번에 계산하는 연산 | [0장](00_Overview.md) |
| 검출 (detection) | 개체마다 상자와 클래스를 찾는 문제 | [3장](03_SegmentationBasics.md) |
| 검출 후 분할 (detect-then-segment) | 중심점·박스·skeleton으로 개체를 먼저 찾고 개체별로 분할하는 2단계 방식 | [8장](08_ToothInstanceFDI.md) |
| 경로 계획 (path planning) | 위험 구조를 피하도록 드릴 진입점, 방향, 깊이를 정하는 일 | [0장](00_Overview.md) |
| 광자 고갈 (photon starvation) | 강한 감쇠로 검출기에 광자가 거의 남지 않아 잡음이 커지는 현상 | [1장](01_CBCTImaging.md) |
| 교차검증 fold (cross-validation fold) | 데이터를 K조각으로 나눠 한 조각씩 검증에 쓰는 분할 단위 | [14장](14_HandsOn.md) |
| 구강 스캔 (Intraoral Scan, IOS) | 구강 스캐너로 얻은 치관·잇몸 표면 mesh. 치근과 뼈는 담지 않음 | [12장](12_CBCT_IOS_Fusion.md) |
| 금속 아티팩트 (metal artifact) | 금속의 광자 고갈과 빔 경화로 생기는 줄무늬와 어두운 띠 | [1장](01_CBCTImaging.md) |
| 금속 아티팩트 감소 (Metal Artifact Reduction, MAR) | 임플란트·보철의 줄무늬 아티팩트를 줄이는 영상 처리. 최근 생성 모델을 많이 씀 | [13장](13_Trends2026.md) |
| 기준점 (fiducial) | 정합의 기준으로 쓰는 표식. 수술 중 정합에서는 치아 자체가 자연 기준점 역할을 함 | [12장](12_CBCT_IOS_Fusion.md) |
| 능동 학습 (active learning) | 불확실도 같은 기준으로 다음에 사람이 라벨링할 데이터를 고르는 절차 | [11장](11_LabelEfficient.md) |
| 대화형 분할 (interactive / promptable segmentation) | 사용자의 점·낙서·박스 같은 프롬프트를 입력으로 받아 마스크를 만들고 고치는 분할 | [13장](13_Trends2026.md) |
| 도메인 차이 (domain shift) | 학습 데이터와 실제 사용 데이터의 분포 차이 (장비, FOV, voxel 크기, 금속 등) | [14장](14_HandsOn.md) |
| 드릴 깊이 예산 (drilling depth budget) | 분할로 잰 거리에서 안전 거리와 분할 오차를 뺀 허용 최대 깊이 | [0장](00_Overview.md) |
| 등방성 (isotropic) | 세 축의 voxel 간격이 같은 상태 | [2장](02_MedicalImageData.md) |
| 라벨 교환표 (label swap lookup table) | 좌우 뒤집기 때 FDI 1x↔2x, 3x↔4x, 좌/우 IAC 번호를 바꾸는 대응표 | [6장](06_nnUNet.md) |
| 라이선스 NC / SA / ND | Creative Commons 조건: 비상업(NC), 동일 조건 공유(SA), 변경 금지(ND) | [14장](14_HandsOn.md) |
| 리샘플 (resampling) | 같은 물리 공간을 새 voxel 간격의 격자로 다시 표본화하는 일 | [2장](02_MedicalImageData.md) |
| 반사 보정 (reflection correction) | Kabsch에서 SVD가 det = -1인 반사 행렬을 낼 때 마지막 대각 원소를 det(VU^T)로 바꿔 진짜 회전으로 고치는 처리 | [12장](12_CBCT_IOS_Fusion.md) |
| 번호 정확도 (identification accuracy) | 검출된 치아 중 번호가 맞는 비율 | [8장](08_ToothInstanceFDI.md) |
| 보정 (calibration) | 모델 확률이 실제 정답 비율과 맞는 정도 | [3장](03_SegmentationBasics.md) |
| 부분 부피 효과 (partial volume effect) | 경계에 걸친 voxel이 두 물질의 중간값을 가져 경계가 흐려지는 현상 | [1장](01_CBCTImaging.md) |
| 분류 (classification) | 영상 하나에 라벨 하나를 붙이는 문제 | [3장](03_SegmentationBasics.md) |
| 분할 (segmentation) | 영상의 모든 voxel에 클래스(구조 이름표)를 하나씩 붙이는 문제 | [0장](00_Overview.md) |
| 빔 경화 (beam hardening) | 낮은 에너지 X선이 먼저 흡수되어 빔 평균 에너지가 올라가는 현상. cupping과 어두운 띠의 원인 | [1장](01_CBCTImaging.md) |
| 뼈대 (skeleton, centerline) | 마스크를 가운데 1 voxel 두께 선으로 깎아 연결 구조만 남긴 것 | [9장](09_IACThinStructures.md) |
| 사분면 (quadrant) | 환자 기준 위턱 오른쪽 1, 위턱 왼쪽 2, 아래턱 왼쪽 3, 아래턱 오른쪽 4로 나눈 치열의 4구역 | [8장](08_ToothInstanceFDI.md) |
| 사전 라벨 (pre-annotation) | 라벨러가 처음부터 그리는 대신 고치기만 하도록 모델이 미리 만든 초안 라벨 | [11장](11_LabelEfficient.md) |
| 산란 (scatter) | X선이 방향을 바꿔 엉뚱한 검출기 위치에 도달하는 현상. CBCT에서 큼 | [1장](01_CBCTImaging.md) |
| 상악동 (maxillary sinus) | 상악골 안의 공기로 찬 빈 공간. 상악 임플란트가 바닥을 뚫으면 안 됨 | [0장](00_Overview.md) |
| 선형 감쇠 계수 (linear attenuation coefficient, mu) | 단위 길이당 X선 세기가 줄어드는 비율 (1/mm) | [1장](01_CBCTImaging.md) |
| 선형 보간 (trilinear interpolation) | 주변 8개 voxel 값을 거리 비율로 섞는 보간. 영상 리샘플에 사용 | [2장](02_MedicalImageData.md) |
| 손익분기 볼륨 수 (break-even N) | 대화형 도구의 고정 비용을 볼륨당 절감 시간으로 나눈 값. 이보다 많이 라벨링하면 이득 | [13장](13_Trends2026.md) |
| 수용 영역 (receptive field) | 출력 한 칸에 영향을 줄 수 있는 입력 범위. `r_l = r_(l-1) + (k_l - 1)·j_(l-1)` | [4장](04_CNN_UNet.md) |
| 아티팩트 (artifact) | 실제 물체에 없는데 영상에 나타나는 무늬나 값의 왜곡 | [1장](01_CBCTImaging.md) |
| 안전 거리 (safety margin) | 드릴과 하치조관 등 위험 구조 사이에 남겨 두는 최소 거리 | [0장](00_Overview.md) |
| 안전 마진 (safety margin) | 드릴·임플란트와 위험 구조 사이에 남겨야 하는 최소 거리. 임상에서 관과 2 mm가 흔히 인용됨 | [9장](09_IACThinStructures.md) |
| 앙상블 (ensemble) | 여러 모델(fold, seed, 설정)의 softmax 확률을 평균해 예측하는 방법 | [6장](06_nnUNet.md) |
| 엔트로피 (entropy) | 확률 분포의 불확실성. 이진 확률 p의 엔트로피는 −p log₂p − (1−p) log₂(1−p), 최대 1 bit | [11장](11_LabelEfficient.md) |
| 역투영 (backprojection) | 투영값을 광선이 지난 voxel에 펴 발라 모든 방향을 더하는 재구성 연산 | [1장](01_CBCTImaging.md) |
| 연결 성분 (connected component) | 같은 값을 가진 이웃 voxel끼리 이어진 덩어리 | [3장](03_SegmentationBasics.md), [8장](08_ToothInstanceFDI.md) |
| 연결 성분 레이블링 (connected component labeling, CCL) | 연결 성분마다 번호를 붙이는 알고리즘 | [3장](03_SegmentationBasics.md) |
| 영상의학 관례 (radiological convention) | 화면 왼쪽에 환자 오른쪽이 오도록 표시하는 관례 | [2장](02_MedicalImageData.md) |
| 위상 (topology) | 연결, 끊김, 갈라짐처럼 모양을 늘려도 변하지 않는 연결 구조의 성질 | [9장](09_IACThinStructures.md) |
| 위음성 거리 (false-negative distance) | 정답 표면 중 예측에서 빠진 점들이 예측까지 떨어진 최대 거리. 구조를 놓치는 위험을 봄 | [9장](09_IACThinStructures.md) |
| 유효 수용 영역 (effective receptive field) | 수용 영역 중 실제로 출력에 큰 영향을 주는 가운데 부분 | [4장](04_CNN_UNet.md) |
| 융합 치아 모델 (integrated tooth model) | IOS 치관과 CBCT 치근을 합친 치관부터 치근까지의 3D 치아 모델 | [12장](12_CBCT_IOS_Fusion.md) |
| 이공 (mental foramen) | 소구치 부근 하악 바깥면에 있는 하치조관의 출구 | [9장](09_IACThinStructures.md) |
| 이음매 아티팩트 (stitching artifact, seam) | 패치 경계를 따라 예측이 갑자기 바뀌어 생기는 격자·계단 무늬 | [7장](07_PatchInference.md) |
| 자기지도 사전학습 (self-supervised pretraining) | 라벨 없이 가리고 복원하기, 모달리티 대조 등으로 특징을 먼저 학습하는 방법 | [13장](13_Trends2026.md) |
| 잘림 아티팩트 (truncation artifact) | 몸이 FOV보다 커서 투영이 잘려 가장자리 값이 왜곡되는 현상 | [1장](01_CBCTImaging.md) |
| 전경 oversampling (foreground oversampling) | 배치 일부를 라벨 voxel이 반드시 들어가게 잘라 작은 구조의 학습 기회를 늘리는 방법 | [7장](07_PatchInference.md) |
| 점-꺾은선 거리 (point-to-polyline distance) | 점에서 꺾은선의 각 선분까지 최단 거리 중 최솟값. 임플란트 끝점과 관 중심선 거리 계산에 씀 | [9장](09_IACThinStructures.md) |
| 정합 (registration) | 두 영상·좌표계(CBCT, IOS, 로봇)를 같은 좌표로 맞추는 일 | [0장](00_Overview.md) |
| 정합 잔차 (RMSE, FRE) | 정합에 쓴 대응점 사이 거리의 제곱평균제곱근. 랜드마크로 재면 FRE라고도 함 | [12장](12_CBCT_IOS_Fusion.md) |
| 좌우 swap (left-right swap) | 좌우 대칭 치아나 구조의 번호·클래스를 반대쪽으로 붙이는 오류 | [8장](08_ToothInstanceFDI.md) |
| 지수이동평균 (exponential moving average, EMA) | 새 값 = alpha × 이전 값 + (1 − alpha) × 현재 값으로 갱신하는 평균 | [11장](11_LabelEfficient.md) |
| 지역 최소 (local minimum) | 주변보다는 오차가 작지만 전체 최적은 아닌 해. 초기값이 나쁜 ICP가 갇히는 상태 | [12장](12_CBCT_IOS_Fusion.md) |
| 창 attention (window attention, shifted window) | 토큰을 작은 창으로 나눠 창 안에서만 attention하고, 다음 층에서 창을 반 칸 밀어 창끼리 정보를 섞는 방식 | [10장](10_TransformersFoundation.md) |
| 최근접 보간 (nearest-neighbor interpolation) | 가장 가까운 원래 voxel 값을 그대로 쓰는 보간. 라벨 리샘플에 사용 | [2장](02_MedicalImageData.md) |
| 최대 연결 성분 후처리 (largest connected component postprocessing) | 클래스마다 가장 큰 연결 성분만 남기는 후처리. 진짜 조각을 지울 위험이 있음 | [6장](06_nnUNet.md) |
| 축 방향 코드 (orientation code) | 인덱스 축이 향하는 환자 방향을 세 글자로 적은 것 (예: L P S) | [2장](02_MedicalImageData.md) |
| 치과 시각-언어 모델 (dental Vision-Language Model, VLM) | 치과 영상과 글을 함께 입력받아 질의응답, 리포트 생성을 하는 모델 | [13장](13_Trends2026.md) |
| 치관 교체 (crown replacement) | 정합 후 같은 치아의 치관은 IOS, 치근은 CBCT에서 가져와 잇는 처리 | [12장](12_CBCT_IOS_Fusion.md) |
| 치수강·근관 (pulp chamber, root canal) | 치아 속 신경·혈관이 있는 빈 공간과 치근 속 가는 관 | [0장](00_Overview.md) |
| 치열궁 (dental arch) | 치아가 늘어선 말굽 모양의 곡선. 번호 순서 검사의 기준 | [8장](08_ToothInstanceFDI.md) |
| 커널 (kernel, filter) | 합성곱에서 모든 위치에 공유되는 작은 가중치 묶음. 3D에서는 `c_in x k x k x k` 크기 | [4장](04_CNN_UNet.md) |
| 클래스 불균형 (class imbalance) | 클래스별 voxel 수가 크게 달라 작은 구조가 무시되기 쉬운 상태 | [3장](03_SegmentationBasics.md) |
| 토큰 (token) | Transformer가 다루는 단위 벡터. 3D 영상에서는 patch 하나를 선형 변환한 것 | [10장](10_TransformersFoundation.md) |
| 투영값 (projection value, line integral) | 검출기 세기로 계산한 `-ln(I/I0)`, 광선이 지난 감쇠 계수의 선적분 | [1장](01_CBCTImaging.md) |
| 특징 맵 (feature map) | 합성곱 층의 출력. 채널마다 입력과 같은 공간 구조를 가진 값 배열 | [4장](04_CNN_UNet.md) |
| 패치 (patch) | 볼륨에서 잘라 낸 고정 크기 부분 볼륨. 학습과 추론의 단위 | [7장](07_PatchInference.md) |
| 평판 검출기 (flat panel detector) | CBCT에서 2D 투영 영상을 한 번에 받는 넓은 X선 검출기 | [1장](01_CBCTImaging.md) |
| 표면 voxel (surface voxel) | 마스크 경계에 있는 voxel. 거리 지표의 계산 대상 | [5장](05_LossAndMetrics.md) |
| 표적 정합 오차 (Target Registration Error, TRE) | 정합에 쓰지 않은 관심 지점에서 추정 변환과 정답 변환이 만드는 위치 차이 (mm) | [12장](12_CBCT_IOS_Fusion.md) |
| 필터 역투영 (filtered backprojection, FBP) | 투영을 ramp 필터로 거른 뒤 역투영해 흐림을 없애는 재구성 방법 | [1장](01_CBCTImaging.md) |
| 하악공 (mandibular foramen) | 하악지 안쪽에 있는 하치조관의 입구 | [9장](09_IACThinStructures.md) |
| 하치조관 (inferior alveolar canal, IAC) | 하악골 안을 지나며 하치조신경이 들어 있는 가는 관. 하악관(mandibular canal)과 같은 구조 | [0장](00_Overview.md), [9장](09_IACThinStructures.md) |
| 한 칸 밀림 (shift-by-one numbering error) | 순서는 맞지만 번호가 일정하게 하나씩 어긋난 치아 번호 오류 | [8장](08_ToothInstanceFDI.md) |
| 합성곱 (convolution) | 작은 커널을 입력 위로 옮기며 겹친 값끼리 곱해 더하는 연산. 딥러닝에서는 커널을 뒤집지 않는 상호상관으로 구현 | [4장](04_CNN_UNet.md) |
| 혼합 정밀도 (mixed precision) | 일부 연산과 특징 맵을 16비트로 저장해 메모리와 시간을 줄이는 방법 | [7장](07_PatchInference.md) |
| 환각 (hallucination) | 생성 모델이 실제로 없는 구조를 그럴듯하게 만들어 내는 현상 | [13장](13_Trends2026.md) |
| 회전 오차 (RotErr) | 추정 회전과 정답 회전 사이 각도. arccos((tr(R_hat^T R_gt) - 1)/2) | [12장](12_CBCT_IOS_Fusion.md) |
