# IOS 치아 분할 용어집

모든 장에 나오는 용어를 모았습니다. 영문으로 시작하는 용어를 먼저, 한글 용어를 가나다순으로 정렬했습니다. 같은 용어가 여러 장에 나오면 모두 링크했습니다.

| 용어 | 정의 | 나오는 장 |
| --- | --- | --- |
| 1-ring 이웃 (1-ring neighborhood) | 한 vertex와 edge로 직접 이어진 vertex들 | [3장](03_MeshGeometry.md) |
| 2D→3D lifting | 다시점 렌더링 이미지에서 얻은 2D 결과를 카메라 투영을 거꾸로 따라 3D vertex에 되돌리는 것 | [10장](10_FoundationModels.md) |
| 3DTeethLand | Teeth3DS+ 랜드마크로 치른 MICCAI 2024 치아 랜드마크 검출 챌린지 | [11장](11_BenchmarksData.md) |
| 3DTeethSeg'22 | Teeth3DS로 치른 MICCAI 2022 IOS 치아 위치·분할·번호 챌린지 | [11장](11_BenchmarksData.md) |
| adapter 학습 (adapter tuning) | 사전학습 가중치는 얼리고 덧붙인 작은 모듈만 학습하는 방식 | [10장](10_FoundationModels.md) |
| AP (average precision) | 점수 순 precision-recall 곡선 아래 넓이. AP50·AP25는 IoU 임계값 0.5·0.25 기준 | [7장](07_LossAndMetrics.md) |
| attention | query와 key의 유사도를 softmax로 정규화한 가중치로 value를 평균하는 연산 | [9장](09_TransformersSparseConv.md) |
| ball query | 중심점에서 반경 r 안의 점을 최대 K개 모으는 이웃 찾기 | [4장](04_PointNet.md) |
| BAPS (boundary aware point sampling) | 1차 예측의 경계 근처에서 점을 더 뽑아 같은 네트워크를 다시 돌리는 경계 재샘플링 (3DTeethSeg'22 1위 CGIP) | [8장](08_ToothSegPipelines.md) |
| bottom-up / top-down | 점을 먼저 묶어 instance를 만드는 방식 / 물체 상자를 먼저 찾고 그 안을 분할하는 방식 | [6장](06_InstanceSegmentation.md) |
| boundary IoU | 경계점(k=8 이웃 중 절반 넘게 다른 클래스인 점)에서 잰 IoU. 계산식 세부는 확인 필요 (CrossTooth) | [7장](07_LossAndMetrics.md) |
| CC BY-NC-ND 4.0 | 출처 표시, 비상업, 변경 금지 조건의 Creative Commons 라이선스 | [11장](11_BenchmarksData.md), [14장](14_HandsOn.md) |
| confidence-aware cascade | 1단 분할이 점별 confidence를 내고, 2단 분할이 confidence가 낮은 점에 더 큰 손실 가중치를 주는 2단 분할 구조 (TSegNet) | [8장](08_ToothSegPipelines.md) |
| critical point | PointNet의 max-pool 결과를 실제로 결정하는 점. 나머지 점은 움직이거나 지워도 전역 특징이 그대로 | [4장](04_PointNet.md) |
| cross-entropy (CE) | 정답 클래스 확률의 음의 로그 평균. 점별 분류 손실 | [7장](07_LossAndMetrics.md) |
| dense fusion | 여러 단계의 국소 특징과 전역 특징을 모두 이어 붙여 분류하는 MeshSegNet의 구조 | [5장](05_GraphMeshNets.md) |
| Dice 손실 (Dice loss) | 1 − 2·겹침/(예측 크기 + 정답 크기). 클래스 크기로 정규화해 불균형에 강함 | [7장](07_LossAndMetrics.md) |
| Dijkstra 알고리즘 (Dijkstra's algorithm) | 가중 graph에서 한 점으로부터 모든 점까지 최단 경로 길이를 구하는 알고리즘 | [3장](03_MeshGeometry.md) |
| DINO-X / Grounding DINO | DETR 계열 2D 물체 검출기. SegDINO3D가 특징과 object query를 가져다 씀 (DINOv2와 별개) | [10장](10_FoundationModels.md) |
| DINOv2 / DINOv3 | 라벨 없이 자기지도 학습한 범용 ViT 특징 추출기 (DINOv2 Apache-2.0, DINOv3 DINOv3 License) | [10장](10_FoundationModels.md) |
| disentangled matching | query·superpoint·GT의 1:1 대응을 이용해 Hungarian 없이 짝짓는 OneFormer3D 방식 | [6장](06_InstanceSegmentation.md) |
| dual-set 군집화 (dual-set clustering) | 원래 좌표 P와 offset으로 옮긴 좌표 Q 양쪽에서 군집을 만들어 후보로 쓰는 PointGroup 방식 | [6장](06_InstanceSegmentation.md) |
| dynamic graph | 층마다 직전 층의 특징 공간에서 kNN 이웃을 다시 구하는 방식 (DGCNN) | [5장](05_GraphMeshNets.md) |
| EdgeConv | edge 특징 h(x_i, x_j − x_i)를 만들고 이웃에 대해 max로 모으는 graph 합성곱 (DGCNN) | [5장](05_GraphMeshNets.md) |
| face 법선 (face normal) | 삼각형 두 변의 외적을 정규화한 수직 벡터 | [3장](03_MeshGeometry.md) |
| farthest point sampling (FPS) | 이미 고른 점들까지의 최소 거리가 가장 큰 점을 하나씩 추가해 표면을 고르게 덮는 샘플링 | [4장](04_PointNet.md) |
| FDI 표기법 (FDI two-digit notation, ISO 3950) | 사분면 번호와 정중선에서의 위치를 붙인 두 자리 치아 번호. 영구치 11–48, 유치 51–85 | [2장](02_FDINumbering.md) |
| feature propagation (FP) | PointNet++에서 줄어든 점의 특징을 원래 점으로 보간하고 skip 특징과 합치는 층 | [4장](04_PointNet.md) |
| foundation model | 대규모 데이터로 사전학습되어 여러 하위 작업에 재사용되는 모델 | [10장](10_FoundationModels.md) |
| FPS (Farthest Point Sampling, 최원점 샘플링) | 이미 고른 점들에서 가장 먼 점을 하나씩 추가해 고르게 점을 줄이는 방법 | [3장](03_MeshGeometry.md) |
| Generalized Dice loss | 클래스마다 정답 크기 제곱의 역수로 가중한 Dice 손실 | [7장](07_LossAndMetrics.md) |
| geometric shortcut (geometric shortcut) | 3D 자기지도 학습이 법선·곡률 같은 낮은 수준 기하에만 기대는 현상 (Sonata 저자 용어) | [13장](13_Trends2026.md) |
| graph attention | 이웃마다 학습된 가중치로 특징을 가중 평균하는 집계 방식 | [5장](05_GraphMeshNets.md) |
| graph cut (multi-label graph cut) | 라벨-확률 비용과 이웃 라벨 불일치 비용의 합을 최소화해 분할 결과를 매끄럽게 하는 후처리 | [5장](05_GraphMeshNets.md), [8장](08_ToothSegPipelines.md) |
| graph-constrained learning module (GLM) | MeshSegNet에서 두 반경의 인접 행렬 위에서 이웃 특징을 평균 pooling해 다중 스케일 국소 문맥을 만드는 모듈 | [5장](05_GraphMeshNets.md) |
| Hungarian matching | 예측과 정답을 비용 합이 최소가 되도록 1:1로 짝짓는 할당 알고리즘. O(n³) | [6장](06_InstanceSegmentation.md) |
| ICP (Iterative Closest Point) | 가장 가까운 점끼리 짝지어 회전·이동을 반복해 두 점 집합을 맞추는 정합 알고리즘 | [1장](01_IOSData.md) |
| instance 분할 (instance segmentation) | 같은 클래스 안에서도 물체 하나하나를 따로 나누는 분할 | [0장](00_Overview.md), [6장](06_InstanceSegmentation.md) |
| IOS 치아 분할 (IOS tooth segmentation) | 치열 mesh의 vertex마다 잇몸(0) 또는 FDI 번호 라벨과 치아별 instance ID를 붙이는 문제 | [0장](00_Overview.md) |
| kernel map | sparse convolution에서 커널 오프셋마다 (입력 voxel, 출력 voxel) 쌍을 모아 둔 목록 | [9장](09_TransformersSparseConv.md) |
| kNN (k-nearest neighbors) | 공간 거리가 가장 가까운 k개 점 | [3장](03_MeshGeometry.md) |
| kNN graph | 각 점을 유클리드 거리로 가장 가까운 k개 점과 잇는 graph | [5장](05_GraphMeshNets.md) |
| kNN 라벨 업샘플링 (kNN label upsampling) | 다운샘플한 점의 예측 라벨을 원래 해상도 vertex로 옮길 때 가까운 k개 라벨 점의 (거리 가중) 다수결을 쓰는 방법 | [8장](08_ToothSegPipelines.md) |
| linear probing (linear probing) | 사전학습 backbone을 얼리고 선형 분류기만 학습해 특징의 품질을 재는 평가 | [13장](13_Trends2026.md) |
| mesh | 꼭짓점 좌표 `V`와 꼭짓점 세 개를 이은 삼각형 목록 `F`로 표현한 3D 표면 | [0장](00_Overview.md) |
| mesh 인접 graph (mesh adjacency graph) | mesh의 면을 공유하는 vertex나 cell끼리 잇는, 표면을 따라가는 graph | [5장](05_GraphMeshNets.md) |
| message passing | 이웃에서 메시지를 만들고 순서 불변 집계로 모아 node 특징을 갱신하는 graph 신경망의 일반 틀 | [5장](05_GraphMeshNets.md) |
| MinkowskiEngine | NVIDIA의 sparse convolution 라이브러리 (MIT) | [9장](09_TransformersSparseConv.md) |
| mIoU (mean IoU) | 클래스별 IoU = TP/(TP+FP+FN)의 평균 | [7장](07_LossAndMetrics.md) |
| Morton 코드 (Z-order code) | 좌표 각 축의 비트를 번갈아 끼워 넣어 만든 Z-order 곡선의 순번 | [9장](09_TransformersSparseConv.md) |
| multi-head attention | attention을 여러 개(head)로 나눠 서로 다른 관계를 동시에 보고 결과를 이어 붙이는 방식 | [9장](09_TransformersSparseConv.md) |
| multi-scale grouping (MSG) | 여러 반경으로 묶은 특징을 이어 붙여 점 밀도 변화에 대응하는 PointNet++ 방식 | [4장](04_PointNet.md) |
| NMS (non-maximum suppression) | 점수가 높은 후보와 많이 겹치는 낮은 점수 후보를 지워 중복을 없애는 후처리 | [6장](06_InstanceSegmentation.md) |
| no-object 클래스 | query 기반 모델에서 정답과 짝이 없는 예측에 주는 배경 클래스 | [6장](06_InstanceSegmentation.md) |
| OA (overall accuracy) | 맞힌 점 수 / 전체 점 수 | [7장](07_LossAndMetrics.md) |
| OBB (oriented bounding box) | 물체의 주축 방향에 맞춰 돌린 상자. 치아 크기 정보를 VLM에 텍스트로 줄 때 씀 | [10장](10_FoundationModels.md) |
| OBJ | `v`, `f` 줄로 적는 텍스트 indexed mesh 형식. 인덱스가 1부터 시작. Teeth3DS가 사용 | [1장](01_IOSData.md) |
| offset 투표 (offset voting) | 점마다 자기 instance 중심까지의 벡터를 예측해 점을 중심 쪽으로 옮기는 방법 | [6장](06_InstanceSegmentation.md) |
| over-smoothing | graph 신경망에서 평균 집계를 반복하면 node 특징이 서로 비슷해져 경계가 흐려지는 현상 | [5장](05_GraphMeshNets.md) |
| Palmer 체계 (Palmer notation) | 사분면을 꺾쇠 기호로, 위치를 1~8로 적는 치아 번호 표기 | [2장](02_FDINumbering.md) |
| panoptic 분할 (panoptic segmentation) | 모든 점에 클래스를 주고 셀 수 있는 물체(thing)에는 instance 번호까지 주는 분할 | [6장](06_InstanceSegmentation.md) |
| PCA (주성분 분석, Principal Component Analysis) | 공분산 행렬의 고유벡터로 점들이 퍼진 주요 방향을 찾는 방법 | [3장](03_MeshGeometry.md) |
| PLY | 헤더에 속성을 선언하는 indexed mesh 형식. vertex 색·법선·라벨 등 저장 가능 | [1장](01_IOSData.md) |
| Point Transformer | kNN 이웃 안에서 vector attention과 상대 위치 인코딩을 쓰는 점 transformer (ICCV 2021) | [9장](09_TransformersSparseConv.md) |
| Point Transformer V3 (PTv3) | 점을 공간 채움 곡선 순서로 직렬화하고 1,024점 patch 안에서 attention하는 점 transformer (CVPR 2024) | [9장](09_TransformersSparseConv.md) |
| PointNet | 공유 MLP와 max-pool로 점 집합을 직접 입력받는 신경망 (Qi et al., CVPR 2017) | [4장](04_PointNet.md) |
| PointNet++ | 샘플링·묶기·작은 PointNet을 층층이 반복해 국소 문맥을 얻는 PointNet 확장 (NeurIPS 2017) | [4장](04_PointNet.md) |
| promptable concept segmentation | 개념 prompt(명사구, 이미지 예시)를 받아 해당하는 모든 instance의 mask와 ID를 내는 작업 (SAM3) | [10장](10_FoundationModels.md) |
| QEM 단순화 (quadric error metric simplification) | 면을 합칠 때 생기는 형상 오차를 이차 형식으로 재서 오차가 작은 edge부터 접어 mesh를 줄이는 방법 | [8장](08_ToothSegPipelines.md) |
| query (instance query) | instance 하나를 표현하도록 학습되는 벡터. 점 특징과의 내적으로 mask를 만듦 (Mask3D) | [6장](06_InstanceSegmentation.md) |
| query, key, value (Q, K, V) | attention에서 "찾는 것", "가진 것의 색인", "실제로 섞을 내용"을 나타내는 세 행렬 | [9장](09_TransformersSparseConv.md) |
| radius graph | 반경 r 안의 모든 점을 잇는 graph. MeshSegNet 인접 행렬이 이 방식 | [5장](05_GraphMeshNets.md) |
| RSS (root sum of squares) | 독립 오차들의 제곱합의 제곱근. 선형 합보다 작음 | [12장](12_Downstream.md) |
| SAM (Segment Anything Model) | 점·박스·mask prompt로 클래스 없는 mask를 내는 2D 분할 foundation model (ICCV 2023) | [10장](10_FoundationModels.md) |
| SAM2 | SAM을 동영상으로 확장하고 memory로 객체를 추적하는 모델 (코드·가중치 Apache-2.0) | [10장](10_FoundationModels.md) |
| SAM3 | 짧은 명사구 text나 이미지 예시로 그 개념의 모든 instance를 찾는 promptable concept segmentation 모델 (SAM License) | [10장](10_FoundationModels.md) |
| ScoreNet | PointGroup에서 군집 후보마다 GT와의 IoU를 점수로 예측하는 작은 네트워크 | [6장](06_InstanceSegmentation.md) |
| selective downsampling | QEM edge collapse 비용에 곡률 계수를 곱해 치아-잇몸 경계 점을 더 많이 남기는 다운샘플링 (CrossTooth) | [8장](08_ToothSegPipelines.md) |
| semantic 분할 (semantic segmentation) | 점마다 클래스 하나를 붙이고, 같은 클래스의 두 물체는 구분하지 않는 분할 | [6장](06_InstanceSegmentation.md) |
| set abstraction (SA) | PointNet++의 한 층. FPS → ball query → 작은 PointNet으로 점 수를 줄이며 국소 특징을 만듦 | [4장](04_PointNet.md) |
| soft grouping | 클래스 점수가 임계값을 넘는 모든 클래스로 점을 묶어 한 점이 여러 후보에 들어가게 하는 SoftGroup 방식 | [6장](06_InstanceSegmentation.md) |
| sparse convolution | 점유된 voxel만 저장하고 점유된 이웃끼리만 합성곱을 계산하는 연산 | [9장](09_TransformersSparseConv.md) |
| spconv | GPU sparse convolution 라이브러리 (Apache-2.0) | [9장](09_TransformersSparseConv.md) |
| STL | 삼각형마다 법선과 꼭짓점 좌표를 따로 적는 mesh 형식. binary는 80 + 4 + 50·N 바이트, 색 없음 | [1장](01_IOSData.md) |
| submanifold sparse convolution | 출력도 입력과 같은 점유 voxel에서만 만들어 점유 집합이 부풀지 않게 하는 sparse convolution | [9장](09_TransformersSparseConv.md) |
| superpoint | 기하가 비슷한 이웃 점들을 미리 묶은 작은 조각 (over-segmentation) | [6장](06_InstanceSegmentation.md) |
| surface variation | 이웃 공분산의 가장 작은 고윳값 비율 `lambda_0 / (lambda_0 + lambda_1 + lambda_2)`. 0이면 평면 | [3장](03_MeshGeometry.md) |
| Teeth3DS | 900명 1,800 스캔에 vertex별 FDI 라벨을 붙인 공개 IOS 벤치마크 (CC BY-NC-ND 4.0) | [0장](00_Overview.md) |
| Teeth3DS / Teeth3DS+ | 900명 1,800 IOS 스캔에 vertex 단위 치아 분할과 FDI 라벨을 단 공개 벤치마크와 랜드마크 확장판 (CC BY-NC-ND 4.0) | [11장](11_BenchmarksData.md) |
| text prompt (text prompt) | SAM 3처럼 "tooth" 같은 짧은 명사구로 분할 대상을 지정하는 입력 | [13장](13_Trends2026.md) |
| thing / stuff | 셀 수 있는 물체(치아)와 셀 수 없는 배경 영역(잇몸) | [6장](06_InstanceSegmentation.md) |
| TIR (Teeth Identification Rate) | 위치와 번호를 모두 맞힌 치아의 비율 | [0장](00_Overview.md), [7장](07_LossAndMetrics.md) |
| TIR₌₁ | 스캔 안의 모든 치아 번호가 맞은 스캔의 비율 (TSegAgent 보고 지표) | [10장](10_FoundationModels.md) |
| TLA (Teeth Localization Accuracy) | 정답 치아 중심과 예측 중심 거리를 치아 크기로 나눈 평균. 낮을수록 좋고, 리더보드는 exp(-TLA)로 보고 | [0장](00_Overview.md), [7장](07_LossAndMetrics.md) |
| TSA (Teeth Segmentation Accuracy) | 치아 instance별 F1 점수의 평균. 경계의 mm 오차는 직접 재지 않음 | [0장](00_Overview.md), [7장](07_LossAndMetrics.md) |
| two-stream 구조 (two-stream network) | 좌표와 법선을 별도 stream으로 처리하고 마지막에 합치는 TSGCNet의 설계 | [5장](05_GraphMeshNets.md) |
| Universal 체계 (Universal Numbering System) | 영구치를 위 오른쪽 사랑니 1부터 아래 오른쪽 사랑니 32까지 세는 미국식 번호 | [2장](02_FDINumbering.md) |
| vector attention | 스칼라 가중치 대신 채널마다 다른 가중치 벡터를 만드는 attention | [9장](09_TransformersSparseConv.md) |
| vertex 법선 (vertex normal) | vertex를 공유하는 face 법선의 (보통 면적 가중) 평균 | [3장](03_MeshGeometry.md) |
| VLM (vision-language model) | 이미지와 텍스트를 함께 입력받아 텍스트로 답하는 모델 | [10장](10_FoundationModels.md) |
| VLM agent (vision-language model agent) | VLM에게 여러 라운드로 나눠 질문하고 규칙 검사 결과를 되돌려 주며 판단을 고치게 하는 구성 (TSegAgent) | [10장](10_FoundationModels.md), [13장](13_Trends2026.md) |
| voxelization | 점 좌표를 voxel 크기로 나눠 내림한 정수 좌표로 바꾸고 같은 칸의 점을 합치는 것 | [9장](09_TransformersSparseConv.md) |
| z-buffer | 렌더링에서 픽셀마다 가장 가까운 표면의 깊이를 기록한 버퍼. 가시성 판정에 씀 | [10장](10_FoundationModels.md) |
| zero-shot | 해당 작업 데이터로 가중치를 전혀 학습하지 않고 prompt만으로 쓰는 방식 | [10장](10_FoundationModels.md) |
| 가시성 검사 (visibility test) | vertex의 카메라 깊이를 z-buffer 값과 비교해 그 시점에서 보이는지 판정하는 것 | [10장](10_FoundationModels.md) |
| 감김 방향 (winding order) | face 꼭짓점을 적는 순서. 반시계면 법선이 바깥을 향하는 것이 관례 | [3장](03_MeshGeometry.md) |
| 강체 변환 (rigid transformation) | 모양을 바꾸지 않는 회전 + 이동. 치아 하나에 6개 숫자(6-DoF) | [12장](12_Downstream.md) |
| 거리 인식 투표 (distance-aware voting) | 점마다 치아 중심까지의 오프셋과 거리를 함께 예측하고, 예측 거리가 임계값보다 큰 점의 투표는 버린 뒤 남은 투표로 중심을 구하는 방법 (TSegNet) | [8장](08_ToothSegPipelines.md) |
| 견치 (canine) | 송곳니(3). 뾰족한 교두 1개 | [2장](02_FDINumbering.md) |
| 결손치 (missing tooth) | 빠졌거나 나지 않은 치아. 이웃 치아가 움직여 번호가 밀리는 원인 | [2장](02_FDINumbering.md) |
| 경계 변 (boundary edge) | 두 면이 공유하고 두 면의 라벨이 서로 다른 mesh 변 | [12장](12_Downstream.md) |
| 곡률 (curvature) | 표면이 휘는 정도. 바깥 법선 기준 볼록은 양, 오목은 음 | [3장](03_MeshGeometry.md) |
| 공간 채움 곡선 (space-filling curve) | 격자의 모든 칸을 한 줄로 지나가 순번이 가까우면 공간에서도 대체로 가까운 곡선 (Z-order, Hilbert) | [9장](09_TransformersSparseConv.md) |
| 공유 MLP (shared MLP) | 모든 점에 같은 가중치로 적용하는 MLP. 커널 크기 1인 1D 합성곱으로 구현 | [4장](04_PointNet.md) |
| 공초점 (confocal) | 초점 면을 움직이며 가장 선명해지는 위치를 깊이로 보는 측정 방식 | [1장](01_IOSData.md) |
| 과잉치 (supernumerary tooth) | 정상 개수보다 많은 치아. FDI 번호 칸이 없음 | [2장](02_FDINumbering.md) |
| 교두 (cusp) | 치아 씹는 면의 볼록한 봉우리 | [2장](02_FDINumbering.md) |
| 교정 셋업 (orthodontic setup) | 치아를 강체로 보고 치아마다 회전·이동을 정해 교정 후 배열을 계획하는 일 | [12장](12_Downstream.md) |
| 교합 스캔 (bite scan) | 다문 상태를 옆에서 스캔해 상악과 하악 파일의 상대 위치를 맞추는 스캔 | [1장](01_IOSData.md) |
| 교합면 (occlusal plane) | 위아래 치아가 맞물리는 면을 근사한 평면. 정렬 기준 축으로 씀 | [1장](01_IOSData.md) |
| 구강 스캐너 (Intraoral Scanner, IOS) | 입안을 광학적으로 훑어 치열 표면을 3D mesh로 만드는 장치. 그 결과물(스캔)도 IOS라고 부름 | [0장](00_Overview.md) |
| 구조광 (structured light) | 알려진 빛 패턴을 비추고 카메라에서 패턴이 밀린 양으로 깊이를 재는 방식 | [1장](01_IOSData.md) |
| 능동 스테레오 (active stereo) | 카메라 두 대로 삼각 측량하되, 대응점을 찾기 쉽게 무늬를 비춰 주는 방식 | [1장](01_IOSData.md) |
| 다시점 투표 lifting (multi-view voting lifting) | 여러 렌더링 시점의 2D mask 라벨을 픽셀–면 대응으로 mesh 면에 투표해 3D 라벨을 정하는 방법 | [13장](13_Trends2026.md) |
| 대구치 (molar) | 큰 어금니(6, 7, 8). 넓은 교합면과 교두 4~5개 | [2장](02_FDINumbering.md) |
| 대칭 함수 (symmetric function) | 인자 순서와 무관한 함수. 합, 평균, 최댓값 등 | [4장](04_PointNet.md) |
| 라벨 규칙 (annotation protocol) | 치은연, 접촉면, 보철·임플란트 처리처럼 주석자마다 다르기 쉬운 판단을 정해 둔 문서 | [11장](11_BenchmarksData.md) |
| 랜드마크 (landmark) | 치아 위 해부학적 기준점. Teeth3DS+는 Mesial, Distal, Cusp, Inner, Outer, Facial 6종 | [12장](12_Downstream.md) |
| 면적 가중 샘플링 (area-weighted sampling) | face를 면적에 비례한 확률로 골라 그 안에서 균일하게 점을 뽑는 mesh → point cloud 변환 | [3장](03_MeshGeometry.md) |
| 방향 손실 (direction loss) | 예측 offset과 정답 offset의 cosine에 음수를 붙인 손실 (PointGroup) | [7장](07_LossAndMetrics.md) |
| 번호 부여 (tooth labeling, numbering) | 분할된 치아마다 FDI 같은 치아 번호를 붙이는 일 | [0장](00_Overview.md) |
| 분리 손실 (separation loss) | 투표가 인접한 두 치아 중심 사이 애매한 곳에 모이지 않도록 하는 중심 검출 손실 (TSegNet) | [8장](08_ToothSegPipelines.md) |
| 브라켓 (bracket) | 교정 치료를 위해 치아에 붙이는 장치. 분할에서 치아로 오인되기 쉬움 | [1장](01_IOSData.md) |
| 비식별화 (de-identification) | 파일명·메타데이터에서 환자를 알아볼 수 있는 정보를 지우는 처리 | [14장](14_HandsOn.md) |
| 사분면 (quadrant) | 환자 기준 위·아래, 좌·우로 나눈 치열의 네 구역. 1 = 위 오른쪽부터 시계 방향 | [2장](02_FDINumbering.md) |
| 삼각 측량 (triangulation) | 떨어진 두 시점과 시차로 깊이를 계산하는 방법. `Z = f·b/d` | [1장](01_IOSData.md) |
| 상대 위치 인코딩 (relative position encoding) | 두 점의 좌표 차이를 MLP로 변환해 attention 가중치와 value에 더하는 위치 정보 | [9장](09_TransformersSparseConv.md) |
| 상악 / 하악 (maxilla / mandible) | 위턱 / 아래턱. IOS는 보통 따로 스캔해 파일 두 개로 저장 | [1장](01_IOSData.md) |
| 소구치 (premolar) | 작은 어금니(4, 5). 영구치에만 있음 | [2장](02_FDINumbering.md) |
| 손익분기 (break-even) | 두 작업 방식의 기대 비용이 같아지는 값. 예: 사전 라벨 수정 시간의 상한 | [13장](13_Trends2026.md) |
| 순서 등변 (permutation equivariance) | 입력 순서를 바꾸면 출력도 같은 방식으로 순서만 바뀌는 성질. 점별 분할 출력에 필요 | [4장](04_PointNet.md) |
| 순서 불변 (permutation invariance) | 입력 원소의 순서를 바꿔도 출력이 같은 성질. 점 집합 전체를 요약할 때 필요 | [4장](04_PointNet.md) |
| 스캔 단위 정답률 (TIR₌₁) | 한 스캔 안의 모든 치아 번호가 맞은 스캔의 비율 | [13장](13_Trends2026.md) |
| 시차 (disparity) | 같은 점이 두 시점(또는 프로젝터와 카메라)의 영상에서 어긋난 양 (픽셀) | [1장](01_IOSData.md) |
| 안전 여유 (safety margin) | 로봇 공구가 경계에서 떨어져야 하는 거리 h. 오차 예산으로 정함 | [12장](12_Downstream.md) |
| 역거리 가중 보간 (inverse distance weighted interpolation, IDW) | 가까운 k개 점의 값을 거리의 p제곱 역수로 가중 평균하는 보간 (PointNet++ 기본 k=3, p=2) | [4장](04_PointNet.md) |
| 역빈도 가중치 (inverse frequency weighting) | 드문 클래스에 개수의 역수에 비례하는 손실 가중치를 주는 방법 | [11장](11_BenchmarksData.md) |
| 열린 가장자리 (open border) | 면 하나에만 속한 mesh 변. 스캔 범위의 끝이며 치아 경계가 아님 | [12장](12_Downstream.md) |
| 오차 예산 (error budget) | 경계·정합·로봇 오차를 선형 합 또는 RSS로 합쳐 허용 여유를 정하는 계산 | [12장](12_Downstream.md) |
| 외부 테스트셋 (external test set) | 학습 데이터와 다른 기관·스캐너에서 모아 도메인 이동을 재는 테스트 데이터 | [11장](11_BenchmarksData.md) |
| 유치 (primary tooth) | 젖니. 사분면 5~8, 한 사분면에 5개, 소구치 없음 | [2장](02_FDINumbering.md) |
| 의미 분할 (semantic segmentation) | 점마다 클래스만 붙이는 분할. 같은 클래스의 여러 물체를 구분하지 않음 | [0장](00_Overview.md) |
| 이어 붙이기 (stitching) | 스캐너의 작은 3D 조각들을 겹치는 부분이 맞도록 정합해 하나의 모델로 합치는 과정 | [1장](01_IOSData.md) |
| 자기지도 사전학습 (self-supervised pretraining) | 라벨 없는 데이터로 backbone을 미리 학습하는 방법. Sonata는 자기증류 사용 | [13장](13_Trends2026.md) |
| 전역 attention (global attention) | 모든 토큰 쌍 사이에 attention을 계산하는 방식. 메모리와 계산이 N²에 비례 | [9장](09_TransformersSparseConv.md) |
| 전역 특징 (global feature) | 점별 특징을 대칭 함수(max-pool)로 모은 점 집합 전체의 요약 벡터 | [4장](04_PointNet.md) |
| 절치 (incisor) | 앞니. 중절치(1)와 측절치(2) | [2장](02_FDINumbering.md) |
| 점 예산 (point budget) | 모델에 넣으려고 mesh에서 뽑는 점의 개수. 예: ToothGroupNetwork 24,000 | [14장](14_HandsOn.md) |
| 정규화 (normalization) | 중심을 원점으로 옮기고 배율 s로 나눠 크기를 맞추는 전처리. s를 저장해 mm로 되돌림 | [3장](03_MeshGeometry.md) |
| 정밀도 (precision) | 같은 대상을 반복해 잴 때 결과끼리 얼마나 비슷한가 | [1장](01_IOSData.md) |
| 정보 유출 (data leakage) | 테스트 데이터의 정보가 학습에 섞여 점수가 실제보다 높게 나오는 현상 | [11장](11_BenchmarksData.md) |
| 정중선 (midline) | 얼굴과 치열을 좌우로 나누는 가운데 선. 좌우 판단의 기준 | [2장](02_FDINumbering.md) |
| 정합 (registration) | 두 3D 데이터(예: IOS와 CBCT)를 같은 좌표계로 맞추는 회전·이동을 찾는 일 | [0장](00_Overview.md) |
| 정확도 (accuracy) | 진도와 정밀도를 합친 개념 (ISO 5725) | [1장](01_IOSData.md) |
| 제3대구치 (third molar) | 사랑니(8). 없거나 일부만 나온 경우가 많아 데이터가 적음 | [2장](02_FDINumbering.md) |
| 좌우 반전 라벨 교환 (flip label remapping) | 좌우 반전 증강에서 FDI 사분면을 1↔2, 3↔4로 바꾸는 것 | [11장](11_BenchmarksData.md) |
| 좌우 반전 증강 (mirror augmentation) | mesh를 좌우로 뒤집어 데이터를 늘리는 증강. 라벨 사분면(1↔2, 3↔4)과 face 감김도 바꿔야 함 | [2장](02_FDINumbering.md) |
| 주석자 간 일치도 (inter-annotator agreement) | 같은 데이터를 여러 주석자가 독립적으로 라벨링했을 때 결과가 얼마나 일치하는지 재는 값 | [11장](11_BenchmarksData.md) |
| 주성분 분석 (principal component analysis, PCA) | 점 집합 공분산 행렬의 고유벡터로 점이 가장 넓게 퍼진 방향부터 축을 정하는 방법 | [12장](12_Downstream.md) |
| 직렬화 (serialization) | 3D 점을 정수 격자 좌표의 곡선 순번으로 정렬해 1차원 순서로 만드는 것 | [9장](09_TransformersSparseConv.md) |
| 진도 (trueness) | 여러 번 잰 결과의 평균이 실제 값에 얼마나 가까운가 | [1장](01_IOSData.md) |
| 총생 (crowding) | 치아가 겹치거나 돌아가 배열이 고르지 않은 상태 | [2장](02_FDINumbering.md) |
| 최원점 샘플링 (farthest point sampling, FPS) | 이미 고른 점에서 가장 먼 점을 반복해 골라 고르게 다운샘플하는 방법 | [14장](14_HandsOn.md) |
| 측지 거리 (geodesic distance) | 표면을 따라가는 최단 경로의 길이 | [3장](03_MeshGeometry.md) |
| 층화 분할 (stratified split) | 스캐너, 턱, 치아 수 같은 그룹마다 같은 비율로 나누는 분할 | [11장](11_BenchmarksData.md) |
| 치관 (crown) | 잇몸 위로 드러난 치아 부분. IOS에 찍히는 치아 영역 | [0장](00_Overview.md) |
| 치아 국소 좌표계 (tooth local frame) | 치아 중심을 원점으로, PCA 주축을 축으로 삼고 부호를 규칙으로 고정한 오른손 좌표계 | [12장](12_Downstream.md) |
| 치아별 crop (tooth proposal) | 검출한 치아 중심 주변의 n개 점 또는 반경 r 안의 점만 잘라 그 치아를 이진 분할하는 단계 | [8장](08_ToothSegPipelines.md) |
| 치열궁 (dental arch) | 치아가 늘어선 U자 모양 곡선. 번호 순서의 기준 | [0장](00_Overview.md) |
| 치열궁 순서 검사 (dental arch ordering) | 환자 오른쪽에서 왼쪽으로 정렬한 치아 번호의 부호 있는 위치가 계속 증가하는지 보는 검사 | [2장](02_FDINumbering.md), [8장](08_ToothSegPipelines.md) |
| 치은 경계 (gingival margin) | 치아가 잇몸으로 들어가는 선. 분할 결과에서 치아 라벨과 잇몸 라벨(0) 면이 맞닿은 변을 이은 폴리라인 | [12장](12_Downstream.md) |
| 퇴화 삼각형 (degenerate face) | 면적이 0이거나 거의 0인 삼각형. 법선 계산을 망쳐 전처리에서 제거 | [1장](01_IOSData.md) |
| 투표 (vote) | 점 좌표에 예측 오프셋을 더해 얻은 "내 치아의 중심은 여기"라는 추정 위치 | [8장](08_ToothSegPipelines.md) |
| 폴리라인 (polyline) | 점들을 순서대로 이은 꺾은선. 경계 변을 끝점으로 이어 만듦 | [12장](12_Downstream.md) |
| 해시 테이블 (hash table) | 키(voxel 정수 좌표)로 값(특징 행 번호)을 평균 상수 시간에 찾는 자료구조 | [9장](09_TransformersSparseConv.md) |
| 헝가리안 알고리즘 (Hungarian algorithm) | 거리 행렬에서 총 비용이 최소인 1:1 짝을 찾는 방법. 챌린지 평가 코드의 중심 매칭에 쓰임 | [14장](14_HandsOn.md) |
| 혼동 행렬 (confusion matrix) | 정답 클래스 a를 b로 예측한 개수를 모은 표 | [7장](07_LossAndMetrics.md) |
| 혼합치열 (mixed dentition) | 유치와 영구치가 함께 있는 시기의 치열 | [2장](02_FDINumbering.md) |
| 환자 단위 분할 (patient-level split) | 한 환자의 모든 스캔이 학습·검증·테스트 중 한쪽에만 들어가도록 나누는 것 | [11장](11_BenchmarksData.md) |
