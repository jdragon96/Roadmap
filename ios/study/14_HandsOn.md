# 14장. 실습 로드맵

> **이 장의 목표**: 이 장을 다 읽으면 Teeth3DS를 라이선스 조건을 지키며 받고, mesh와 라벨을 불러와 확인하고, 공개 베이스라인 하나를 돌려 챌린지 평가 스크립트로 채점하고, 우리 스캐너 export를 같은 형식으로 바꿔 평가하는 4~6주 계획을 세울 수 있습니다. 점 개수 예산과 GPU 메모리를 미리 계산해 어떤 모델을 어떤 GPU에서 돌릴지도 판단할 수 있습니다.
>
> **선수 장**: [7장 손실 함수와 평가 지표](07_LossAndMetrics.md), [11장 벤치마크와 데이터](11_BenchmarksData.md), [13장 2026 최신 동향](13_Trends2026.md) · **소요 시간**: 약 40분 (실습 자체는 4~6주) · **난이도**: ★★☆

이 장의 저장소·패키지·라이선스 정보는 2026-12-10에 GitHub API, PyPI, OSF API로 직접 확인한 것입니다. 저장소는 바뀔 수 있으니 받기 전에 다시 확인하세요. 라이선스 설명은 법률 자문이 아니며, 제품에 쓰기 전에는 법무 검토를 받아야 합니다.

## 0. 먼저 풀어 보기

**문제 0-1.** 꼭짓점 120,000개짜리 치열 mesh를 점 24,000개로 줄여 모델에 넣습니다. 점 사이 평균 간격은 대략 몇 배가 될까요? (힌트: 같은 넓이에 점이 1/5로 줄어듭니다.)

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

약 √5 ≈ 2.24배입니다. 넓이 A에 점 N개가 고르게 있으면 간격은 `sqrt(A/N)`에 비례하므로, N이 1/5이 되면 간격은 √5배가 됩니다(예제 5-1). 치은 경계 위치도 그만큼 거칠게 표현됩니다.

</details>

**문제 0-2.** README에 "TSA는 치아 instance별 F1의 평균"이라고 적힌 평가 스크립트가 있습니다. 이 설명만 믿고 우리 결과를 논문 수치와 비교해도 될까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

코드를 먼저 읽어야 합니다. 3DTeethSeg'22 평가 코드의 TSA 함수는 치아 ID를 모두 1로 바꾼 뒤 치아/잇몸 **이진** 분류에 `f1_score(average='micro')`를 적용합니다. README 설명과 다른 값이 나옵니다(3.4절, 연습문제 8-3).

</details>

## 1. 한 장으로 보기

```mermaid
flowchart LR
    L["0. 라이선스 확인<br/>CC BY-NC-ND, 코드 LICENSE"] --> D["1. Teeth3DS 받기<br/>OSF 7개 파트 + split"]
    D --> V["2. 불러오기와 확인<br/>꼭짓점 수 = 라벨 길이"]
    V --> B["3. 베이스라인 실행<br/>ToothGroupNetwork 등"]
    B --> E["4. 평가<br/>calculate_metrics + mIoU + 경계 mm"]
    E --> O["5. 우리 스캐너 export<br/>단위, 정렬, 이름, JSON"]
    O --> E2["자체 테스트셋 평가<br/>TIR=1, 경계 거리"]
    E2 --> N["다음 단계 결정<br/>13장 전략"]
```

## 2. 직관

**비유: 남의 레시피로 요리 대회 연습하기.** 공개 데이터(재료), 공개 코드(레시피), 평가 스크립트(심사 기준)를 받아 같은 요리를 재현해 보고, 그다음 우리 주방(스캐너)의 재료로 다시 만들어 봅니다.

- **맞는 부분**: 재현부터 해야 우리 재료에서 맛이 떨어졌을 때 원인이 재료(도메인)인지 조리(설정)인지 구분할 수 있습니다.
- **틀리는 부분**: 레시피는 대개 자유롭게 쓸 수 있지만, 여기서는 재료(Teeth3DS, CC BY-NC-ND)와 레시피(LICENSE 없는 저장소)에 **사용 조건**이 붙어 있습니다. 연습(연구)은 되어도 그 결과를 팔 수(제품)는 없을 수 있습니다. 또 심사 기준표(README)와 실제 심사(코드)가 다를 수 있습니다.

**정확한 정의로 돌아오면**: 실습 로드맵의 목표는 (1) 공개 벤치마크에서 논문 수치를 **재현**해 파이프라인을 검증하고, (2) 같은 파이프라인을 **우리 데이터**에 적용해 도메인 차이를 측정하고, (3) 그 과정에서 라이선스상 제품 경로에 쓸 수 있는 것과 없는 것을 구분하는 것입니다.

## 3. 개념 설명

### 3.1 1단계: Teeth3DS 받기

- **왜 필요한가**: IOS 치아 분할의 공개 표준 데이터입니다. 1,800 스캔(900명), 치아 23,999개에 꼭짓점 단위 FDI 라벨이 있습니다([Teeth3DS 리뷰](../2022/2022_BenHamadou_Teeth3DS.md), [11장](11_BenchmarksData.md)).
- **무엇인가 (확인한 사실)**:
  - 위치: [OSF 프로젝트 xctdy](https://osf.io/xctdy/) "Teeth3DS+". 2026-12-10 OSF API 기준 하위 구성 요소는 `data_part_1`~`data_part_7`(7개), `3DTeethLand_landmarks_annotation`, `Teeth3DS_sample`이고, 루트에 `Teeth3DS_train_test_split`, `3DTeethSeg22_challenge_train_test_split`, `3DTeethLand_challenge_train_test_split` 폴더와 `license.txt`가 있습니다. 챌린지 README는 "6개 파트"라고 적고 있어 현재 OSF(7개)와 다릅니다. 받을 때 파트 수를 다시 확인하세요.
  - 라이선스: `license.txt`는 **CC BY-NC-ND 4.0** 전문입니다. 챌린지 README는 상업 연구, 상업 AI 모델의 학습·평가, 제품 통합에는 별도 상업 라이선스가 필요하다고 적고 문의처로 contact@udini.ai를 줍니다.
  - 형식: 스캔은 OBJ, 라벨은 같은 이름의 JSON입니다. JSON에는 `id_patient`, `jaw`, `labels`(FDI 번호), `instances`(치아 ID)가 있고, 두 배열 길이는 OBJ 꼭짓점 수와 같으며 0은 잇몸입니다([챌린지 저장소](https://github.com/abenhamadou/3DTeethSeg_MICCAI_Challenges)).
  - split: 챌린지 split과 Teeth3DS 공식 split 두 가지가 있습니다. 논문 수치와 비교할 때는 어느 split인지부터 맞춥니다.
- **어떻게 하나**:
  1. 팀 안에서 용도(내부 연구인지, 제품 개발인지)를 먼저 정하고 기록합니다. 제품 개발이면 받기 전에 Udini에 문의합니다.
  2. OSF에서 모든 `data_part`와 split 폴더를 받아 같은 폴더 구조로 합칩니다.
  3. 대안: PyTorch Geometric의 `torch_geometric.datasets.Teeth3DS`(패키지 `torch-geometric`, MIT)는 `split`으로 `"Teeth3DS"`, `"3DTeethSeg22_challenge"`, `"3DTeethLand_challenge"`를 받고, `num_samples`(기본 30,000)개 점을 mesh에서 뽑습니다. 소스 코드상 7개 파트와 랜드마크 zip을 모두 내려받습니다.
  4. 받은 직후 스캔 수, 턱별 치아 수, 꼭짓점 수 분포를 다시 세어 논문 표(1,800 스캔, 23,999 치아)와 맞는지 확인합니다.

### 3.2 2단계: 불러오기와 확인

- **왜 필요한가**: 라벨은 **꼭짓점 순서**에 붙어 있습니다. 불러오는 도구가 꼭짓점을 합치거나 순서를 바꾸면 라벨이 엉뚱한 점에 붙는데, 오류 없이 조용히 일어납니다.
- **무엇인가**: Python에서 mesh는 보통 [trimesh](https://github.com/mikedh/trimesh)(PyPI `trimesh`, MIT, 2026-12 기준 5.2.4)나 [Open3D](https://github.com/isl-org/Open3D)(PyPI `open3d`, MIT, 0.20.0, Python 3.10 이상)로 읽습니다.
- **어떻게 하나**: 아래는 최소 코드입니다. **이 학습 환경에는 두 패키지가 없어 실행하지 않았습니다.** API는 각 라이브러리 문서 기준이니 처음 돌릴 때 출력과 assert를 꼭 확인하세요.

```python
# pip install trimesh   (시각화 창이 필요하면 open3d도)
import json, numpy as np, trimesh

mesh = trimesh.load("00OMSZGW_lower.obj", process=False)   # process=False: 꼭짓점 병합·재정렬 금지
gt = json.load(open("00OMSZGW_lower.json"))
labels = np.array(gt["labels"]); inst = np.array(gt["instances"])
assert len(labels) == len(mesh.vertices) == len(inst)       # 라벨과 꼭짓점 1:1 확인
print(gt["jaw"], len(mesh.vertices), sorted(set(labels) - {0}))
print(mesh.bounds)                                          # 좌표 범위: 단위(mm인지) 확인

rng = np.random.default_rng(0)
palette = rng.integers(0, 255, size=(49, 3))                # FDI 번호 0~48 색
colors = np.c_[palette[labels], np.full(len(labels), 255)]
mesh.visual.vertex_colors = colors.astype(np.uint8)
mesh.export("colored_lower.ply")                            # MeshLab 등으로 열어 보기

# Open3D로 창 띄우기 (선택)
# import open3d as o3d
# m = o3d.io.read_triangle_mesh("00OMSZGW_lower.obj")
# assert len(m.vertices) == len(labels)                     # OBJ 읽기에서 꼭짓점 수가 바뀌지 않았는지
# m.vertex_colors = o3d.utility.Vector3dVector(palette[labels] / 255.0)
# o3d.visualization.draw_geometries([m])
```

확인할 것: (1) assert가 통과하는가, (2) 좌표 범위가 치열 크기(수십 mm 수준)와 맞는가, (3) 색칠한 결과에서 FDI 번호가 좌우·상하로 맞게 배치되는가([2장](02_FDINumbering.md)).

### 3.3 3단계: 공개 베이스라인 실행

- **왜 필요한가**: 공개 코드로 논문 수치를 비슷하게 재현해야 우리 파이프라인(데이터 로딩, 평가)이 맞다는 것을 믿을 수 있습니다.
- **무엇인가 (2026-12-10 GitHub API·README 확인)**:

| 저장소 | 코드 라이선스 | 가중치 | 입력과 환경 | 비고 |
| --- | --- | --- | --- | --- |
| [ToothGroupNetwork](https://github.com/limhoyeon/ToothGroupNetwork) (챌린지 1위 CGIP) | **LICENSE 없음** | Google Drive 체크포인트(60 epoch), `challenge_branch`에 챌린지 제출본 | FPS로 24,000점, batch 1, GPU 최소 11 GB, PyTorch 1.7.1·CUDA 11.0 Docker에서 시험 | 축 정렬 필요(README: Y축이 뒤쪽, 상·하악 z 방향 동일). 파일명 `케이스_upper.obj` 형식. 평가·시각화 `eval_visualize_results.py` 포함 |
| [MeshSegNet](https://github.com/Tai-Hsien/MeshSegNet) | MIT (LICENSE 첫 줄에 제목이 있어 GitHub API는 "Other"로 표시, 본문은 MIT) | 현재 기본 제공은 Teeth3DS로 학습한 iMeshSegNet 체크포인트 | mesh cell 입력 | 체크포인트는 Teeth3DS 라이선스를 따른다고 README 명시([리뷰](../2020/2020_Lian_MeshSegNet.md)) |
| [TSegFormer](https://github.com/huiminxiong/TSegFormer) | MIT | 없음 | 10,000점 | 데이터 로더가 자체 형식을 가정하므로 Teeth3DS용으로 고쳐야 함([리뷰](../2023/2023_Xiong_TSegFormer.md)) |
| [3DTeethSAM](https://github.com/Crisitofy/3DTeethSAM) | **LICENSE 없음** | Google Drive (SAM2.1 Hiera-L 원본 + 3DTeethSAM) | Python 3.10, pytorch3d, 원 해상도 mesh 렌더링 | SAM2는 Apache-2.0([리뷰](../2026/2026_Lu_3DTeethSAM.md)) |
| [TSegAgent](https://github.com/znshje/TSegAgent) | Apache-2.0 | 자체 가중치 없음. SAM3 가중치 접근 승인 필요(SAM License) | Python 3.12+, PyTorch 2.7+, CUDA 12.6+, OpenGL | `OPENAI_API_KEY` 또는 `ARK_API_KEY` 필요. `--disable-gpt`로 번호 없이 실행 가능. `test_teeth3ds.py`가 공식 split testing 목록으로 평가([리뷰](../2026/2026_TSegAgent.md)) |
| [CrossTooth](https://github.com/XiShuFan/CrossTooth_CVPR2025) | **LICENSE 없음** | 점 특징 단독 모델만 | - | 이미지 융합 전체 학습 코드는 미공개([리뷰](../2025/2025_CrossTooth.md)) |
| [Pointcept](https://github.com/Pointcept/Pointcept) · [LitePT](https://github.com/prs-eth/LitePT) | MIT · MIT | Sonata 등 공개 가중치는 별도 라이선스(Sonata는 CC BY-NC 4.0) | spconv, (선택) FlashAttention | 범용 backbone. Teeth3DS용 설정은 직접 작성 |

- **어떻게 하나**: 첫 베이스라인은 **체크포인트와 추론 코드가 모두 있는 ToothGroupNetwork**가 가장 빠릅니다(내부 연구용). 단 LICENSE가 없으므로 코드를 사내 제품 저장소에 복사하지 않고, 결과 재현과 비교용으로만 씁니다. 라이선스가 명확한 경로를 원하면 MIT인 MeshSegNet·TSegFormer를 Teeth3DS split으로 다시 학습합니다. 이때 학습한 가중치도 Teeth3DS 라이선스를 따른다는 점은 같습니다.

### 3.4 4단계: 평가 스크립트를 읽고 쓰기

- **왜 필요한가**: 지표 이름이 같아도 구현이 다르면 숫자를 비교할 수 없습니다. 평가 코드는 README가 아니라 **코드**가 정의입니다.
- **무엇인가 (챌린지 저장소 `evaluation/evaluation.py`를 2026-12-10에 직접 읽은 결과)**:
  - 의존성: NumPy, scikit-learn, SciPy, 같은 폴더의 `jsonloader` 모듈. 저장소에 LICENSE 파일은 없습니다.
  - `__main__` 블록은 Grand Challenge Docker용입니다. `/input/predictions.json`과 비공개 정답 pickle(`ground_truth_private_testset.pkl`)을 읽으므로 **그대로는 로컬에서 돌지 않습니다.** 대신 `calculate_metrics(gt_label_dict, pred_label_dict)`를 직접 부릅니다. 정답 dict에는 `instances`, `labels`와 함께 꼭짓점 배열 `mesh_vertices`가 있어야 합니다.
  - **TSA**: 정답·예측 instance에서 0이 아닌 값을 모두 1로 바꾼 뒤 `f1_score(..., average='micro')`를 계산합니다. scikit-learn 문서의 정의상 모든 클래스를 포함한 micro 평균은 정확도와 같으므로, 실제로는 **치아/잇몸 꼭짓점 이진 정확도**입니다. README의 "치아 instance별 F1 평균"과 다릅니다. (이 환경에는 scikit-learn이 없어 동일성은 문서 정의와 NumPy 손계산으로 확인했습니다.)
  - **매칭**: 정답과 예측 치아 중심 사이 거리 행렬에 헝가리안 알고리즘(`linear_sum_assignment`)을 써서 1:1로 짝짓습니다. README의 "가장 가까운 예측 중심"과 다릅니다.
  - **치아 크기**: `compute_tooth_size`는 축마다 `sqrt(Σ(x − c)²)`를 계산한 3차원 벡터를 돌려줍니다. 표준편차가 아니라 제곱합의 제곱근이라 **꼭짓점 수가 많을수록 커지고**, TLA·TIR의 정규화 거리가 그만큼 작아집니다(연습문제 8-4).
  - 예측 instance 하나에 FDI 라벨이 둘 이상 섞여 있으면 그 instance 전체를 잇몸(0)으로 바꿉니다.
  - 턱마다 TLA를 구해 `exp(−TLA)`로 바꾼 뒤 평균하고, 최종 score는 `exp(−TLA)`, TSA, TIR의 산술 평균입니다.
  - **mIoU와 경계 지표는 없습니다.** [7장](07_LossAndMetrics.md)의 정의로 직접 구현하고, 치은 경계 거리(mm)는 [12장](12_Downstream.md)의 경계 추출로 계산합니다.
- **어떻게 하나**: 평가 스크립트를 수정하지 말고 감싸는 함수를 따로 만들어 (1) 공식 구현 그대로의 TSA·TLA·TIR, (2) 우리가 정의한 instance별 F1, mIoU, TIR₌₁, 경계 거리를 함께 보고합니다. 논문과 비교할 때는 그 논문이 어떤 구현을 썼는지 밝힙니다.

### 3.5 5단계: 우리 스캐너 export에 적용하기

- **왜 필요한가**: 공개 데이터 결과는 우리 환자(성인, 결손치, 보철)와 우리 스캐너에서 그대로 유지되지 않습니다. TSegAgent 표에서 지도학습 3D 모델의 mIoU는 도메인이 바뀌자 절반 이하로 떨어졌습니다([13장](13_Trends2026.md) 연습문제 8-5).
- **무엇인가 (바꿔야 할 것)**:

| 항목 | 확인할 것 | 방법 |
| --- | --- | --- |
| 파일 형식 | STL은 면마다 꼭짓점을 따로 저장해 공유 꼭짓점이 없음. PLY·OBJ는 공유 | STL이면 꼭짓점 병합 후 OBJ로 저장. 병합 뒤 꼭짓점 수 기록 |
| 단위 | OBJ·STL에는 단위 정보가 없음 | bounding box 크기가 수십 mm 수준인지 확인. 0.0x 수준이면 m로 저장된 것 |
| 좌표 정렬 | 모델마다 기대하는 방향이 다름 | ToothGroupNetwork README의 축 규칙을 따르거나, 교합면 PCA로 정렬([12장](12_Downstream.md)) |
| 상·하악 분리 | Teeth3DS는 턱마다 파일 하나 | 교합 상태로 함께 export되면 분리 |
| 파일명·폴더 | `케이스_upper.obj` / `케이스_lower.obj` 형식 | 환자 ID 대신 무작위 ID 사용(비식별화) |
| 라벨 형식 | 평가 코드 재사용을 위해 같은 JSON | `labels`, `instances` 배열 길이 = 꼭짓점 수 |
| 특이 구조 | 스캔바디, 브래킷, 보철, 결손 | 별도 태그로 기록해 결과를 층화 |

- **어떻게 하나**: 처음에는 20~30건만 변환해 라벨링하고, 라벨 시간을 기록합니다([13장](13_Trends2026.md) 예제 5-2의 실측값). 결과는 TSA·TIR뿐 아니라 TIR₌₁, 치은 경계 거리, 치아 누락률로 봅니다.

**라이선스 점검표**

| 항목 | 내부 연구 | 제품 개발 | 확인 방법 |
| --- | --- | --- | --- |
| Teeth3DS 데이터 | 비상업 연구로 가능 | Udini 상업 라이선스 필요 | OSF `license.txt`, 챌린지 README |
| Teeth3DS로 학습한 공개 가중치 | 연구 비교용 | 데이터 라이선스 문제가 따라옴 | 각 README |
| LICENSE 없는 저장소 (ToothGroupNetwork, 3DTeethSAM, CrossTooth, 평가 스크립트) | 개인 재현 정도로 제한. 사내 재배포 전 저자 문의 | 사용 불가로 간주, 저자 허락 필요 | GitHub `license: null` |
| MIT·Apache-2.0 코드 (MeshSegNet, TSegFormer, TSegAgent, Pointcept, LitePT, SAM2) | 가능 | 가능 (고지 의무 준수) | LICENSE 파일 |
| SAM3 가중치 | 접근 승인 후 | SAM License 조건 법무 검토 | sam3 저장소 LICENSE |
| 외부 VLM API | 개인정보·IRB 확인 | 사내 규정 확인, 대체 로컬 모델 검토 | 내부 규정 |
| 비상업 가중치 (Sonata 등) | 가능 | 불가 | 가중치 라이선스 표기 |

### 3.6 주간 계획

```mermaid
timeline
    title 6주 실습 계획
    1주 : 라이선스 용도 결정 : Teeth3DS 받기 : 불러오기와 통계 재집계
    2주 : ToothGroupNetwork 추론 : calculate_metrics 감싸기 : mIoU와 TIR=1 구현
    3주 : MIT 코드 하나 재학습 : 점 예산과 메모리 확인
    4주 : TSegAgent disable-gpt 또는 3DTeethSAM 추론 : zero-shot 사전 라벨
    5주 : 우리 스캐너 export 20-30건 변환 : 라벨링 시간 측정
    6주 : 자체 테스트셋 평가 : 경계 거리 mm : 다음 단계 결정
```

| 주 | 목표 | 산출물 | 완료 기준 |
| --- | --- | --- | --- |
| 1 | 용도 결정, 데이터 받기, 불러오기 | 라이선스 결정 메모, 데이터 통계표 | 1,800 스캔과 23,999 치아 재집계 일치, 꼭짓점 수 = 라벨 길이 |
| 2 | 베이스라인 추론과 평가 | 예측 JSON, 평가 래퍼 | Teeth3DS 테스트 split에서 공개 수치와 비슷한 TSA·TIR (차이가 크면 split·정렬 점검) |
| 3 | 라이선스가 명확한 코드 재학습 | 학습 로그, 체크포인트 | 같은 평가 래퍼로 점수 산출, GPU 메모리 실측 |
| 4 | foundation model 경로 시험 | 사전 라벨, 실패 사례 모음 | SAM3 승인·외부 API 규정 확인 후 실행 |
| 5 | 자체 데이터 변환·라벨링 | 변환 스크립트, 라벨 JSON 20~30건 | 단위·정렬·이름 규칙 통과, 라벨 시간 기록 |
| 6 | 자체 데이터 평가와 결정 | 보고서 | 공개 데이터 대비 하락폭, TIR₌₁, 경계 mm, 다음 단계 제안([13장](13_Trends2026.md) 8-6) |

4~5주로 줄이려면 3주차(재학습)를 건너뛰고 4주차와 합칩니다.

## 4. 수식

**식 1. 표면적, 점 간격, 다운샘플 배율**

$$
A = \frac{N_v}{\rho}, \qquad s \approx \sqrt{\frac{A}{N_p}}, \qquad r = \frac{N_v}{N_p}
$$

**식 2. 메모리 어림**

$$
M_{\text{feat}} = N_p\, C\, b, \qquad M_{\text{attn}} = N_p^{2}\, b
$$

**식 3. 챌린지 코드의 TSA (치아/잇몸 이진 정확도)**

$$
\mathrm{TSA}_{\text{code}} = \frac{1}{|V|}\sum_{i \in V} \mathbb{1}\big[\,(g_i \neq 0) = (q_i \neq 0)\,\big]
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `N_v` | 원본 mesh 꼭짓점 수 | 개 |
| `N_p` | 모델에 넣는 점 수 (점 예산) | 개 |
| `rho` | 점 밀도 | pts/mm² |
| `A` | 스캔 표면적 | mm² |
| `s` | 평균 점 간격 | mm |
| `r` | 다운샘플 배율 | 배 |
| `C` | 점마다 특징 채널 수 | 개 |
| `b` | 숫자 하나의 바이트 수 (float32 = 4, int64 = 8) | B |
| `M_feat, M_attn` | 특징 한 층, 전체 점 쌍 attention 행렬 하나의 메모리 | B |
| `V` | 꼭짓점 집합 (공통 기호) | - |
| `g_i, q_i` | i번째 꼭짓점의 정답, 예측 instance ID (0 = 잇몸) | 정수 |

**말로 풀면**:

- 식 1: 점이 표면에 고르게 퍼져 있다고 보면 점 하나가 차지하는 넓이는 `A/N`이고, 그 한 변이 평균 간격입니다. 점을 r배 줄이면 간격은 `sqrt(r)`배 넓어집니다. 실제 FPS나 mesh 간소화는 균일하지 않으므로 어림값입니다.
- 식 2: 특징 메모리는 점 수에 비례하지만, 모든 점 쌍에 attention을 하면 점 수의 제곱에 비례합니다. 그래서 IOS 모델은 지역 attention이나 sparse conv를 씁니다([9장](09_TransformersSparseConv.md)).
- 식 3: 꼭짓점마다 "치아인가 잇몸인가"가 맞았는지만 셉니다. 치아끼리 경계를 바꿔 칠해도, 번호를 틀려도 TSA는 떨어지지 않습니다.

## 5. 손으로 풀어 보는 예제

**예제 5-1. 점 예산과 점 간격**

우리 스캐너가 한 턱에 꼭짓점 120,000개를 export한다고 **가정**합니다. 점 밀도는 Teeth3DS 논문이 밝힌 스캐너 범위 30~80 pts/mm²를 씁니다.

1. 표면적: `A = 120,000 / 30 = 4,000 mm²`, `120,000 / 80 = 1,500 mm²`
2. 원본 간격: `1 / sqrt(30) = 0.1826 mm`, `1 / sqrt(80) = 0.1118 mm`
3. ToothGroupNetwork 예산 24,000점: 배율 `r = 120,000 / 24,000 = 5`
4. 간격: `sqrt(1,500 / 24,000) = sqrt(0.0625) = 0.25 mm`, `sqrt(4,000 / 24,000) = sqrt(0.16667) = 0.4082 mm`
5. TSegFormer 예산 10,000점: `r = 12`, 간격 `sqrt(0.15) = 0.3873` ~ `sqrt(0.4) = 0.6325 mm`

24,000점에서 점 간격이 0.25~0.41 mm이면, 라벨이 바뀌는 경계의 위치도 대략 그 절반(0.12~0.2 mm) 정도의 불확실성을 갖고 표현된다고 어림할 수 있습니다. 그래서 상위 방법은 원본 꼭짓점으로 라벨을 되돌린 뒤 경계 근처를 다시 다룹니다(CGIP의 경계 재표본화, [8장](08_ToothSegPipelines.md)).

```mermaid
xychart-beta
    title "점 예산별 평균 점 간격 (밀도 30 pts/mm2, 꼭짓점 120,000 가정)"
    x-axis ["10,000", "16,000", "24,000", "30,000", "32,768"]
    y-axis "간격 (mm)" 0 --> 0.7
    bar [0.6325, 0.5000, 0.4082, 0.3651, 0.3494]
```

**예제 5-2. GPU 메모리 어림**

점 24,000개, 특징 256채널, float32입니다.

1. 특징 한 층: `24,000 × 256 × 4 = 24,576,000 B = 23.44 MiB`
2. kNN 이웃 인덱스(k = 16, int64): `24,000 × 16 × 8 = 3,072,000 B = 2.93 MiB`
3. 전체 점 쌍 attention 행렬 하나: `24,000² × 4 = 2,304,000,000 B = 2.146 GiB`
4. 점을 10,000개로 줄이면 attention 행렬은 `10,000² × 4 B = 0.373 GiB`

특징 몇 층은 수십 MiB라 문제가 없지만, 전체 attention은 head 하나·층 하나에 2 GiB가 넘습니다. 실제 사용량은 역전파용 중간값, batch 크기, 구현에 따라 훨씬 커지므로 이 어림은 **하한**입니다. ToothGroupNetwork README가 batch 1에 GPU 최소 11 GB를 요구하는 것도 이런 이유입니다.

## 6. 코드로 확인

```python
import numpy as np

# (1) 점 밀도와 표면적: 한 턱 export의 꼭짓점 수는 가정값
N_v = 120_000                              # 가정: 우리 스캐너 한 턱 꼭짓점 수
rho = np.array([30.0, 80.0])               # Teeth3DS 점 밀도 범위 (pts/mm^2)
A = N_v / rho                              # 표면적 (mm^2)
print(A, np.round(1 / np.sqrt(rho), 4))    # [4000. 1500.] [0.1826 0.1118]

# (2) 모델별 점 예산으로 FPS 했을 때 평균 점 간격 sqrt(A / N_p)
budgets = {"TSegFormer": 10_000, "TSegNet": 16_000, "ToothGroupNet": 24_000,
           "PyG default": 30_000, "IGIP": 32_768}
for name, N_p in budgets.items():
    s = np.sqrt(A / N_p)                   # [밀도 30일 때, 80일 때]
    print(f"{name:13s} {N_p:6d} x{N_v / N_p:5.2f} {s[1]:.4f}-{s[0]:.4f} mm")
# TSegFormer     10000 x12.00 0.3873-0.6325 mm
# TSegNet        16000 x 7.50 0.3062-0.5000 mm
# ToothGroupNet  24000 x 5.00 0.2500-0.4082 mm
# PyG default    30000 x 4.00 0.2236-0.3651 mm
# IGIP           32768 x 3.66 0.2140-0.3494 mm

# (3) 메모리 (float32 = 4 B, int64 = 8 B), 점 24,000개 기준
N, C, k = 24_000, 256, 16
feat = N * C * 4                           # 점마다 256채널 특징 한 층
knn = N * k * 8                            # kNN 이웃 인덱스
attn = N * N * 4                           # 전체 점 쌍 attention 행렬 1개
print(round(feat / 2**20, 2), round(knn / 2**20, 2), round(attn / 2**30, 3))
# 23.44 2.93 2.146   (MiB, MiB, GiB)
print(round(10_000**2 * 4 / 2**30, 3))      # 0.373  (점 10,000개면 GiB)
```

출력은 예제 5-1의 표면적·간격(24,000점에서 0.25~0.4082 mm)과 예제 5-2의 23.44 MiB, 2.93 MiB, 2.146 GiB, 0.373 GiB와 같습니다. 점 예산 출처는 TSegFormer 10,000([리뷰](../2023/2023_Xiong_TSegFormer.md)), TSegNet 16,000([리뷰](../2020/2020_Cui_TSegNet.md)), ToothGroupNetwork 24,000(`preprocess_data.py`), PyG 기본값 30,000(`num_samples`), IGIP 32,768([3DTeethSeg'22 리뷰](../2023/2023_BenHamadou_3DTeethSeg22.md))입니다.

**실제로는 이렇게**: 실제 GPU 사용량은 `torch.cuda.max_memory_allocated()`로 한 batch를 돌려 재고, 위 어림과 비교해 batch 크기를 정합니다. 우리 스캐너의 실제 꼭짓점 수와 표면적은 3.2절 코드로 몇 건 열어 `len(mesh.vertices)`와 `mesh.area`로 바로 잴 수 있습니다.

## 7. 자주 하는 오해

- ❌ **오해**: 공개 데이터와 공개 코드면 회사에서 마음대로 써도 된다.
  ✅ **실제**: Teeth3DS는 CC BY-NC-ND 4.0이고, LICENSE 파일이 없는 저장소는 기본 저작권이 적용됩니다. 그 데이터로 학습한 가중치도 데이터 조건을 따라옵니다(3.5절 점검표).
- ❌ **오해**: 평가 스크립트 README의 지표 설명이 곧 구현이다.
  ✅ **실제**: 챌린지 코드의 TSA는 치아/잇몸 이진 정확도이고, 매칭은 헝가리안, 치아 크기는 꼭짓점 수에 따라 커지는 값입니다(3.4절). 코드를 읽고 무엇을 재는지 확인한 뒤 비교합니다.
- ❌ **오해**: mesh를 불러오면 꼭짓점 순서는 파일 그대로다.
  ✅ **실제**: 도구가 중복 꼭짓점을 합치거나 순서를 바꿀 수 있습니다. trimesh는 `process=False`로 불러오고, 어느 도구든 꼭짓점 수와 라벨 길이를 assert로 확인합니다.
- ❌ **오해**: 점을 많이 줄여도 분할 결과를 원본에 되돌리면 그만이다.
  ✅ **실제**: 24,000점이면 점 간격이 0.25~0.41 mm로 넓어져, 최근접 점으로 라벨을 되돌리면 경계가 그만큼 거칠어집니다(예제 5-1). 경계가 중요하면 경계 근처를 다시 표본화하거나 원 해상도에서 정제합니다.
- ❌ **오해**: Teeth3DS에서 재현되면 우리 데이터에서도 된다.
  ✅ **실제**: 공개 데이터는 소아·교정 위주입니다. 자체 성인 테스트셋에서 따로 재야 하고, 단위·축 정렬이 다르면 모델이 아예 다른 입력을 보게 됩니다.

## 8. 연습문제

**문제 8-1 (★).** 3DTeethSeg'22 평가 스크립트 `evaluation.py`를 로컬에서 `python evaluation.py`로 바로 실행하면 왜 동작하지 않나요? 어떻게 써야 하나요?

<details><summary>정답과 풀이</summary>

`__main__` 블록이 Grand Challenge Docker 환경을 가정해 `/input/predictions.json`과 비공개 정답 pickle(`ground_truth_private_testset.pkl`)을 읽기 때문입니다. 로컬에서는 `calculate_metrics(gt_label_dict, pred_label_dict)`를 직접 부르고, 정답 dict에 `instances`, `labels`, `mesh_vertices`(꼭짓점 좌표 배열)를 넣어 줍니다. scikit-learn과 SciPy도 설치해야 합니다.

</details>

**문제 8-2 (★).** 우리 스캐너에서 export한 STL의 bounding box 크기가 (0.031, 0.062, 0.018)로 나왔습니다. 무엇을 의심하고 어떻게 고치나요? STL이라서 추가로 해야 할 일은 무엇인가요?

<details><summary>정답과 풀이</summary>

- 치열 크기가 수십 mm 수준이어야 하는데 값이 0.0x이므로 **m 단위**로 저장된 것을 의심합니다. 1000을 곱하면 (31, 62, 18) mm로 치열 크기와 맞습니다. 모델과 평가(TLA, 경계 거리 mm)가 모두 단위에 영향을 받으므로 변환 후 확인합니다.
- STL은 면마다 꼭짓점을 따로 저장해 공유 꼭짓점이 없으므로, 꼭짓점을 병합한 뒤 OBJ로 저장하고 꼭짓점 수를 기록합니다. 라벨은 병합한 꼭짓점 기준으로 만듭니다.
- 검산: `np.array([0.031, 0.062, 0.018]) * 1000` → `[31. 62. 18.]`

</details>

**문제 8-3 (★★).** 꼭짓점 8개의 정답 instance가 `[0, 0, 1, 1, 2, 2, 0, 3]`, 예측이 `[0, 1, 1, 1, 2, 0, 0, 3]`입니다(같은 ID끼리 대응한다고 가정). (가) 챌린지 코드식 TSA(이진 정확도), (나) 치아를 양성으로 둔 이진 F1, (다) instance별 F1의 평균을 각각 구하세요.

<details><summary>정답과 풀이</summary>

- 이진화: 정답 `[0,0,1,1,1,1,0,1]`, 예측 `[0,1,1,1,1,0,0,1]`
- (가) 일치하는 자리: 0, 2, 3, 4, 6, 7 → 6 / 8 = **0.75**
- (나) TP = 4(자리 2, 3, 4, 7), FP = 1(자리 1), FN = 1(자리 5) → `2 × 4 / (8 + 1 + 1)` = **0.8**
- (다) instance 1: 정답 {2, 3}, 예측 {1, 2, 3} → `2 × 2 / (2 + 3)` = 0.8. instance 2: 정답 {4, 5}, 예측 {4} → `2 × 1 / 3` = 0.6667. instance 3: {7}, {7} → 1. 평균 = **0.8222**
- 같은 예측에서 "TSA"가 정의에 따라 0.75, 0.8, 0.8222로 달라집니다. 논문 비교 전에 구현을 확인해야 하는 이유입니다.
- 검산: NumPy로 세 값을 계산하면 `0.75 0.8 [0.8 0.6667 1.] 0.8222`

</details>

**문제 8-4 (★★).** 챌린지 코드의 `compute_tooth_size`는 축마다 `sqrt(Σ(x − c)²)`를 돌려줍니다. 정육면체 꼭짓점 8개 (±1, ±1, ±1) mm로 된 치아와, 같은 8점을 두 번씩 넣은 16점 치아가 있습니다. 예측 중심이 x 방향으로 0.5 mm 어긋났을 때 두 경우의 정규화 거리와 `exp(−TLA)`를 구하세요(치아 1개).

<details><summary>정답과 풀이</summary>

- 8점: 축마다 `sqrt(8 × 1) = 2.8284` → 정규화 거리 `|0.5 / 2.8284| = 0.1768`, `exp(−0.1768)` = **0.838**
- 16점: 축마다 `sqrt(16) = 4` → `0.5 / 4 = 0.125`, `exp(−0.125)` = **0.8825**
- 모양과 오차가 같아도 꼭짓점이 많을수록 점수가 좋아집니다. 해상도가 다른 스캐너끼리, 또는 다운샘플한 mesh와 원본 사이에서 TLA·TIR을 비교하면 안 되는 이유입니다. TIR의 "치아 크기 절반" 기준도 같은 영향을 받습니다.
- 검산: `np.sqrt(np.sum((c - P)**2, axis=0))` → `[2.8284 2.8284 2.8284]`, `[4. 4. 4.]`

</details>

**문제 8-5 (★★).** 점 16,000개, 특징 128채널, float32일 때 (가) 특징 한 층의 메모리(MiB)와 (나) batch 2에서 전체 점 쌍 attention 행렬 하나씩의 합(GiB)을 구하세요.

<details><summary>정답과 풀이</summary>

- (가) `16,000 × 128 × 4 = 8,192,000 B` = **7.8125 MiB**
- (나) `2 × 16,000² × 4 = 2,048,000,000 B` = **약 1.907 GiB**
- 검산: `16000*128*4/2**20` → 7.8125, `2*16000**2*4/2**30` → 1.9073

</details>

**문제 8-6 (★★★, 우리 프로젝트).** 우리 회사 스캐너로 성인 임플란트 환자 25명의 상·하악을 STL로 export했습니다. 이 데이터로 ToothGroupNetwork 체크포인트와 TSegAgent(`--disable-gpt`)를 평가하려고 합니다. (가) 변환 단계와 각 단계의 확인 방법을 쓰고, (나) 보고서에 넣을 지표를 고르고 이유를 쓰세요.

<details><summary>정답과 풀이</summary>

- (가)
  1. 비식별화: 파일명과 메타데이터에서 환자 정보를 지우고 무작위 ID 부여 → 매핑 표는 따로 보관
  2. STL 꼭짓점 병합 → OBJ 저장, 병합 전후 꼭짓점 수 기록
  3. 단위: bounding box가 수십 mm인지 확인, m이면 1000배
  4. 상·하악 분리, 파일명 `ID_upper.obj` / `ID_lower.obj`
  5. 축 정렬: ToothGroupNetwork README 규칙(Y축이 뒤쪽, 상·하악 z 방향 동일)에 맞추고, 정렬한 mesh를 렌더링해 눈으로 확인
  6. 라벨링: 같은 JSON 형식(`labels`, `instances` 길이 = 꼭짓점 수), 라벨 시간 기록, 스캔바디·보철·결손 태그
  7. 평가 래퍼로 두 모델 결과 채점
- (나) 공식 구현 TSA·Exp(−TLA)·TIR(공개 수치와 비교용), instance별 F1·mIoU(구현 차이 보완), **TIR₌₁**(정합·로봇에는 스캔 전체 번호가 중요), **치은 경계 거리 mm**(로봇 안전 여유, [12장](12_Downstream.md)), **치아 누락률**(2단계 방법의 실패 유형), 태그별 층화 결과(보철·결손에서의 하락). 각 지표는 Teeth3DS 테스트 split 결과와 나란히 놓아 도메인 차이를 보입니다.
- 주의: ToothGroupNetwork는 LICENSE가 없고 Teeth3DS로 학습됐으므로 이 평가는 내부 연구용입니다. TSegAgent는 SAM3 승인이 먼저이고, 번호 부여까지 보려면 외부 API 규정 확인 또는 로컬 VLM이 필요합니다.

</details>

**문제 8-7 (★★★).** 다음 세 계획 각각에 대해 라이선스상 가능한지, 무엇을 먼저 해야 하는지 쓰세요. (가) Teeth3DS로 TSegFormer를 학습해 사내 연구 보고서에 수치를 싣는다. (나) (가)의 가중치를 로봇 제품 소프트웨어에 넣는다. (다) ToothGroupNetwork 코드를 고쳐 사내 공용 저장소에 올린다.

<details><summary>정답과 풀이</summary>

- (가) TSegFormer 코드는 MIT, Teeth3DS는 비상업 연구·교육 용도 허용이므로 **비상업 연구 범위라면 가능**합니다. 다만 회사의 연구가 상업 제품 개발의 일부라면 README가 말하는 "상업 연구"에 해당할 수 있으므로 용도를 기록하고 법무 확인을 받습니다.
- (나) 가중치가 Teeth3DS로 학습됐으므로 **Udini 상업 라이선스 없이는 불가**로 봐야 합니다. 대안은 상업 라이선스 계약 또는 우리 데이터로만 다시 학습하는 것입니다.
- (다) ToothGroupNetwork는 LICENSE 파일이 없어 기본 저작권이 적용되므로, 수정·재배포는 **저자 허락 없이는 불가**로 봅니다. 먼저 저자(CGIP 팀)에게 라이선스를 문의하고, 답을 받기 전에는 개인 재현 환경에서만 씁니다.
- 공통: 결정과 근거를 문서로 남기고 제품 경로는 법무 검토를 받습니다.

</details>

## 9. 정리

- ☐ Teeth3DS의 위치(OSF, 7개 데이터 파트, split 3종), 형식(OBJ + `labels`/`instances` JSON), 라이선스(CC BY-NC-ND 4.0, 상업 문의처)를 설명할 수 있다
- ☐ mesh를 불러올 때 꼭짓점 순서를 지키고(`process=False`) 라벨 길이를 확인하는 이유를 설명할 수 있다
- ☐ 공개 베이스라인별 코드·가중치 라이선스와 실행 조건을 비교하고 첫 베이스라인을 고를 수 있다
- ☐ 챌린지 평가 코드가 README와 다른 점(TSA 이진 정확도, 헝가리안 매칭, 꼭짓점 수에 따라 커지는 치아 크기)을 설명하고, 로컬에서 `calculate_metrics`를 쓸 수 있다
- ☐ 점 예산에 따른 점 간격과 GPU 메모리를 어림하고, 우리 스캐너 export를 단위·정렬·형식에 맞게 바꾸는 계획을 세울 수 있다

## 10. 더 알아보기

- 데이터·평가: [Teeth3DS+ OSF](https://osf.io/xctdy/) · [챌린지 저장소와 `evaluation/evaluation.py`](https://github.com/abenhamadou/3DTeethSeg_MICCAI_Challenges) · [3DTeethLand 코드 (Apache-2.0)](https://github.com/crns-smartvision/3DTeethLand) · [PyG `Teeth3DS`](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.Teeth3DS.html)
- 논문 리뷰: [Teeth3DS / Teeth3DS+](../2022/2022_BenHamadou_Teeth3DS.md) · [3DTeethSeg'22](../2023/2023_BenHamadou_3DTeethSeg22.md) · [MeshSegNet](../2020/2020_Lian_MeshSegNet.md) · [TSegNet](../2020/2020_Cui_TSegNet.md) · [TSegFormer](../2023/2023_Xiong_TSegFormer.md) · [CrossTooth](../2025/2025_CrossTooth.md) · [3DTeethSAM](../2026/2026_Lu_3DTeethSAM.md) · [TSegAgent](../2026/2026_TSegAgent.md)
- 도구: [trimesh (MIT)](https://github.com/mikedh/trimesh) · [Open3D](https://github.com/isl-org/Open3D) · [Pointcept (MIT)](https://github.com/Pointcept/Pointcept) · [LitePT (MIT)](https://github.com/prs-eth/LitePT)
- 다른 도메인 실습: [NVS 14장 실습 로드맵](../../nvs/study/14_HandsOn.md) · CBCT 쪽 정합 실습은 [CBCT 12장](../../cbct/study/12_CBCT_IOS_Fusion.md)
- 이전 장: [13장 2026 최신 동향](13_Trends2026.md) · 처음으로: [학습 자료 목차](README.md)
