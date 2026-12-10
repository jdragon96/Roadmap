# 14장. 실습 로드맵

> **이 장의 목표**: 이 장을 다 읽으면 공개 데이터로 Gaussian Splatting을 직접 학습해 보고, 치과 모형(typodont)을 촬영해 포즈를 얻고, 새 시점 품질(PSNR·LPIPS)과 IOS 대비 mm 단위 기하 오차(Chamfer)를 재는 4~6주 실습 계획을 스스로 세울 수 있습니다.
>
> **선수 장**: [2장 카메라 포즈 추정](02_CameraPose.md), [6장 평가 지표](06_Metrics.md), [8장 3DGS](08_3DGS.md), [13장 2026 최신 동향](13_Trends2026.md) · **소요 시간**: 약 40분 · **난이도**: ★★☆

명령어와 버전은 2026-12-10에 공식 문서와 저장소에서 확인한 것입니다. 라이브러리는 자주 바뀌므로, 실행 전에 링크한 공식 문서를 한 번 더 확인하세요.

## 0. 먼저 풀어 보기

**문제 0-1.** 휴대폰으로 치아 모형을 한 바퀴 돌며 찍습니다. 이웃한 사진끼리 화면의 약 80%가 겹치게 하려면 한 바퀴에 대략 몇 장이 필요할까요? (① 8장 ② 30장 ③ 300장)

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

② 약 30장입니다. 화각 60°, 거리 150 mm로 가정하면 한 바퀴에 28장이 필요합니다(5절 예제 5-1). 높이를 바꿔 2~3바퀴 찍으면 수십~100장 정도가 됩니다.

</details>

**문제 0-2.** 휴대폰 카메라를 자동 노출·자동 화이트밸런스로 두고 찍으면 3D 복원에 어떤 문제가 생길까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

같은 치아 표면이 사진마다 다른 밝기·색으로 찍힙니다. 3DGS는 "같은 점은 같은 색"이라고 가정하므로, 이 차이를 시점에 따른 색 변화나 떠다니는 Gaussian(floater)으로 잘못 설명하게 됩니다. 노출·화이트밸런스·초점을 고정해야 합니다.

</details>

## 1. 한 장으로 보기

```mermaid
flowchart LR
    S1["1단계 공개 데이터로 gsplat 학습"] --> S2["2단계 치아 모형 촬영"]
    S2 --> S3["3단계 포즈 얻기"]
    S3 --> C1["COLMAP 포즈"]
    S3 --> C2["로봇 기구학 포즈"]
    C1 --> S4["4단계 학습과 평가"]
    C2 --> S4
    S4 --> M1["새 시점 PSNR LPIPS"]
    S4 --> M2["IOS 대비 Chamfer mm"]
    S2 --> S5["5단계 feed-forward 모델 비교"]
    S5 --> M1
    S5 --> M2
    M1 --> R["보고서와 라이선스 점검"]
    M2 --> R
```

## 2. 직관

**비유: 새 요리 배우기.** 처음에는 레시피와 재료가 모두 갖춰진 밀키트(공개 데이터셋)로 요리를 따라 해 봅니다. 결과가 레시피 사진(논문 수치)과 비슷하면 내 도구(환경)가 정상이라는 뜻입니다. 그다음 시장에서 직접 산 재료(우리 촬영 데이터)로 같은 요리를 해 봅니다. 맛이 다르면 재료 탓인지 솜씨 탓인지 가려야 합니다.

- **맞는 부분**: 공개 데이터로 먼저 재현하는 이유가 정확히 이것입니다. 환경 문제와 데이터 문제를 분리합니다.
- **틀리는 부분**: 요리는 맛으로 평가하지만, 우리는 "보기 좋은가(PSNR·LPIPS)"와 "치수가 맞는가(mm 오차)"를 **따로** 재야 합니다. 보기 좋은 결과가 치수까지 맞는다는 보장은 없습니다.

정확히 말하면, 이 장의 실습은 **재현(공개 데이터) → 이전(우리 데이터) → 검증(IOS 기준 mm 오차)** 순서로 오차의 원인을 한 단계씩 좁혀 가는 과정입니다.

## 3. 개념 설명

### 3.1 1단계: 공개 데이터로 gsplat 돌려 보기

- **왜 필요한가**: 내 데이터에서 결과가 나쁠 때, 그것이 설치·GPU 문제인지 데이터 문제인지 구분하려면 **공식 수치를 재현해 본 기준점**이 있어야 합니다.
- **무엇인가**: [gsplat](https://github.com/nerfstudio-project/gsplat)은 Apache-2.0 라이선스의 Gaussian 래스터화 라이브러리입니다. `examples/simple_trainer.py`가 원래 3DGS와 같은 학습 절차를 재현합니다. PyPI 최신 배포는 **v1.5.3**(2025-07-04)이고, `main` 브랜치에는 PyTorch 2.7 이상을 요구하는 미배포 변경(v1.6.0 예정)이 들어 있습니다. 그래서 이 장은 **v1.5.3 태그**를 기준으로 합니다.
- **어떻게 하나**: Linux(또는 WSL2) + NVIDIA GPU를 권장합니다. PyTorch는 [pytorch.org](https://pytorch.org/get-started/locally/)에서 GPU의 CUDA 버전에 맞는 명령으로 먼저 설치합니다.

```bash
# 0) 환경 (예: conda, Python 3.10)
conda create -n gs python=3.10 -y
conda activate gs
# PyTorch는 pytorch.org 안내에 따라 먼저 설치

# 1) gsplat v1.5.3 소스 설치 (CUDA 코드가 설치 중 빌드됨)
git clone --branch v1.5.3 https://github.com/nerfstudio-project/gsplat.git
cd gsplat
pip install -e .

# 2) 예제 의존성 + Mip-NeRF 360 다운로드 (data/360_v2/ 아래에 풀림)
cd examples
pip install -r requirements.txt
python datasets/download_dataset.py

# 3) garden 장면 학습 (기본 30k step, 7k·30k에서 평가와 체크포인트 저장)
CUDA_VISIBLE_DEVICES=0 python simple_trainer.py default \
    --data_dir data/360_v2/garden/ --data_factor 4 \
    --result_dir ./results/garden

# 4) (선택) 3DGUT: 왜곡 카메라 지원, MCMC 전략에서만 동작
CUDA_VISIBLE_DEVICES=0 python simple_trainer.py mcmc --with_ut --with_eval3d \
    --data_dir data/360_v2/garden/ --data_factor 4 \
    --result_dir ./results/garden_3dgut
```

명령의 출처는 [gsplat README(v1.5.3)](https://github.com/nerfstudio-project/gsplat/tree/v1.5.3), [COLMAP 예제 문서](https://docs.gsplat.studio/main/examples/colmap.html), [3DGUT 문서](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/docs/3dgut.md)입니다. 7개 장면을 한꺼번에 돌리려면 `bash benchmarks/basic.sh`를 씁니다.

- **기대 결과**: [gsplat 평가 문서](https://docs.gsplat.studio/main/tests/eval.html)는 Mip-NeRF 360 7개 장면 평균으로 gsplat-30k(GPU 1개) PSNR 28.95, SSIM 0.870, LPIPS 0.135, 학습 메모리 5.7 GB, 학습 시간 35분 49초를 보고합니다. 이것은 **7개 장면 평균**이므로 garden 한 장면의 값과 다를 수 있습니다. GPU가 다르면 시간도 달라집니다.
- **Windows에서**: gsplat을 소스로 빌드하려면 Visual Studio Build Tools를 설치하고 `vcvars64.bat`로 C++ 환경을 켜야 합니다([Windows 설치 문서](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/docs/INSTALL_WIN.md)). PowerShell에서는 `CUDA_VISIBLE_DEVICES=0 python ...` 대신 `$env:CUDA_VISIBLE_DEVICES="0"; python ...`로 씁니다. 다운로드 스크립트는 Windows에서 `unzip` 대신 `tar`로 압축을 풉니다.
- **대안: nerfstudio**: [nerfstudio](https://docs.nerf.studio/)(PyPI 최신 1.1.5, 2024-11-11, Apache-2.0)는 데이터 처리·뷰어·평가를 한 도구로 묶어 줍니다. 공식 문서 기준 명령은 `ns-train splatfacto --data <data>`(학습), `ns-eval --load-config={PATH_TO_CONFIG} --output-path=output.json`(평가), `ns-export gaussian-splat --load-config <config> --output-dir exports/splat`(내보내기)입니다. 문서는 Python 3.8, PyTorch 2.1.2 + CUDA 11.8 조합을 안내하며, Windows 지원은 "덜 테스트되었다"고 적고 있습니다([설치 문서](https://docs.nerf.studio/quickstart/installation.html), [splatfacto 문서](https://docs.nerf.studio/nerfology/methods/splat.html)).

### 3.2 2단계: 치아 모형 촬영하기

- **왜 필요한가**: 3DGS와 COLMAP은 "정적인 장면, 일정한 조명, 선명한 사진, 충분한 겹침"을 가정합니다. 촬영 단계에서 이 가정을 지키지 않으면 이후 어떤 알고리즘도 복구하기 어렵습니다. 환자 대신 **치아 모형(typodont)** 으로 시작하면 움직임·타액·개인정보 문제 없이 파이프라인을 검증할 수 있습니다.
- **무엇인가**: 아래 촬영 원칙입니다. 수치(겹침 80%, 화각, 거리)는 이 장 예제의 **가정값**이며, 장비에 맞게 5절 식으로 다시 계산합니다.

| 원칙 | 이유 | 실천 방법 |
| --- | --- | --- |
| 충분한 겹침 | 이웃 사진끼리 같은 점이 보여야 특징점 매칭과 삼각측량이 됨 | 5절 식 1로 장수 계산. 높이·각도를 바꿔 2~3바퀴 |
| 노출·화이트밸런스·초점 고정 | 같은 표면이 사진마다 다른 색이면 floater가 생김 | 휴대폰 Pro/수동 모드, AE/AF 잠금 |
| 모션 블러 없음 | 번진 사진은 특징점과 경계를 흐림 | 빠른 셔터, 삼각대·로봇 정지 후 촬영. 5절 식 2로 허용 속도 계산 |
| 정반사 줄이기 | 법랑질·젖은 표면의 하이라이트는 시점마다 위치가 바뀌어 기하로 오인됨 | **교차 편광**: 조명 앞과 렌즈 앞에 편광 필터를 서로 수직으로 둠. 정반사는 편광이 유지되어 걸러지고, 확산 반사는 남음 |
| 정적 장면 | 3DGS는 장면이 움직이지 않는다고 가정 | 턴테이블을 쓰면 배경은 고정이고 물체만 돌아 가정이 깨짐. 무늬 없는 배경 + 마스크 사용 |
| 스케일 기준 | COLMAP 결과는 스케일이 임의 | 크기를 아는 보정판(체커보드, ChArUco)이나 자를 함께 촬영 |
| 평가용 시점 남기기 | 새 시점 품질은 학습에 안 쓴 사진으로 재야 함 | 일정 간격으로 평가용 사진을 따로 지정(3.4절) |

- **어떻게 하나**: 모형을 무늬 없는 판 위에 고정하고, 카메라를 손이나 로봇으로 움직입니다. 각 바퀴마다 5절 예제 5-1의 각도 간격으로 찍습니다. 교차 편광은 색과 밝기를 바꾸므로, 편광을 쓴 세트와 안 쓴 세트를 모두 찍어 비교하면 좋은 실험이 됩니다.

### 3.3 3단계: 포즈 얻기 — COLMAP 대 로봇 기구학

- **왜 필요한가**: 학습에는 사진마다 카메라 내부 파라미터 `K`와 외부 파라미터 `R, t`가 필요합니다(→ [1장](01_Camera.md), [2장](02_CameraPose.md)). 구강처럼 텍스처가 적고 젖은 장면에서는 COLMAP이 자주 실패하므로, 로봇 기구학으로 얻은 포즈가 큰 장점이 됩니다.
- **무엇인가**:

| 항목 | COLMAP (SfM) | 로봇 기구학 |
| --- | --- | --- |
| 입력 | 사진만 | 관절 각도 + 핸드-아이 보정 결과 |
| 스케일 | 임의(보정판으로 맞춰야 함) | mm 단위 |
| 실패 조건 | 텍스처 부족, 반사, 겹침 부족 | 보정 오차, 로봇 반복 정밀도, 시간 동기화 오차 |
| 장면에 대한 의존 | 큼 | 없음 |
| 라이선스 | BSD([COLMAP LICENSE](https://github.com/colmap/colmap/blob/main/LICENSE)) | 자체 |

- **어떻게 하나**:
  1. **핸드-아이 보정(hand-eye calibration)**: 로봇 끝단(end-effector)과 카메라 사이의 고정 변환 `T_ee_cam`을 보정판으로 구합니다. 그러면 카메라→로봇 기준 좌표는 `T_base_cam = T_base_ee · T_ee_cam`입니다.
  2. **관례 변환**: 로봇이 주는 `T_base_cam`은 카메라→세계(camera-to-world) 변환입니다. COLMAP `images.txt`는 세계→카메라(world-to-camera) 회전(쿼터니언 QW QX QY QZ)과 이동(TX TY TZ)을 씁니다. 따라서 `R = R_wcᵀ`, `t = −R·C`로 바꿉니다(4절 식 4). nerfstudio의 `transforms.json`은 OpenGL 관례(+Y 위, +Z 카메라 뒤쪽)의 카메라→세계 행렬이므로 y, z축 부호를 또 뒤집어야 합니다([nerfstudio 데이터 관례](https://docs.nerf.studio/quickstart/data_conventions.html)).
  3. **알려진 포즈로 COLMAP 점 만들기**: gsplat 예제는 COLMAP 형식(`sparse/0/`)을 읽습니다. 로봇 포즈를 `cameras.txt`·`images.txt`에 쓰고 빈 `points3D.txt`를 둔 뒤, 아래처럼 점만 삼각측량합니다([COLMAP FAQ](https://colmap.github.io/faq.html)).

```bash
colmap feature_extractor --database_path db.db --image_path images
colmap exhaustive_matcher --database_path db.db
colmap point_triangulator --database_path db.db --image_path images \
    --input_path manual_model --output_path sparse/0
```

  4. **두 포즈 비교**: COLMAP 포즈는 스케일이 임의이므로, 카메라 중심들을 로봇 포즈에 **유사 변환(Sim(3), 회전+이동+스케일)** 으로 맞춘 뒤 카메라 중심 거리의 평균(ATE, absolute trajectory error)을 mm로 잽니다. 이 정합은 6.2절 Kabsch 코드에 스케일 한 개를 더한 Umeyama 방법입니다.

아래 그림은 두 포즈 경로가 어디서 갈라지고 어디서 다시 만나는지 보여 줍니다.

```mermaid
flowchart LR
    IMG["촬영 사진"] --> FE["특징점 추출과 매칭"]
    FE --> SFM["COLMAP SfM"]
    SFM --> PC["COLMAP 포즈 (스케일 임의)"]
    JNT["관절 각도"] --> FK["순기구학 T_base_ee"]
    HE["핸드-아이 보정 T_ee_cam"] --> MUL["T_base_cam 계산"]
    FK --> MUL
    MUL --> CONV["world-to-camera 변환과 images.txt 작성"]
    CONV --> TRI["point_triangulator로 점만 삼각측량"]
    FE --> TRI
    TRI --> PR["로봇 포즈 (mm 단위)"]
    PC --> ATE["Sim3 정합 후 ATE (mm)"]
    PR --> ATE
    PC --> TR["gsplat 학습"]
    PR --> TR
```

### 3.4 4~5단계: 학습·평가와 feed-forward 모델 비교

- **왜 필요한가**: 학습에 쓴 사진으로 PSNR을 재면 외운 것을 다시 꺼내는 것이라 높게 나옵니다. 또 영상이 좋아 보여도 치수가 맞는지는 따로 재야 합니다.
- **무엇인가**: 평가를 두 갈래로 나눕니다.
  - **새 시점 품질**: gsplat 예제는 기본값 `test_every = 8`로 8장마다 1장을 평가용으로 떼어 둡니다(학습에 안 씀). 이 사진에서 PSNR·SSIM·LPIPS를 잽니다(→ [6장](06_Metrics.md)).
  - **기하 정확도**: 복원 결과에서 표면 점군을 뽑아 IOS 스캔과 정합한 뒤 Chamfer 거리를 mm로 잽니다. 정확도(복원 → IOS)와 완전성(IOS → 복원)을 따로 보고하면 "틀린 곳"과 "빠진 곳"을 구분할 수 있습니다.
- **어떻게 하나**:
  1. 2단계 데이터로 `simple_trainer.py default`를 학습합니다. 로봇 포즈를 쓴 경우와 COLMAP 포즈를 쓴 경우를 같은 평가용 사진으로 비교합니다.
  2. 표면 추출: 3DGS는 표면이 흐릿하므로, 학습 시점에서 렌더링한 깊이 지도를 TSDF로 융합해 mesh를 만드는 방법(예: [Open3D](https://github.com/isl-org/Open3D), MIT)이 간단합니다. 표면 정확도가 중요하면 2DGS(→ [9장](09_GSVariants.md), [리뷰](../2024/2024_Huang_2DGS.md))를 비교하되, 공식 코드는 Inria 비상업 라이선스입니다.
  3. IOS 정합: ① 모형의 눈에 띄는 점 3개 이상을 양쪽에서 골라 Kabsch로 초기 정합 → ② ICP로 세밀 정합(가장 가까운 점을 대응점으로 삼아 Kabsch를 반복) → ③ Chamfer를 mm로 계산합니다(6.2절 코드). 로봇 포즈를 쓰면 처음부터 mm 단위라 스케일을 맞출 필요가 없습니다.
  4. **feed-forward 비교**: 같은 사진을 feed-forward 모델에 넣고 시간·PSNR·Chamfer를 같은 표로 비교합니다(→ [10장](10_FeedForward.md), [13장](13_Trends2026.md)).

| 모델 | 실행 방법 (공식 README 기준) | 출력 | 메모 |
| --- | --- | --- | --- |
| [AnySplat](https://github.com/InternRobotics/AnySplat) | `python demo_gradio.py` 또는 README의 Python 예시 `AnySplat.from_pretrained("lhjiang/anysplat")` | 3D Gaussian + 카메라 | Python 3.10, PyTorch 2.2.0 + CUDA 12.1에서 개발. 입력은 448 px로 처리 |
| [VGGT](https://github.com/facebookresearch/vggt) | `python demo_colmap.py --scene_dir=/YOUR/SCENE_DIR/` (번들 조정은 `--use_ba`) | COLMAP 형식 카메라 + 점군 → gsplat으로 학습 | README는 연동용으로 `gsplat==1.3.0`을 권장 |
| [MapAnything](https://github.com/facebookresearch/map-anything) | `python scripts/demo_colmap.py --images_dir=... --output_dir=... --apache` | COLMAP 형식, metric 스케일 | Python API에서 내부 파라미터·카메라 포즈(OpenCV 관례 cam2world)를 함께 입력 가능 → 로봇 포즈 활용 |

### 3.5 라이선스 점검과 주간 계획

- **왜 필요한가**: 실습 코드를 그대로 제품에 옮기면 비상업 라이선스 때문에 처음부터 다시 만들어야 할 수 있습니다. 실습 단계에서부터 표시해 둡니다.
- **무엇인가**: 2026-12-10에 각 저장소에서 확인한 라이선스입니다. 최종 판단은 법무 검토로 합니다.

| 구성 요소 | 라이선스 | 상업 제품 | 확인한 곳 |
| --- | --- | --- | --- |
| 3DGS 공식 코드 (Inria) | Gaussian-Splatting License, 연구·평가 목적 | 불가 | [LICENSE.md](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md) |
| 2DGS, Mip-Splatting, Deform3DGS 공식 코드 | Inria 계열 비상업 | 불가 | [논문 리뷰 목록](../README.md) |
| gsplat | Apache-2.0 | 가능 (고지 의무) | [저장소](https://github.com/nerfstudio-project/gsplat) |
| nerfstudio | Apache-2.0 | 가능 (고지 의무) | [저장소](https://github.com/nerfstudio-project/nerfstudio) |
| COLMAP | new BSD (의존 라이브러리 라이선스 별도) | 가능 | [LICENSE](https://github.com/colmap/colmap/blob/main/LICENSE) |
| Open3D | MIT | 가능 | [저장소](https://github.com/isl-org/Open3D) |
| AnySplat | 코드 MIT, 가중치 HF 카드 MIT 표기. VGGT 기반이라 VGGT 가중치 조건 승계 여부 (확인 필요) | 법무 확인 필요 | [HF 카드](https://huggingface.co/lhjiang/anysplat) |
| VGGT | 코드 VGGT License(군사 용도 제외 상업 허용). 원래 가중치 `VGGT-1B` 비상업, `VGGT-1B-Commercial`만 상업(신청 필요) | 상업 가중치만 가능 | [README](https://github.com/facebookresearch/vggt) |
| MapAnything | 코드 Apache-2.0. 가중치 `facebook/map-anything` CC-BY-NC 4.0, `facebook/map-anything-apache` Apache-2.0 | apache 가중치만 가능 | [README](https://github.com/facebookresearch/map-anything) |
| π³ | 코드 BSD-3, 가중치 CC BY-NC 4.0 | 불가 | [README](https://github.com/yyfz/Pi3) |
| Mip-NeRF 360 데이터 | 프로젝트 페이지에 라이선스 표기 없음 (확인 필요) | 내부 연구용으로만 | [프로젝트 페이지](https://jonbarron.info/mipnerf360/) |
| 우리 촬영 데이터 | 모형은 제한 없음. 환자 데이터는 IRB·개인정보 절차 필요 | - | 내부 규정 |

- **어떻게 하나**: 아래 6주 계획을 기본으로, 팀 상황에 따라 4주(5·6주 합침, feed-forward는 한 모델만)로 줄입니다.

| 주 | 목표 | 할 일 | 완료 기준 (산출물) |
| --- | --- | --- | --- |
| 1주 | 환경 재현 | gsplat v1.5.3 설치, Mip-NeRF 360 garden 학습 | 평가용 사진 PSNR·LPIPS, 학습 시간·메모리 기록. 문서 수치와 차이 설명 |
| 2주 | 도구 익히기 | nerfstudio splatfacto와 뷰어, 3DGUT(`mcmc --with_ut --with_eval3d`) 실행. 편광 필터·보정판 준비 | 두 도구 결과 비교 메모, 촬영 장비 목록 |
| 3주 | 휴대폰 촬영 | 치아 모형 2~3바퀴 촬영(편광 있음·없음), COLMAP 처리, gsplat 학습 | COLMAP 등록 성공률, 평가용 사진 PSNR·LPIPS |
| 4주 | 로봇 포즈 | 핸드-아이 보정, 기구학 포즈로 `images.txt` 작성, 삼각측량 후 학습 | COLMAP 대 기구학 ATE(mm), 두 포즈로 학습한 PSNR 비교 |
| 5주 | 기하 검증 | 깊이 융합 mesh 추출, IOS와 Kabsch + ICP 정합 | 정확도·완전성·Chamfer(mm) 표, 오차 색상 지도 |
| 6주 | feed-forward 비교와 정리 | AnySplat, VGGT(또는 MapAnything apache) 실행, 라이선스 표 갱신 | 시간·PSNR·Chamfer 비교표, 다음 단계 제안서 |

## 4. 수식

**식 1. 촬영 장수 (겹침에서 거꾸로 계산)**

$$
F = 2z\tan\frac{\varphi}{2}, \qquad b = (1-\rho)\,F, \qquad \Delta\theta = 2\arcsin\frac{b}{2\,r_{\text{orb}}}, \qquad n_{\text{ring}} = \left\lceil \frac{360^\circ}{\Delta\theta} \right\rceil
$$

**식 2. 모션 블러 (픽셀)**

$$
f_x = \frac{W/2}{\tan(\varphi/2)}, \qquad \beta = \frac{s\,\tau\,f_x}{z}
$$

**식 3. Chamfer 거리와 강체 정합**

$$
\mathrm{CD}(A,B) = \frac{1}{2}\left( \frac{1}{|A|}\sum_{a\in A}\min_{b\in B}\lVert a-b\rVert + \frac{1}{|B|}\sum_{b\in B}\min_{a\in A}\lVert a-b\rVert \right)
$$

$$
(R_{\text{reg}}, t_{\text{reg}}) = \arg\min_{R,\,t} \sum_i \lVert R\,p_i + t - q_i \rVert^2
$$

**식 4. 카메라→세계 포즈를 COLMAP(세계→카메라)으로**

$$
R = R_{wc}^{\top}, \qquad t = -R\,C
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `phi` | 카메라 수평 화각 (FOV) | 도 |
| `z` | 작업 거리 (카메라 광축 방향, OpenCV 관례의 z) | mm |
| `F` | 거리 `z`에서 화면 가로가 덮는 길이 (footprint) | mm |
| `rho` | 이웃 사진 간 겹침 비율 | 0~1 |
| `b` | 이웃 사진 사이 허용 이동 거리 (baseline) | mm |
| `r_orb` | 물체 중심을 도는 원 궤도 반지름 | mm |
| `Delta_theta`, `n_ring` | 사진 간 각도 간격, 한 바퀴 장수 | 도, 장 |
| `ell` | 치열을 따라가는 경로 길이 | mm |
| `s`, `tau` | 카메라 이동 속도, 노출 시간 | mm/s, s |
| `beta` | 노출 동안 번지는 길이 | 픽셀 |
| `A`, `B` | 복원 점군, 기준(IOS) 점군 | mm |
| `R_reg`, `t_reg` | 정합 회전·이동 (카메라 `R, t`와 구분) | - , mm |
| `R_wc`, `C` | 로봇이 주는 카메라→세계 회전, 카메라 중심 | - , mm |

**말로 풀면**:

- 식 1: 카메라가 거리 `z`에서 보는 폭은 `F`입니다. 겹침을 `rho`로 지키려면 한 번에 `(1 − rho)·F`만큼만 움직일 수 있습니다. 원 궤도에서는 이 이동 거리를 현(chord)으로 보고 각도로 바꿉니다. 물체 중심 근처를 평면처럼 근사한 계산이라 실제로는 여유를 둡니다.
- 식 2: 노출 동안 카메라가 `s·tau` mm 움직이면, 거리 `z`에서 그 움직임은 `f_x / z`배 확대되어 픽셀 번짐이 됩니다. 가까이 찍을수록(`z`가 작을수록) 같은 속도에서 더 번집니다.
- 식 3: Chamfer는 양쪽에서 "가장 가까운 점까지 거리"의 평균을 낸 뒤 둘을 평균합니다. 논문마다 제곱 거리나 합을 쓰기도 하므로, 보고할 때는 정의를 함께 적습니다. 강체 정합은 대응점 사이 제곱 거리 합을 최소로 하는 회전·이동을 찾는 문제이고, SVD로 한 번에 풀립니다(Kabsch).
- 식 4: 카메라→세계 회전을 전치하면 세계→카메라 회전이 됩니다. 이동은 카메라 중심을 그 회전으로 돌린 뒤 부호를 바꾼 값입니다.

## 5. 손으로 풀어 보는 예제

**예제 5-1. 휴대폰 한 바퀴 장수.** 가정: 수평 화각 `phi` = 60°, 궤도 반지름(= 작업 거리) `r_orb` = 150 mm, 겹침 `rho` = 0.8.

1. `F` = 2 × 150 × tan 30° = 2 × 150 × 0.57735 = **173.21 mm**
2. `b` = (1 − 0.8) × 173.21 = **34.64 mm**
3. `Delta_theta` = 2 × arcsin(34.64 / 300) = 2 × arcsin(0.11547) = 2 × 6.631° = **13.26°**
4. `n_ring` = ⌈360 / 13.26⌉ = ⌈27.15⌉ = **28장**

**예제 5-2. 로봇 구강 카메라 경로 장수.** 가정: 화각 70°, 작업 거리 `z` = 20 mm, 경로 길이 `ell` = 120 mm, 겹침 0.8.

1. `F` = 2 × 20 × tan 35° = 2 × 20 × 0.70021 = **28.01 mm**
2. `b` = 0.2 × 28.01 = **5.60 mm**
3. 이동 횟수 = ⌈120 / 5.60⌉ = ⌈21.42⌉ = 22, 시작점 1장을 더해 **23장**
4. 교합면·협측·설측 3경로면 23 × 3 = **69장**

**예제 5-3. 모션 블러.** 예제 5-2 카메라, 이미지 폭 `W` = 1280 px, 속도 `s` = 10 mm/s, 노출 `tau` = 1/100 s.

1. `f_x` = 640 / tan 35° = 640 / 0.70021 = **914.0 px**
2. `beta` = 10 × 0.01 × 914.0 / 20 = **4.57 px** (이미 흐릿함)
3. 블러를 1 px 이하로 하려면 `s` ≤ 1 × 20 / (0.01 × 914.0) = **2.19 mm/s**. 또는 멈춰서 찍습니다.

**예제 5-4. Chamfer.** 복원 A = {(0,0,0), (1,0,0)}, IOS B = {(0,0,0.1), (1,0,0.1), (2,0,0)} (mm).

1. A → B: 각 점의 최근접 거리 0.1, 0.1 → 평균 **0.1 mm** (정확도)
2. B → A: 0.1, 0.1, 그리고 (2,0,0)에서 가장 가까운 (1,0,0)까지 1.0 → 평균 (0.1 + 0.1 + 1.0) / 3 = **0.4 mm** (완전성)
3. CD = (0.1 + 0.4) / 2 = **0.25 mm**

복원된 부분은 0.1 mm로 정확하지만, 복원이 빠진 부분 때문에 완전성이 나빠졌습니다. 두 값을 따로 보고해야 하는 이유입니다.

**예제 5-5. Kabsch 확인.** P = {(0,0,0), (1,0,0), (0,1,0)}를 z축으로 90° 돌리고 (1, 2, 0) mm 옮기면 Q = {(1,2,0), (1,3,0), (0,2,0)}입니다.

1. 90° 회전은 (x, y) → (−y, x)이므로 (1,0,0) → (0,1,0), (0,1,0) → (−1,0,0)
2. 이동을 더하면 (0,0,0) → (1,2,0), (1,0,0) → (1,3,0), (0,1,0) → (0,2,0)
3. Kabsch가 이 회전(90°)과 이동 (1, 2, 0)을 되찾고, 정합 후 Chamfer가 0이면 코드가 맞습니다(6.2절).

## 6. 코드로 확인

### 6.1 촬영 계획 계산 (예제 5-1 ~ 5-3)

```python
import numpy as np

def footprint(z, phi_deg):             # 거리 z에서 화면 한 변이 덮는 길이 F
    return 2 * z * np.tan(np.radians(phi_deg) / 2)

# 예제 5-1: 휴대폰으로 모형 한 바퀴 (가정: 수평 화각 60도, 거리 150 mm, 겹침 80%)
r_orb, phi, rho = 150.0, 60.0, 0.8
F = footprint(r_orb, phi)
b = (1 - rho) * F                      # 허용 이동 거리 (baseline)
d_theta = np.degrees(2 * np.arcsin(b / (2 * r_orb)))
n_ring = int(np.ceil(360 / d_theta))
print(f"F={F:.2f} mm, b={b:.2f} mm, Delta_theta={d_theta:.2f} deg, 한 바퀴 {n_ring}장")

# 예제 5-2: 로봇 구강 카메라가 치열을 따라 이동 (가정: 화각 70도, 거리 20 mm, 경로 120 mm)
z, phi2, ell = 20.0, 70.0, 120.0
F2 = footprint(z, phi2)
b2 = (1 - rho) * F2
n_pass = int(np.ceil(ell / b2)) + 1    # 시작점 1장 + 이동 횟수
print(f"F={F2:.2f} mm, b={b2:.2f} mm, 한 경로 {n_pass}장, 3경로 {3 * n_pass}장")

# 예제 5-3: 모션 블러 (가정: 폭 W=1280 px, 속도 s=10 mm/s, 노출 tau=1/100 s)
W, s, tau = 1280, 10.0, 1 / 100
f_x = (W / 2) / np.tan(np.radians(phi2) / 2)
beta = s * tau * f_x / z               # 픽셀 단위 번짐
print(f"f_x={f_x:.1f} px, 블러 beta={beta:.2f} px")
s_max = 1.0 * z / (tau * f_x)          # 블러 1 px 이하가 되는 최대 속도
print(f"블러 1 px 이하 최대 속도={s_max:.2f} mm/s")

# 출력:
# F=173.21 mm, b=34.64 mm, Delta_theta=13.26 deg, 한 바퀴 28장
# F=28.01 mm, b=5.60 mm, 한 경로 23장, 3경로 69장
# f_x=914.0 px, 블러 beta=4.57 px
# 블러 1 px 이하 최대 속도=2.19 mm/s
```

### 6.2 Chamfer와 Kabsch (예제 5-4, 5-5)

```python
import numpy as np

def chamfer(A, B):                     # 두 점군의 평균 최근접 거리 (양방향 평균)
    D = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
    a2b, b2a = D.min(1).mean(), D.min(0).mean()
    return a2b, b2a, 0.5 * (a2b + b2a)

def kabsch(P, Q):                      # 대응점 P->Q의 최적 회전 R_reg, 이동 t_reg (ICP 한 단계)
    mp, mq = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - mp).T @ (Q - mq))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R_reg = Vt.T @ D @ U.T
    return R_reg, mq - R_reg @ mp

# 예제 5-4: 손계산과 같은 점군 (단위 mm)
A = np.array([[0, 0, 0], [1, 0, 0]], float)            # 복원 결과
B = np.array([[0, 0, .1], [1, 0, .1], [2, 0, 0]], float)  # IOS 기준
print("A->B, B->A, Chamfer =", np.round(chamfer(A, B), 3))

# 예제 5-5: z축 90도 회전 + (1, 2, 0) mm 이동을 되찾기
P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
R_true = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
Q = P @ R_true.T + np.array([1, 2, 0])
print("Q =", Q.tolist())
R_reg, t_reg = kabsch(P, Q)
ang = np.degrees(np.arccos((np.trace(R_reg) - 1) / 2))
print("회전각 =", round(ang, 3), "도, t_reg =", np.round(t_reg, 3) + 0.0)
print("정합 후 Chamfer =", round(chamfer(P @ R_reg.T + t_reg, Q)[2], 6))

# 출력:
# A->B, B->A, Chamfer = [0.1  0.4  0.25]
# Q = [[1.0, 2.0, 0.0], [1.0, 3.0, 0.0], [0.0, 2.0, 0.0]]
# 회전각 = 90.0 도, t_reg = [1. 2. 0.]
# 정합 후 Chamfer = 0.0
```

**실제로는** 점이 수십만 개라 모든 쌍의 거리를 만드는 이 방식은 메모리가 부족합니다. KD-tree(예: `scipy.spatial.cKDTree`)로 최근접 점을 찾고, ICP는 Open3D의 `registration_icp` 같은 구현을 씁니다. ICP는 "최근접 점을 대응점으로 삼고 → Kabsch → 점군 이동"을 반복하는 것이므로, 위 `kabsch`가 그 한 단계입니다.

## 7. 자주 하는 오해

- ❌ **오해**: 사진은 많을수록 좋다.
  ✅ **실제**: 겹침이 충분하면 더 찍어도 이득이 줄고, 흐린 사진이 섞이면 오히려 나빠집니다. 필요한 장수를 계산하고, 흐린 사진은 학습 전에 걸러 냅니다.
- ❌ **오해**: 학습 사진에서 PSNR이 35 dB면 복원이 잘된 것이다.
  ✅ **실제**: 학습 사진 PSNR은 외운 정도입니다. 반드시 학습에 쓰지 않은 사진(gsplat 기본 8장마다 1장)으로 잽니다. DentalSplat 리뷰에서도 학습 시점 PSNR 34.50과 새 시점 PSNR을 구분했습니다([리뷰](../2025/2025_DentalSplat.md)).
- ❌ **오해**: PSNR이 높으면 치수도 정확하다.
  ✅ **실제**: 3DGS는 틀린 기하로도 학습 시점 영상을 잘 재현할 수 있습니다. 치수는 IOS 기준 Chamfer로 따로 잽니다.
- ❌ **오해**: COLMAP 결과 단위는 mm다.
  ✅ **실제**: COLMAP 결과는 스케일이 임의입니다. 보정판으로 스케일을 정하거나 로봇 포즈에 Sim(3)로 맞춰야 mm가 됩니다.
- ❌ **오해**: 깃허브 코드가 공개되어 있으면 회사에서 써도 된다.
  ✅ **실제**: 3DGS 공식 코드처럼 공개되었지만 비상업 라이선스인 경우가 많고, 가중치 라이선스는 코드와 또 다릅니다(3.5절 표).

## 8. 연습문제

**문제 8-1 (★).** 휴대폰 촬영에서 노출·화이트밸런스·초점을 고정해야 하는 이유를 3DGS의 가정과 연결해 설명하세요.

<details><summary>정답과 풀이</summary>

3DGS는 같은 3D 점이 시점이 바뀌어도 (시점 의존 효과를 제외하면) 같은 색으로 보인다고 가정하고, 사진과 렌더링의 색 차이를 줄이도록 Gaussian을 조정합니다. 자동 노출·화이트밸런스로 사진마다 밝기·색이 바뀌면, 모델은 이 차이를 설명하려고 시점별 색(구면 조화 함수)을 과하게 쓰거나 떠다니는 Gaussian(floater)을 만듭니다. 초점이 바뀌면 같은 표면이 어떤 사진에서는 흐려져 경계가 번집니다.

</details>

**문제 8-2 (★).** gsplat 예제의 기본값 `test_every = 8`은 무엇을 뜻하며, 왜 이 사진들을 학습에 쓰면 안 되나요?

<details><summary>정답과 풀이</summary>

이미지 번호가 8의 배수인 사진(8장마다 1장)을 평가용으로 떼어 두고, 나머지만 학습에 쓴다는 뜻입니다(코드에서 `indices % test_every == 0`이 평가용). 평가용 사진을 학습에 쓰면 모델이 그 시점을 외우게 되어 "새 시점" 품질이 아닌 "재현" 품질을 재게 되고, 점수가 실제보다 높게 나옵니다.

</details>

**문제 8-3 (★★).** 로봇 구강 카메라의 화각이 70°, 작업 거리 30 mm, 경로 길이 120 mm입니다. 겹침 75%를 지키려면 한 경로에 몇 장이 필요한가요?

<details><summary>정답과 풀이</summary>

1. `F` = 2 × 30 × tan 35° = 2 × 30 × 0.70021 = 42.01 mm
2. `b` = (1 − 0.75) × 42.01 = 10.50 mm
3. 이동 횟수 = ⌈120 / 10.50⌉ = ⌈11.43⌉ = 12, 시작점을 더해 **13장**

거리가 멀어지고 겹침 요구가 낮아져 예제 5-2(23장)보다 적습니다. 대신 픽셀당 해상도(mm/px)는 나빠집니다.

</details>

**문제 8-4 (★★).** 예제 5-3 카메라(`f_x` = 914.0 px, `z` = 20 mm)로 노출을 1/200 s로 줄이고 속도를 5 mm/s로 낮췄습니다. 블러는 몇 픽셀인가요?

<details><summary>정답과 풀이</summary>

`beta` = 5 × (1/200) × 914.0 / 20 = 5 × 0.005 × 914.0 / 20 = **1.14 px**

예제 5-3의 4.57 px에서 4분의 1로 줄었습니다(속도 1/2 × 노출 1/2). 노출을 줄이면 사진이 어두워지므로 조명을 늘리거나 감도를 올려야 하고, 감도를 올리면 노이즈가 늘어납니다.

</details>

**문제 8-5 (★★).** 복원 A = {(0,0,0), (0,1,0)}, IOS B = {(0,0,0.2), (0,1,0.2), (0,2,0.2)} (mm)입니다. 정확도(A → B), 완전성(B → A), Chamfer를 구하세요.

<details><summary>정답과 풀이</summary>

1. A → B: 두 점 모두 바로 위 0.2 mm에 B의 점이 있음 → 평균 **0.2 mm**
2. B → A: 0.2, 0.2, 그리고 (0,2,0.2)에서 가장 가까운 (0,1,0)까지 √(1² + 0.2²) = √1.04 = 1.0198 → 평균 (0.2 + 0.2 + 1.0198) / 3 = **0.4733 mm**
3. Chamfer = (0.2 + 0.4733) / 2 = **0.3366 mm**

NumPy 검산값: 0.2, 0.47327, 0.33663.

</details>

**문제 8-6 (★★).** 로봇이 카메라→세계 회전 `R_wc` = diag(1, −1, −1)(카메라가 세계 −z 방향을 내려다봄), 카메라 중심 `C` = (0, 0, 100) mm를 줍니다. COLMAP `images.txt`에 넣을 세계→카메라 `R`, `t`를 구하고, 세계 원점 (0, 0, 0)이 카메라 앞 몇 mm에 있는지 확인하세요.

<details><summary>정답과 풀이</summary>

1. `R` = `R_wc`ᵀ = diag(1, −1, −1) (대각 행렬이라 전치해도 같음)
2. `t` = −`R`·`C` = −(0, 0, −100) = **(0, 0, 100)**
3. 세계 원점의 카메라 좌표 = `R`·(0,0,0) + `t` = (0, 0, 100) → OpenCV 관례에서 z가 양수이므로 카메라 **앞 100 mm**에 있습니다. 카메라 중심이 원점 위 100 mm에서 내려다보는 상황과 맞습니다.

추가 확인: 세계 점 (0, 0, 10)은 `R`·(0,0,10) + `t` = (0, 0, −10) + (0, 0, 100) = (0, 0, 90)으로, 카메라에 10 mm 더 가까워집니다.

</details>

**문제 8-7 (★★★, 우리 프로젝트).** 4주차에 COLMAP 포즈와 로봇 기구학 포즈로 각각 3DGS를 학습해 비교하려 합니다. (a) 두 포즈를 공정하게 비교하려면 무엇을 똑같이 맞춰야 하는지 세 가지, (b) 포즈 자체의 차이를 mm로 재는 방법, (c) 실제 구강(환자)으로 옮길 때 기구학 포즈가 틀어질 수 있는 이유 두 가지를 적으세요.

<details><summary>정답과 풀이</summary>

모범 답안:

- **(a)** ① 같은 사진 집합과 같은 평가용 사진(`test_every` 동일) ② 같은 내부 파라미터 `K`와 왜곡 모델(COLMAP이 추정한 `K`를 쓰면 포즈 차이와 섞임) ③ 같은 학습 설정(step 수, densification 전략, 해상도 `data_factor`). 점군 초기화도 같은 방식(예: 두 경우 모두 해당 포즈로 삼각측량한 점)으로 맞춥니다.
- **(b)** COLMAP 카메라 중심들을 로봇 카메라 중심들에 Sim(3)(Umeyama, 회전 + 이동 + 스케일)로 정합한 뒤, 대응하는 카메라 중심 사이 거리의 평균(ATE, mm)과 회전 차이(도)를 계산합니다. COLMAP은 스케일이 임의이므로 스케일 없이 비교하면 안 됩니다.
- **(c)** ① 환자 머리가 움직이면 로봇 기준 좌표에서 치아가 움직여, 기구학 포즈는 맞아도 "장면 기준" 포즈는 틀립니다(머리 추적이나 구강 내 기준 마커 필요). ② 핸드-아이 보정 오차, 카메라와 관절 엔코더 사이 시간 동기화 오차, 소독·장착 때문에 생기는 카메라 장착 위치 변화가 그대로 포즈 오차가 됩니다. 근접 촬영(`z` = 20 mm)이라 작은 각도 오차도 큰 픽셀 오차로 커집니다.

</details>

**문제 8-8 (★★★).** 팀이 "AnySplat 결과를 그대로 제품 데모에 쓰자"고 합니다. 3.5절 표를 근거로 확인해야 할 점을 세 가지 들고, 대안 구성을 하나 제안하세요.

<details><summary>정답과 풀이</summary>

확인할 점:

1. AnySplat 코드와 HF 가중치는 MIT로 표기되어 있지만, VGGT로 초기화하고 VGGT pseudo-label로 학습했으므로 VGGT 원래 가중치(비상업) 조건이 승계되는지 법무 확인이 필요합니다(확인 필요).
2. 학습 데이터 9종(Hypersim, ScanNet++ 등) 각각의 이용 약관이 가중치 사용에 영향을 주는지 확인해야 합니다.
3. 렌더링·후처리에 쓰는 라이브러리(예: 3DGS 공식 래스터라이저 사용 여부)가 비상업 라이선스인지 확인합니다.

대안 예시: 포즈와 점군은 `map-anything-apache` 가중치(Apache-2.0) 또는 로봇 기구학 + COLMAP(new BSD)으로 얻고, 학습·렌더링은 gsplat(Apache-2.0)으로 합니다. 3DGUT가 필요하면 gsplat에 통합된 구현을 씁니다. 최종 판단은 법무 검토를 거칩니다.

</details>

## 9. 정리

- ☐ gsplat v1.5.3으로 Mip-NeRF 360 장면을 학습하고, 결과를 공식 평가 문서와 비교할 수 있다
- ☐ 화각·거리·겹침으로 필요한 촬영 장수와 허용 이동 속도를 계산할 수 있다
- ☐ 교차 편광, 노출 고정, 정적 장면 같은 촬영 원칙을 3DGS의 가정과 연결해 설명할 수 있다
- ☐ 로봇 기구학 포즈를 COLMAP 형식(세계→카메라)으로 바꾸고, COLMAP 포즈와 Sim(3) 정합 후 mm로 비교할 수 있다
- ☐ 평가용 시점의 PSNR·LPIPS와 IOS 대비 정확도·완전성·Chamfer를 구분해 보고하고, 사용하는 코드·가중치의 라이선스를 점검할 수 있다

## 10. 더 알아보기

- 논문 리뷰: [3DGS](../2023/2023_Kerbl_3DGS.md) · [2DGS](../2024/2024_Huang_2DGS.md) · [AnySplat](../2025/2025_AnySplat.md) · [DentalSplat](../2025/2025_DentalSplat.md) · [DentalGS](../2026/2026_DentalGS.md)
- 공식 문서: [gsplat](https://docs.gsplat.studio/) · [nerfstudio](https://docs.nerf.studio/) · [COLMAP FAQ](https://colmap.github.io/faq.html)
- 함께 볼 자료: [IOS 논문 리뷰](../../ios/README.md) · [CBCT 논문 리뷰](../../cbct/README.md)
- 이전 장: [13장 2026 최신 동향](13_Trends2026.md) · 처음으로: [학습 목차](README.md)
