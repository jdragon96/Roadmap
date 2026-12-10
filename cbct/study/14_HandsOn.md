# 14장. 실습 로드맵

> **이 장의 목표**: 이 장을 다 읽으면 공개 모델(DentalSegmentator)과 공개 데이터(ToothFairy2)로 CBCT 분할을 직접 돌려 보고, nnU-Net v2로 베이스라인을 학습·평가한 뒤, 우리 장비 데이터에서 도메인 차이와 IAC 안전성을 점검하는 4–6주 계획을 세울 수 있습니다. 데이터 분할 개수, 패치 수, 메모리, 학습 시간도 직접 어림할 수 있습니다.
>
> **선수 장**: [6장 nnU-Net](06_nnUNet.md), [7장 패치 학습과 추론](07_PatchInference.md), [9장 하치조관과 가는 구조](09_IACThinStructures.md) · **소요 시간**: 약 40분 (실습 자체는 4–6주) · **난이도**: ★★☆

> **확인 기준**: 설치 절차와 명령어는 2026-12-10에 각 공식 문서(SlicerDentalSegmentator README, nnU-Net GitHub 문서, ToothFairy2·3 데이터 페이지)에서 확인했습니다. 버전이 바뀌면 달라질 수 있으니 실행 전에 공식 문서를 다시 보세요. 확인하지 못한 부분은 "(확인 필요)"로 표시했습니다.

## 0. 먼저 풀어 보기

**문제 0-1.** 학습 데이터 480개를 5-fold 교차검증으로 나누면, fold 하나에서 학습과 검증에 각각 몇 개가 쓰일까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

검증 $480 / 5 = 96$개, 학습 $480 - 96 = 384$개입니다(5절).

</details>

**문제 0-2.** 인터넷에서 누구나 내려받을 수 있는 데이터로 학습한 모델을, 우리 회사 로봇 제품에 넣어 팔아도 될까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

"내려받을 수 있다"와 "상업적으로 써도 된다"는 다릅니다. 데이터 라이선스에 비상업(NC), 변경 금지(ND), 동일 조건 공유(SA) 조건이 있으면 제약이 생기고, 학습된 가중치가 파생물인지도 법무 판단이 필요합니다(3.6절).

</details>

## 1. 한 장으로 보기

```mermaid
flowchart TD
    S1["실습 1<br/>DentalSegmentator를 3D Slicer에서 실행<br/>(공개 샘플 CBCT)"] --> S2["실습 2<br/>ToothFairy2 내려받기<br/>nnU-Net v2 ResEnc 학습<br/>(L/R mirroring 끄기)"]
    S2 --> S3["실습 3<br/>클래스별 Dice, HD95<br/>(spacing 반영, mm)"]
    S3 --> S4["실습 4<br/>우리 장비 CBCT로 점검<br/>(제조사, FOV, voxel, 금속)"]
    S4 --> S5["실습 5<br/>IAC 안전 점검<br/>(연속성, 최대 오차, 전문가 검수)"]
    L["라이선스 체크리스트<br/>(CC BY, CC BY-SA 또는 NC-SA, CC BY-NC-ND)"] -.-> S2
    L -.-> S4
    S5 --> D{"로봇 계획에<br/>써도 되는가?"}
    D -->|"아니오"| F["미세조정, 라벨 보강, 후처리"]
    F --> S3
    D -->|"예 (조건부)"| P["다음 단계: 12장 정합과 통합"]
```

## 2. 직관

**비유: 남의 레시피로 요리 배우기.** 처음에는 유명 요리사의 레시피(공개 모델과 공개 데이터)를 **그대로** 따라 해서 같은 맛이 나는지 확인합니다. 같은 맛이 나야 내 실력이나 재료 탓을 구분할 수 있습니다. 그다음 내 부엌의 재료(우리 장비 CBCT)로 만들어 보고, 맛이 다르면 재료 차이(도메인 차이)부터 의심합니다.

- **맞는 부분**: 실습 1–3은 "레시피 재현", 실습 4는 "내 재료로 만들기", 실습 5는 "손님에게 내기 전 안전 검사"입니다. 순서를 건너뛰면 문제가 어디서 생겼는지 알 수 없습니다.
- **틀리는 부분**: 레시피는 대개 마음대로 바꿔 팔아도 되지만, 데이터와 모델 가중치에는 **라이선스**가 붙어 있습니다. 그리고 요리는 맛이 조금 달라도 괜찮지만, IAC 분할은 1–2 mm 차이가 신경 손상으로 이어질 수 있습니다.

정확히 말하면, 이 장은 **공개 자원으로 기준 성능을 재현하고, 같은 평가 방법으로 우리 데이터에서 성능 차이를 측정하고, 안전에 중요한 구조는 별도 절차로 검증하는** 순서를 실습으로 옮긴 것입니다.

## 3. 개념 설명

### 3.1 실습 1: DentalSegmentator를 3D Slicer에서 돌리기

- **왜 필요한가**: 코드를 한 줄도 쓰지 않고 "공개 모델이 CBCT에서 무엇을 얼마나 잘하는지" 눈으로 보는 가장 빠른 방법입니다. 이후 실습의 비교 기준(baseline)도 됩니다.
- **무엇인가**: DentalSegmentator는 nnU-Net v2로 학습한 5개 구조 분할 모델(상악·상부 두개골, 하악, 상악 치아, 하악 치아, 하악관)입니다. 가중치는 CC BY 4.0, Slicer 확장은 Apache-2.0입니다([리뷰](../2024/2024_Dot_DentalSegmentator.md)).
- **어떻게 하나** (공식 README 기준):
  1. 3D Slicer **5.8.0 이상**(최신 안정판)을 설치합니다.
  2. Extensions Manager에서 `DentalSegmentator`를 검색해 설치하고 Slicer를 재시작합니다.
  3. 모듈 목록의 Segmentation → DentalSegmentator로 들어갑니다. **처음 실행할 때** PyTorch, nnU-Net v2, 모델 가중치 등 의존성이 자동 설치됩니다. 자동 설치가 실패하면 GitHub Releases의 zip을 내려받아 `DentalSegmentator/Resources/ML`에 풀면 됩니다.
  4. 공개 스캔은 Slicer의 **Sample Data 모듈에 있는 CBCT Dental Surgery 샘플 볼륨**을 씁니다. 자체 DICOM은 `DCM` 버튼으로 불러옵니다.
  5. 첫 드롭다운에서 볼륨을 고르고 `Apply`를 누릅니다. CUDA GPU가 없으면 CPU로 돌릴지 묻고, 훨씬 오래 걸립니다. Apple Silicon Mac에서는 GPU 가속이 지원되지 않습니다. Linux·WSL에서 "done with volume"에서 멈추면 대개 메모리 부족이며, README는 RAM 32 GB 이상이나 SSD에 16 GB 스왑을 권합니다.
  6. 결과 5개 segment를 Segment Editor로 살펴보고 `Export segmentation`으로 저장합니다.
- **관찰할 것**: 하악관이 끊긴 곳이 있는지, 금속 보철 주변에서 치아 마스크가 번지는지, 상악 클래스에 두개골 상부가 섞이는지 기록합니다. 논문을 쓰거나 발표할 때는 README가 요구하는 대로 Dot et al.(2024)과 nnU-Net 논문을 인용합니다.

### 3.2 실습 2: ToothFairy2로 nnU-Net v2 학습하기

- **왜 필요한가**: DentalSegmentator는 치아를 상·하 덩어리로만 나누고 IAC 좌우를 구분하지 않습니다. 우리에게 필요한 **FDI 치아 번호 + 턱뼈 + 좌/우 IAC**를 한 모델로 얻으려면 ToothFairy2 같은 다구조 데이터로 직접 학습해야 합니다.
- **무엇인가**: ToothFairy2는 CBCT 480 볼륨(Set A 417개, 접두어 P / Set B 63개, 접두어 F), 42개 악안면 클래스입니다. 공식 페이지에 따르면 MHA 형식이고 nnU-Net 데이터셋 형식(`dataset.json` 포함)을 따릅니다. 다운로드에는 계정이 필요합니다([데이터 페이지](https://ditto.ing.unimore.it/toothfairy2/)). 같은 페이지는 **ToothFairy2가 더 이상 갱신되지 않으며 ToothFairy3(532 볼륨, 77 클래스, NIfTI)의 부분집합**이라고 밝히고, 새 작업에는 ToothFairy3를 권합니다([ToothFairy3](https://ditto.ing.unimore.it/toothfairy3/)).
- **어떻게 하나** (nnU-Net v2 공식 문서 기준):

**(1) 설치와 환경 변수.** PyTorch를 먼저 설치한 뒤 `pip install nnunetv2`로 설치합니다. nnU-Net은 세 경로를 환경 변수로 받습니다.

```powershell
# Windows PowerShell (현재 세션)
$Env:nnUNet_raw = "D:/nnunet/nnUNet_raw"
$Env:nnUNet_preprocessed = "D:/nnunet/nnUNet_preprocessed"
$Env:nnUNet_results = "D:/nnunet/nnUNet_results"
```

```bash
# Linux (~/.bashrc에 넣으면 영구 적용)
export nnUNet_raw="/data/nnunet/nnUNet_raw"
export nnUNet_preprocessed="/data/nnunet/nnUNet_preprocessed"
export nnUNet_results="/data/nnunet/nnUNet_results"
```

**(2) 데이터 폴더.** `nnUNet_raw/DatasetXXX_이름/` 아래에 `imagesTr/`, `labelsTr/`, `dataset.json`을 둡니다. 영상 파일은 `{케이스}_{채널 4자리}.{확장자}`(예: `P001_0000.mha`), 라벨은 `{케이스}.{확장자}`(예: `P001.mha`)입니다. `.mha`는 nnU-Net이 지원하는 형식입니다. ToothSeg 저장소는 ToothFairy2를 **Dataset 112**로 씁니다. DentalSegmentator 가중치 zip도 `Dataset112_DentalSegmentator_v100`이라서, 같은 `nnUNet_results`에 둘 다 두면 ID가 겹칩니다. 직접 학습할 데이터는 겹치지 않는 번호(예: 212)를 쓰는 것이 안전합니다.

**(3) dataset.json.** 형식은 아래와 같습니다. **값은 내려받은 데이터에 들어 있는 파일을 그대로 쓰세요.** 아래 라벨 이름과 번호는 구조를 보여 주기 위한 예시입니다.

```json
{
  "channel_names": {"0": "CBCT"},
  "labels": {"background": 0, "Lower Jawbone": 1, "Upper Jawbone": 2, "Left IAC": 3, "Right IAC": 4},
  "numTraining": 480,
  "file_ending": ".mha"
}
```

nnU-Net 규칙상 **배경은 0이고 라벨 번호는 0, 1, 2, …처럼 연속이어야** 합니다. ToothFairy2 라벨 맵은 FDI 번호를 확장한 ID(0–48)를 쓴다고 보고되어 있으므로([챌린지 리뷰](../2026/2026_Bolelli_ToothFairy2Challenge.md)), 받은 파일의 라벨 값이 이미 연속 번호로 바뀌어 있는지, 아니면 직접 재매핑(0–41 등)하고 예측 후 FDI 번호로 되돌려야 하는지 확인해야 합니다(확인 필요). 첫 실행에는 `--verify_dataset_integrity`가 이런 문제를 잡아 줍니다.

**(4) 계획과 전처리 (ResEnc preset).**

```bash
nnUNetv2_plan_and_preprocess -d 212 -pl nnUNetPlannerResEncL --verify_dataset_integrity
```

ResEnc preset은 M(GPU 9–11 GB), L(24 GB), XL(40 GB)이 있습니다. 이후 학습과 예측에는 plans 이름 `-p nnUNetResEncUNetLPlans`(M이면 `nnUNetResEncUNetMPlans`)를 붙입니다.

**(5) 학습 (L/R mirroring 끄기).**

```bash
nnUNetv2_train 212 3d_fullres 0 -p nnUNetResEncUNetLPlans -tr nnUNetTrainerNoMirroring --npz
```

nnU-Net 기본 학습은 좌우 뒤집기(mirroring) 증강을 쓰는데, 그러면 좌 IAC와 우 IAC, 좌우 치아 번호가 섞입니다([ToothFairy2 리뷰](../2025/2025_Bolelli_ToothFairy2.md)). nnU-Net 소스의 `nnUNetTrainerNoMirroring`은 학습용 `mirror_axes`와 추론용 `inference_allowed_mirroring_axes`를 모두 `None`으로 두어 학습 증강과 추론 TTA의 뒤집기를 함께 끕니다. 같은 파일의 `nnUNetTrainer_onlyMirror01`은 3D에서 축 0과 1만 뒤집고 나머지 축은 뒤집지 않습니다(ToothSeg의 semantic branch가 이 계열을 씁니다). 이것이 좌우 축을 보존하는지는 데이터 배열의 축 순서와 방향에 달려 있으므로 직접 확인해야 합니다(확인 필요). 마지막 숫자 `0`은 fold 번호이고, 5개 fold를 모두 학습하려면 0–4를 차례로 돌립니다. `--npz`는 나중에 `nnUNetv2_find_best_configuration`으로 설정을 고를 때 필요합니다. 중단된 학습은 `--c`를 붙여 이어 갑니다.

**(6) 예측.**

```bash
nnUNetv2_predict -i 입력폴더 -o 출력폴더 -d 212 -c 3d_fullres -p nnUNetResEncUNetLPlans -tr nnUNetTrainerNoMirroring -f 0
```

`-f 0 1 2 3 4`(기본값)면 5개 fold 앙상블입니다. `--disable_tta`는 mirroring 형태의 test-time augmentation을 끕니다. sliding window 겹침은 `-step_size`(기본 0.5)로 정합니다(→ [7장](07_PatchInference.md)). ToothFairy2 Challenge 1위의 patch 160×320×320, 7 stage, 1500 epoch 설정은 기본 preset이 아니라 plans 파일을 직접 고쳐야 합니다([리뷰](../2026/2026_Bolelli_ToothFairy2Challenge.md)).

### 3.3 실습 3: 클래스별 Dice와 HD95를 mm로 재기

- **왜 필요한가**: 전체 평균 DSC 하나로는 IAC처럼 작고 중요한 구조의 실패가 묻힙니다. 42클래스 중 35개가 치아라서 평균이 치아 성능에 끌려갑니다.
- **무엇인가**: 클래스마다 Dice(겹침)와 HD95(경계 거리의 95퍼센타일, mm)를 따로 구합니다(→ [5장](05_LossAndMetrics.md)). 거리는 **voxel 개수가 아니라 mm**로 재야 하므로 voxel 간격 `s_x, s_y, s_z`를 곱해야 합니다.
- **어떻게 하나**:
  1. 예측과 정답을 같은 격자(같은 크기, 같은 spacing)에 놓습니다. nnU-Net 예측은 원본 격자로 되돌려 저장됩니다.
  2. 클래스 c마다 이진 마스크를 만들고 Dice를 계산합니다. 정답과 예측 모두 비어 있으면 Dice를 정의하지 않고(NaN) 평균에서 뺍니다. 한쪽만 비면 0으로 둡니다.
  3. 경계 voxel을 뽑아 **(z, y, x) 인덱스 차이에 각 축 spacing을 곱한 뒤** 거리를 계산하고, 양방향 거리의 95퍼센타일을 HD95로 씁니다. SimpleITK의 `GetSpacing()`은 (x, y, z) 순서이고 NumPy 배열은 (z, y, x) 순서라서 순서를 뒤집어 곱해야 합니다(→ [2장](02_MedicalImageData.md)).
  4. 실제로는 ToothFairy 챌린지 저장소의 평가 코드(MIT)나 검증된 라이브러리를 쓰고, 직접 짠 코드는 작은 예제로 교차 확인합니다. nnU-Net 학습이 끝나면 fold별 검증 결과 요약이 저장되는데, HD95가 들어 있지 않으면 따로 계산해야 합니다(확인 필요).
  5. 결과 표는 구조 그룹별(턱뼈, IAC 좌/우, 치아, 보철)로 나누고, IAC는 평균 외에 **최악 케이스**도 적습니다.

### 3.4 실습 4: 우리 장비 CBCT에서 점검하기 (도메인 차이)

- **왜 필요한가**: ToothFairy2 학습 데이터는 단일 기관·단일 장비(NewTom, 0.3 mm)이고, DentalSegmentator의 학습 CBCT도 사실상 한 기종입니다. 우리 장비에서는 성능이 달라질 수 있습니다.
- **무엇인가**: 학습 데이터와 실제 사용 데이터의 분포 차이를 **도메인 차이(domain shift)**라고 합니다. CBCT에서 흔한 원인은 아래와 같습니다.

| 점검 항목 | 왜 문제인가 | 확인 방법 |
| --- | --- | --- |
| 제조사·모델 | 재구성 알고리즘, 잡음, 밝기 분포가 다름 | DICOM 태그(Manufacturer, Model) 기록 |
| FOV | 작은 FOV는 턱 일부만 보여 위치 단서가 사라짐 | 볼륨 크기(mm) 계산, 작은 FOV를 따로 집계 |
| voxel 크기 | 0.1–0.4 mm 차이는 리샘플링 후 얇은 IAC 경계에 영향 | spacing 기록, 학습 spacing과 비교 |
| 밝기 단위 | HU로 보정되지 않은 gray value일 수 있음(→ [1장](01_CBCTImaging.md)) | 공기·연조직·법랑질 평균값 비교 |
| 금속 | 임플란트, 크라운, 교정 장치의 줄무늬 아티팩트 | 금속 유무로 나눠 성능 집계 |
| 촬영 보조물 | 바이트 블록, 턱받침, 로봇 마커가 치아·보철로 오인식될 수 있음 | 연결 요소 후처리, ROI 크롭 |

- **어떻게 하나**: (1) 자체 CBCT 10–20건을 골라(금속 있음/없음, 큰/작은 FOV를 섞어) 전문가가 IAC와 턱뼈를 라벨링합니다. (2) DentalSegmentator와 실습 2 모델을 같은 평가 코드로 돌립니다. (3) 항목별로 나눠 Dice, HD95, IAC 최대 거리를 비교합니다. (4) 차이가 크면 자체 라벨로 미세조정하고, 학습에 쓰지 않은 자체 케이스로 다시 평가합니다. 환자 데이터는 비식별화 후 사내 규정에 따라 다룹니다.

### 3.5 실습 5: IAC 안전 점검 흐름

- **왜 필요한가**: 상위 모델의 IAC HD95도 약 1.5–2 mm이고 단절 사례가 있습니다([ToothFairy2 Challenge 리뷰](../2026/2026_Bolelli_ToothFairy2Challenge.md)). 로봇 경로가 IAC를 피하는 데 쓰려면 평균 지표만으로는 부족합니다.
- **무엇인가**: 모델 출력에 **자동 검사 + 모델 간 비교 + 전문가 검수**를 겹겹이 거는 절차입니다(→ [9장](09_IACThinStructures.md)).
- **어떻게 하나**:

```mermaid
flowchart TD
    A["IAC 예측 (좌, 우)"] --> B{"좌우 각각<br/>연결 요소가 1개인가?"}
    B -->|"아니오 (끊김)"| R["전문가 검수 필수"]
    B -->|"예"| C{"관 길이와 위치가<br/>해부학적으로 그럴듯한가?<br/>(하악공에서 이공까지)"}
    C -->|"아니오"| R
    C -->|"예"| D["두 번째 모델과 비교<br/>(예: DentalSegmentator 하악관)"]
    D --> E{"두 모델 경계 차이가<br/>기준(예: 1 mm) 이내인가?"}
    E -->|"아니오"| R
    E -->|"예"| F["계획 임플란트와 IAC 사이<br/>signed 최단거리 계산"]
    R --> F
    F --> G{"거리가 안전 마진<br/>(분할 + 정합 + 기구 오차)보다 큰가?"}
    G -->|"아니오"| X["계획 수정 또는 수동 계획"]
    G -->|"예"| OK["로봇 계획에 사용 (기록 남김)"]
```

거리는 부호 있는 거리(signed distance)로 재서 침범 깊이까지 봅니다(AACNet 리뷰의 교훈, [리뷰](../2026/2026_AACN_ToothSeg.md)). 안전 마진에 들어갈 오차 합산은 [12장 연습문제 8-6](12_CBCT_IOS_Fusion.md)을 참고하세요.

### 3.6 라이선스 체크리스트

| 자원 | 라이선스 (확인 출처) | 제품 사용 관점 |
| --- | --- | --- |
| DentalSegmentator 가중치 | CC BY 4.0 (Zenodo, [리뷰](../2024/2024_Dot_DentalSegmentator.md)) | 출처 표기 시 상업 이용·미세조정 허용. 학습 데이터 출처와 인허가 영향은 별도 검토 |
| SlicerDentalSegmentator 확장 | Apache-2.0 ([리뷰](../2024/2024_Dot_DentalSegmentator.md)) | 허용적 라이선스 |
| nnU-Net 코드 | Apache-2.0 | 허용적 라이선스 |
| ToothFairy2 데이터 | 리뷰와 Grand Challenge 페이지는 CC BY-SA, **현재 공식 다운로드 페이지는 CC BY-NC-SA 4.0** (2026-12-10 확인) | 두 표기가 다름(확인 필요). 확인 전까지 **비상업으로 가정**하고 연구용으로만 사용 |
| ToothFairy3 데이터 | CC BY-NC-SA 4.0 ([데이터 페이지](https://ditto.ing.unimore.it/toothfairy3/)) | 비상업. 제품 학습에는 별도 허가 필요 |
| CC BY-SA·NC-SA 데이터로 학습한 가중치 | 파생물 해당 여부 해석이 갈림 | 제품 탑재 전 법무 검토 필수 |
| STSR 2025 데이터 | CC BY-NC-ND ([리뷰](../2025/2025_STSRChallenge.md)) | 상업 이용, 가공물 배포 금지. 내부 연구 비교용 |
| ToothFairy 챌린지 코드·참가팀 구현 | 코드 MIT, 팀별 가중치 라이선스는 미확인 | 가중치는 팀별로 확인 |
| nnInteractive 가중치 | CC BY-NC-SA 4.0 (코드는 Apache-2.0) | 라벨링 도구로 쓸 때도 법무 검토 |

### 3.7 주간 계획 (6주 예시)

| 주 | 목표 | 산출물 | 완료 기준 |
| --- | --- | --- | --- |
| 1 | 실습 1, 환경 구축, 라이선스 확인 요청 | Slicer 결과 캡처, 관찰 기록, 법무 질의서 | 샘플 CBCT에서 5개 구조가 나오고, 실패 유형을 3가지 이상 기록 |
| 2 | ToothFairy2(또는 3) 내려받기, dataset.json·라벨 번호 점검, 전처리 | `--verify_dataset_integrity` 통과 로그, 라벨 매핑 표 | 라벨 연속성, spacing, 케이스 수 확인 |
| 3 | ResEnc(M 또는 L) + NoMirroring으로 fold 0 학습 | 학습 곡선, fold 0 검증 결과 | 학습이 끝나고 검증 Dice가 리뷰 보고 범위와 크게 다르지 않음 |
| 4 | 실습 3 평가 코드 작성·교차 확인, 나머지 fold 학습 시작 | 클래스별 Dice·HD95 표(그룹별, IAC 최악 케이스 포함) | 손계산 예제와 평가 코드 결과 일치 |
| 5 | 실습 4: 자체 CBCT 10–20건 라벨링과 평가 | 도메인 차이 보고서(장비, FOV, 금속별) | DentalSegmentator와 자체 모델 비교 완료 |
| 6 | 실습 5: IAC 안전 점검 프로토타입, 다음 분기 계획 | 점검 스크립트, 사례별 판정표, 미세조정 계획 | 모든 자체 케이스에 안전 판정과 근거가 붙음 |

## 4. 수식

계획을 세울 때 필요한 어림 계산 세 가지입니다.

$$
n_{val} = \frac{N}{K}, \qquad n_{train} = N - n_{val}
$$

$$
L' = \operatorname{round}\!\left( L \cdot \frac{s_{old}}{s_{new}} \right), \qquad
n_{steps} = \left\lceil \frac{L' - p}{\gamma\, p} \right\rceil + 1 \quad (L' > p), \qquad n_{steps} = 1 \quad (L' \le p)
$$

$$
\text{메모리} = C \cdot D \cdot H \cdot W \cdot b
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `N, K` | 데이터 개수, fold 수 | 개 |
| `n_train, n_val` | fold 하나의 학습, 검증 개수 | 개 (나누어떨어지지 않으면 fold마다 1개 차이) |
| `L, L'` | 한 축의 voxel 수 (리샘플링 전, 후) | voxel |
| `s_old, s_new` | 원래 voxel 간격, 학습에 쓰는 voxel 간격 | mm |
| `p` | 그 축의 patch 크기 | voxel |
| `gamma` | step 비율 (nnU-Net `-step_size`, 기본 0.5) | 0–1 |
| `n_steps` | 그 축의 sliding window 위치 수 | 개 |
| `C` | 클래스 개수 (배경 포함) | 개 |
| `D, H, W` | 볼륨 크기 | voxel |
| `b` | 원소 하나의 바이트 수 (float32 4, float16 2) | 바이트 |

**말로 풀면**: 교차검증은 데이터를 $K$조각으로 나눠 한 조각씩 검증에 씁니다. sliding window는 patch를 patch 크기의 $\gamma$배씩 옮기며 마지막 위치가 끝에 닿도록 개수를 정하고(→ [7장](07_PatchInference.md)), 전체 패치 수는 세 축 개수의 곱입니다. 마지막 식은 볼륨 전체의 클래스별 확률(또는 logit)을 한꺼번에 들고 있을 때의 메모리입니다. 실제 nnU-Net이 이 배열을 어떤 정밀도로 GPU와 CPU 중 어디에 두는지는 버전과 옵션에 따라 다릅니다(확인 필요).

## 5. 손으로 풀어 보는 예제

**예제 5-1. 데이터 분할.** ToothFairy2 학습 480개를 5-fold로 나눕니다.

- $n_{val} = 480 / 5 = 96$, $n_{train} = 480 - 96 = 384$ (5개 fold 모두 같음)

**예제 5-2. 볼륨 크기와 패치 수.** 0.3 mm 등방성 CBCT의 실제 크기가 120 × 150 × 150 mm(D, H, W)라고 가정합니다(학습 spacing과 같아서 리샘플링 없음).

**1단계: voxel 수.** $120 / 0.3 = 400$, $150 / 0.3 = 500$이므로 400 × 500 × 500 = 100,000,000 voxel입니다. float32 영상 하나는 $10^8 \times 4 = 4 \times 10^8$ 바이트 $= 381.47$ MiB입니다.

**2단계: ToothFairy2 Challenge 1위 patch 160 × 320 × 320, $\gamma = 0.5$**

- D축: $\lceil (400 - 160) / 80 \rceil + 1 = \lceil 3 \rceil + 1 = 4$
- H, W축: $\lceil (500 - 320) / 160 \rceil + 1 = \lceil 1.125 \rceil + 1 = 3$
- 총 $4 \times 3 \times 3 = 36$개

**3단계: 기본 계획 patch 80 × 160 × 160 (ToothFairy2 논문 기준)**

- D축: $\lceil 320 / 40 \rceil + 1 = 9$, H·W축: $\lceil 340 / 80 \rceil + 1 = \lceil 4.25 \rceil + 1 = 6$
- 총 $9 \times 6 \times 6 = 324$개. 패치가 작으면 추론할 패치 수가 9배 늘어납니다.

**4단계: 확률 지도 메모리.** 42개 구조 + 배경으로 $C = 43$이라고 가정합니다(실제 개수는 dataset.json에서 확인 필요).

- float32: $43 \times 10^8 \times 4 = 1.72 \times 10^{10}$ 바이트 $= 16.02$ GiB
- float16: 그 절반인 8.01 GiB

클래스가 많은 CBCT 분할에서 RAM을 많이 요구하는 이유입니다(DentalSegmentator README도 Linux·WSL에서 RAM 32 GB 이상을 권합니다).

**5단계: 학습 시간.** nnU-Net 문서는 A100 40 GB 1장 기준 fold 하나에 ResEnc M 약 12 h, L 약 35 h, XL 약 66 h로 추정합니다. 5-fold면 M은 60 h(2.5일), L은 175 h(7.3일)입니다. 우리 GPU에서는 다를 수 있으므로 fold 0을 먼저 돌려 실측합니다.

## 6. 코드로 확인

```python
import numpy as np

# (1) ToothFairy2 학습 480개를 5-fold로 나누기
N, K = 480, 5
val = np.array_split(np.arange(N), K)
print("fold별 (학습, 검증):", [(N - len(v), len(v)) for v in val])

# (2) 0.3 mm 등방성 볼륨: 실제 크기 120 x 150 x 150 mm (D, H, W)
extent = np.array([120., 150., 150.]); s = 0.3
shape = np.round(extent / s).astype(int)
nvox = int(shape.prod())          # 파이썬 int로 (넘침 방지)
print("볼륨 크기", shape, "voxel 수", nvox, "float32", round(nvox * 4 / 2**20, 2), "MiB")

# (3) sliding window 패치 수 (step = 패치의 0.5배)
def n_steps(L, p, step=0.5):
    if L <= p: return 1                      # 패치보다 작으면 패딩 후 1개
    return int(np.ceil((L - p) / (p * step))) + 1
for patch in [(160, 320, 320), (80, 160, 160)]:
    n = [n_steps(L, p) for L, p in zip(shape, patch)]
    print("patch", patch, "축별", n, "총", int(np.prod(n)))

# (4) 클래스 확률 지도 메모리 (C = 43 가정: 42 구조 + 배경, dataset.json으로 확인 필요)
C = 43
for name, b in [("float32", 4), ("float16", 2)]:
    print(f"확률 지도 {name}: {C * nvox * b / 2**30:.2f} GiB")

# (5) 학습 시간: nnU-Net 문서의 A100 40GB 추정치 (M 12 h, L 35 h, XL 66 h, fold 1개)
for name, h in [("ResEnc M", 12), ("ResEnc L", 35)]:
    print(f"{name}: fold 1개 {h} h, 5-fold {5 * h} h = {5 * h / 24:.1f}일")

# 출력:
# fold별 (학습, 검증): [(384, 96), (384, 96), (384, 96), (384, 96), (384, 96)]
# 볼륨 크기 [400 500 500] voxel 수 100000000 float32 381.47 MiB
# patch (160, 320, 320) 축별 [4, 3, 3] 총 36
# patch (80, 160, 160) 축별 [9, 6, 6] 총 324
# 확률 지도 float32: 16.02 GiB
# 확률 지도 float16: 8.01 GiB
# ResEnc M: fold 1개 12 h, 5-fold 60 h = 2.5일
# ResEnc L: fold 1개 35 h, 5-fold 175 h = 7.3일
```

5절 손계산과 같습니다. `nvox`를 파이썬 `int`로 바꾼 이유는, Windows의 일부 NumPy 버전에서 기본 정수가 32비트라서 `43 × 10^8 × 4`가 넘침(overflow)으로 틀린 값이 나오기 때문입니다. 실제로 이 코드를 처음 짤 때 그 문제를 겪었습니다. 실제 nnU-Net도 sliding window 위치를 같은 방식으로 정하지만, 정확한 구현은 nnU-Net 소스를 기준으로 하세요.

## 7. 자주 하는 오해

- ❌ **오해**: nnU-Net 기본 설정으로 학습하면 좌우 IAC도 알아서 구분한다.
  ✅ **실제**: 기본 학습은 좌우 뒤집기 증강을 써서 좌우 라벨이 섞입니다. `-tr nnUNetTrainerNoMirroring`처럼 mirroring을 끈 trainer로 학습해야 합니다.
- ❌ **오해**: 평균 Dice가 리뷰 수치와 비슷하면 재현에 성공한 것이다.
  ✅ **실제**: 평균은 35개 치아 클래스에 끌려갑니다. IAC 좌우의 Dice, HD95, 최악 케이스, 단절 여부를 따로 확인해야 합니다.
- ❌ **오해**: HD95는 voxel 단위로 재도 비교에 문제가 없다.
  ✅ **실제**: spacing이 다른 데이터끼리는 voxel 거리를 비교할 수 없고, 비등방성 데이터에서는 축마다 1 voxel의 길이가 다릅니다. 반드시 축별 spacing을 곱해 mm로 계산합니다.
- ❌ **오해**: 공개 데이터 페이지의 라이선스는 한 번 확인하면 끝이다.
  ✅ **실제**: ToothFairy2는 챌린지 페이지(CC BY-SA)와 현재 다운로드 페이지(CC BY-NC-SA 4.0)의 표기가 다릅니다. 내려받은 날짜와 표기를 기록하고, 제품에 쓰기 전에 법무 검토를 받습니다.
- ❌ **오해**: 공개 모델이 공개 테스트에서 잘 되면 우리 장비에서도 잘 된다.
  ✅ **실제**: 학습 데이터가 소수 장비에 몰려 있어, 제조사·FOV·금속에 따라 성능이 달라질 수 있습니다. 우리 데이터로 측정하기 전까지는 성능을 모른다고 봐야 합니다.

## 8. 연습문제

**문제 8-1 (★).** ToothFairy2로 학습할 때 L/R mirroring 증강을 끄는 이유를 설명하고, nnU-Net v2에서 이를 끄는 방법 하나를 쓰세요.

<details><summary>정답과 풀이</summary>

좌우를 뒤집은 영상에 원래 라벨을 그대로 쓰면 "왼쪽 IAC" 라벨이 오른쪽 위치에 붙는 학습 예가 생겨, 모델이 좌우를 구분하지 못하고 좌 IAC와 우 IAC, 좌우 FDI 번호를 섞습니다. 방법: `nnUNetv2_train 212 3d_fullres 0 -tr nnUNetTrainerNoMirroring` 처럼 mirroring을 끈 trainer를 지정합니다. 이 trainer는 학습 증강과 추론 TTA의 mirroring을 모두 끕니다. 예측할 때도 같은 `-tr`을 지정합니다.

</details>

**문제 8-2 (★).** 아래 세 자원 중 출처 표기만으로 제품 모델의 시작점으로 쓸 수 있는 것과, 제품 학습에 쓰면 안 되는 것을 고르세요: (a) DentalSegmentator 가중치, (b) STSR 2025 데이터, (c) ToothFairy3 데이터.

<details><summary>정답과 풀이</summary>

(a)는 CC BY 4.0이라 출처 표기 시 상업 이용과 미세조정이 허용됩니다(학습 데이터 출처, 인허가 영향은 별도 검토). (b)는 CC BY-NC-ND로 상업 이용과 가공물 배포가 금지되어 제품 학습에 쓸 수 없습니다. (c)는 CC BY-NC-SA 4.0으로 비상업 조건이 있어 별도 허가 없이 제품 학습에 쓸 수 없습니다.

</details>

**문제 8-3 (★★).** ToothFairy2 480개 중 48개를 내부 최종 테스트용으로 떼어 놓고, 나머지로 5-fold 교차검증을 합니다. fold마다 학습과 검증 개수는 얼마인가요?

<details><summary>정답과 풀이</summary>

남은 것은 432개이고 $432 / 5 = 86.4$라서 나누어떨어지지 않습니다. 검증 개수는 87, 87, 86, 86, 86개이고 학습 개수는 각각 345, 345, 346, 346, 346개입니다(`np.array_split`로 검산). 최종 테스트 48개는 어떤 fold의 학습·검증에도 쓰지 않습니다.

</details>

**문제 8-4 (★★).** 우리 장비는 0.2 mm 등방성으로 80 × 80 × 80 mm FOV(400 × 400 × 400 voxel)를 찍습니다. 학습 spacing 0.3 mm로 리샘플링한 뒤 patch 160 × 320 × 320, step 0.5로 추론하면 축별 voxel 수와 패치 수는 얼마인가요?

<details><summary>정답과 풀이</summary>

- 리샘플링 후 한 축: $\operatorname{round}(400 \times 0.2 / 0.3) = \operatorname{round}(266.67) = 267$ voxel
- D축(patch 160): $\lceil (267 - 160) / 80 \rceil + 1 = \lceil 1.3375 \rceil + 1 = 3$
- H, W축(patch 320): $267 \le 320$이므로 패딩 후 1개
- 총 $3 \times 1 \times 1 = 3$개

작은 FOV는 patch보다 작아서 패딩이 생깁니다. 학습 때 본 "넓은 FOV" 맥락이 없어 성능이 떨어질 수 있으므로, 작은 FOV 케이스를 따로 집계해야 합니다.

</details>

**문제 8-5 (★★).** voxel 간격이 $(s_z, s_y, s_x) = (0.4, 0.3, 0.3)$ mm인 볼륨에서 정답 경계점과 예측 경계점이 인덱스로 $(2, 1, 1)$만큼 떨어져 있습니다. voxel 단위 거리와 mm 거리를 각각 구하세요.

<details><summary>정답과 풀이</summary>

- voxel 단위: $\sqrt{2^2 + 1^2 + 1^2} = \sqrt{6} = 2.449$
- mm: $\sqrt{(2 \times 0.4)^2 + (1 \times 0.3)^2 + (1 \times 0.3)^2} = \sqrt{0.64 + 0.09 + 0.09} = \sqrt{0.82} = 0.9055$ mm

voxel 거리에 평균 spacing을 곱하는 식으로 어림하면 틀립니다. 축별로 곱한 뒤 거리를 구해야 합니다.

</details>

**문제 8-6 (★★★, 우리 프로젝트).** 자체 CBCT 12건으로 실습 4를 했더니 다음과 같은 **가상의 결과**가 나왔습니다. ① 금속 임플란트가 있는 4건에서 IAC 예측의 연결 요소가 한쪽에 2개 이상(끊김)이었고, 나머지 8건은 좌우 각각 1개였습니다. ② 작은 FOV(약 5 × 5 cm) 3건에서 하악골 Dice가 다른 케이스보다 눈에 띄게 낮았습니다. ③ 바이트 블록이 1건에서 "크라운"으로 분할되었습니다. 각 결과에 대해 원인 가설과 다음 조치를 하나씩 제시하고, 로봇 계획에 바로 쓸 수 있는 케이스 범위를 정하세요.

<details><summary>정답과 풀이</summary>

예시 답안입니다.

- ① 원인 가설: 금속 줄무늬 아티팩트가 IAC 주변 대비를 가립니다. 학습 데이터에 금속 케이스가 적습니다(ToothFairy2의 보철 클래스도 성능이 낮음). 조치: 금속 케이스를 라벨링해 미세조정 데이터에 추가하고, 그 전까지는 금속 케이스의 IAC를 3.5절 흐름의 "전문가 검수 필수"로 보냅니다.
- ② 원인 가설: 학습은 넓은 FOV 위주라서, 작은 FOV에서는 위치 단서가 사라지고 패딩이 생깁니다(문제 8-4). 조치: 작은 FOV를 별도 집계하고, 작은 FOV 자체 데이터로 미세조정하거나 작은 FOV를 흉내 내는 crop 증강을 넣습니다.
- ③ 원인 가설: 학습 데이터에 없는 촬영 보조물이 치아·보철처럼 밝게 보입니다. 조치: 치열 ROI 밖의 연결 요소를 지우는 후처리, 바이트 블록 라벨 추가.
- 바로 쓸 수 있는 범위: 금속이 없고 넓은 FOV인 케이스 중 3.5절 자동 검사를 모두 통과한 케이스만 "조건부 사용"으로 두고, 그마저도 전문가 확인 기록을 남깁니다. 나머지는 수동 계획 또는 검수 후 사용입니다. 표본이 12건뿐이므로 이 판단은 임시이며 데이터를 늘려 다시 평가합니다.

</details>

**문제 8-7 (★★★).** 우리 GPU는 24 GB 1장이고, A100 40 GB보다 학습이 1.5배 느리다고 가정합니다. ResEnc L과 M 각각에 대해 5-fold 학습 시간을 일 단위로 구하고, 3.7절 계획의 3–4주차(GPU 사용 가능 약 14일, 다른 실험과 공유)에 어떤 전략이 맞는지 제안하세요.

<details><summary>정답과 풀이</summary>

- ResEnc L: fold 하나 $35 \times 1.5 = 52.5$ h, 5-fold $262.5$ h $= 10.94$일
- ResEnc M: fold 하나 $12 \times 1.5 = 18$ h, 5-fold $90$ h $= 3.75$일

L 5-fold는 14일 중 11일을 차지해 다른 실험이 거의 못 돌아갑니다. 제안: ① fold 0만 L로 먼저 돌려(약 2.2일) 실측 시간과 성능을 확인하고, ② 비교 실험(예: mirroring 켜기/끄기)은 M으로 하며, ③ 최종 모델만 L 5-fold로 돌립니다. 24 GB는 L preset의 요구 VRAM이므로 다른 프로세스와 GPU 메모리를 나눠 쓰면 L이 실패할 수 있다는 점도 고려합니다. 1.5배는 가정이므로 fold 0 실측으로 바꿔 다시 계산합니다.

</details>

## 9. 정리

- ☐ DentalSegmentator를 3D Slicer에서 설치·실행하고, 출력 5개 구조에서 실패 유형을 기록할 수 있다
- ☐ ToothFairy2를 nnU-Net v2 형식으로 준비하고, ResEnc preset과 mirroring을 끈 trainer로 학습·예측하는 명령을 쓸 수 있다
- ☐ 클래스별 Dice와 HD95를 축별 spacing을 반영해 mm로 계산해야 하는 이유를 설명할 수 있다
- ☐ 우리 장비 데이터의 도메인 차이(제조사, FOV, voxel, 금속, 보조물)를 점검하는 절차와 IAC 안전 점검 흐름을 설명할 수 있다
- ☐ 데이터 분할 개수, 패치 수, 메모리, 학습 시간을 어림하고, 사용하는 데이터·가중치의 라이선스 조건을 표로 정리할 수 있다

## 10. 더 알아보기

- 논문 리뷰: [DentalSegmentator](../2024/2024_Dot_DentalSegmentator.md) — 실습 1의 모델, 가중치 CC BY 4.0, 평가 프로토콜(DSC + NSD)
- 논문 리뷰: [ToothFairy2](../2025/2025_Bolelli_ToothFairy2.md) — 실습 2의 데이터, mirroring 제거·깊이 증가·후처리의 효과
- 논문 리뷰: [ToothFairy2 Challenge](../2026/2026_Bolelli_ToothFairy2Challenge.md) — 우승 레시피와 IAC 성능 기대치
- 논문 리뷰: [ToothSeg](../2025/2025_ToothSeg.md) — ToothFairy2 기반 instance와 FDI 학습 코드
- 논문 리뷰: [STSR 2025](../2025/2025_STSRChallenge.md), [AACNet](../2026/2026_AACN_ToothSeg.md) — 라이선스 주의 사례와 거리 기반 검증 프로토콜
- 공식 문서: [SlicerDentalSegmentator](https://github.com/gaudot/SlicerDentalSegmentator) · [nnU-Net 사용법](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/how_to_use_nnunet.md) · [데이터셋 형식](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md) · [ResEnc preset](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/resenc_presets.md) · [환경 변수](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/set_environment_variables.md) · [ToothFairy2 데이터](https://ditto.ing.unimore.it/toothfairy2/) · [ToothFairy3 데이터](https://ditto.ing.unimore.it/toothfairy3/)
- 이전 장: [12장 CBCT와 IOS 융합](12_CBCT_IOS_Fusion.md), [13장 2026 최신 동향](13_Trends2026.md)
- IOS 쪽 실습: [IOS 14장 실습 로드맵](../../ios/study/14_HandsOn.md)
- 처음으로: [CBCT 학습 자료 목차](README.md)
- 용어 정리: [용어집](Glossary.md)
