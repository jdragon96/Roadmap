# 9장. 3DGS 확장

> **이 장의 목표**: 이 장을 다 읽으면 3DGS의 네 가지 약점(줌 인·아웃 aliasing, 부정확한 표면, 큰 용량, 왜곡 카메라)을 각각 어떤 방법(Mip-Splatting, 2DGS, 압축, 3DGUT)이 어떻게 고치는지 설명하고, 용량과 필터 크기를 직접 계산하며, 도구와 파일 형식을 고를 수 있습니다.
>
> **선수 장**: [7장 빠른 NeRF와 anti-aliasing](07_FastAndAntiAliased.md), [8장 3D Gaussian Splatting](08_3DGS.md) · **소요 시간**: 약 50분 · **난이도**: ★★★

## 0. 먼저 풀어 보기

**문제 0-1.** 연필로 아주 가는 선을 그린 그림을 스캔했습니다. 스캐너 해상도가 0.1 mm인데 선의 굵기는 0.01 mm입니다. 이 그림을 10배 확대해 출력하면 선이 원래처럼 0.01 mm × 10 = 0.1 mm 굵기로 보일까요?

<details><summary>정답 (이 장을 다 읽은 뒤 열어 보세요)</summary>

알 수 없습니다. 스캐너는 0.1 mm보다 가는 구조를 구분하지 못하므로 선의 진짜 굵기 정보가 없습니다. 3DGS는 이런 상황에서 Gaussian을 실제보다 얇게 만들어 두는 경향이 있어, 확대(줌 인)하면 선이 너무 가늘게 끊겨 보입니다. Mip-Splatting은 "학습 카메라가 볼 수 있었던 것보다 가는 Gaussian은 만들지 않는다"는 규칙으로 이를 막습니다.

</details>

**문제 0-2.** 3DGS 장면 하나가 700 MB입니다. Gaussian 하나의 숫자 59개 중 48개가 색(SH)입니다. 용량을 가장 쉽게 줄이려면 어디부터 손대야 할까요?

<details><summary>정답</summary>

색(SH)입니다. SH degree를 3에서 1로 낮추면 59개가 23개로 줄어듭니다(5절 예제 5-1). 그다음이 Gaussian 개수 줄이기(pruning)와 숫자 정밀도 줄이기(fp16, 양자화)입니다.

</details>

## 1. 한 장으로 보기

```mermaid
flowchart LR
    G["8장 3DGS<br/>실시간, 고화질"] --> P1["약점 1: 줌 인·아웃 아티팩트"]
    G --> P2["약점 2: 표면이 부정확"]
    G --> P3["약점 3: 장면당 수백 MB"]
    G --> P4["약점 4: 핀홀 카메라만 가정"]
    P1 --> F1["Mip-Splatting<br/>3D smoothing + 2D Mip filter"]
    P2 --> F2["2DGS<br/>납작한 원판 + ray-splat 교차<br/>TSDF로 mesh"]
    P3 --> F3["압축<br/>pruning, SH 축소, 양자화<br/>anchor 기반 Scaffold-GS, HAC"]
    P4 --> F4["3DGUT, 3DGRT<br/>unscented transform, ray tracing<br/>fisheye, rolling shutter"]
    F1 --> T["도구와 형식<br/>gsplat, splatfacto<br/>.ply, .spz, glTF"]
    F2 --> T
    F3 --> T
    F4 --> T
```

네 약점은 서로 독립적이라 한 방법이 모두를 고치지 않습니다. 우리 프로젝트에서는 네 가지가 모두 문제가 되므로(연습문제 8-8), 각각의 해법을 알아 두고 조합해야 합니다.

## 2. 직관

**비유 1: 가장 가까이서 본 사람보다 세밀하게 그리지 않기 (Mip-Splatting).** 여러 사람이 서로 다른 거리에서 조각상을 보고 묘사를 모아 그림을 그린다고 합시다. 가장 가까이서 본 사람도 1 mm보다 작은 무늬는 못 봤다면, 그림에 0.1 mm 무늬를 그려 넣는 것은 지어낸 것입니다. Mip-Splatting은 Gaussian마다 "가장 자세히 본 학습 카메라"의 해상도를 기준으로 그보다 가는 Gaussian을 허용하지 않습니다.

- **맞는 부분**: 학습 데이터의 최대 해상도(Nyquist 한계)로 디테일의 상한을 정한다는 원리가 정확합니다.
- **틀리는 부분**: 사람의 묘사는 말로 전달되지만, Mip-Splatting의 제한은 Gaussian 공분산에 작은 등방 분산을 **더하는** 구체적인 연산입니다(4절 식 1).

**비유 2: 공 대신 동전 (2DGS).** 3DGS의 Gaussian은 솜뭉치 같아서 표면이 어디인지 애매합니다. 2DGS는 솜뭉치를 납작하게 눌러 **동전(원판)** 으로 만듭니다. 동전은 앞면 방향(법선)이 분명하고, 표면에 딱 붙어 있습니다.

- **맞는 부분**: 원판은 법선이 정의되고, 어느 방향에서 봐도 같은 위치에서 광선과 만나므로 depth가 일관됩니다.
- **틀리는 부분**: 동전은 테두리가 날카롭지만, 2D Gaussian 원판은 중심에서 멀어질수록 흐려지는 반투명 원판입니다.

## 3. 개념 설명

### 3.1 줌 인·아웃 aliasing과 Mip-Splatting

- **왜 필요한가**: 3DGS는 학습과 같은 해상도·거리에서는 잘 되지만, 카메라가 **가까워지면**(줌 인) Gaussian이 너무 얇아 끊기는 erosion과 고주파 노이즈가, **멀어지면**(줌 아웃) 번지고 밝아지는 dilation과 aliasing이 생깁니다. Mip-NeRF 360 데이터셋에서 1/8 해상도로 학습하고 8배 해상도로 렌더링하면 3DGS는 19.59 dB까지 떨어집니다([Mip-Splatting 리뷰](../2024/2024_Yu_MipSplatting.md) Table 3).
- **무엇인가**: 원인은 둘입니다. (1) 3D Gaussian 크기에 주파수 제약이 없어 최적화가 Gaussian을 실제보다 작게 만듭니다. 학습 해상도에서는 아래 (2) 덕분에 티가 안 나다가 줌 인하면 드러납니다. (2) 3DGS 구현은 화면의 2D 공분산에 항상 분산 0.3 픽셀²을 더하는 **dilation**을 씁니다. 줌 아웃해서 Gaussian이 화면에서 아주 작아져도 최소 크기가 고정이라 번지고 밝아집니다. Mip-Splatting(CVPR 2024)은 이 둘을 각각 필터로 고칩니다.
- **어떻게 하나**:
  1. **3D smoothing filter**: Gaussian k가 보이는 학습 카메라들 중 최대 샘플링 비율 `nu_k = max(f_n / d_n)`을 구합니다. f는 초점 거리(픽셀), d는 Gaussian까지의 깊이입니다. 1/`nu_k`는 그 카메라 픽셀 하나가 덮는 장면 길이입니다. 3D 공분산에 `0.2 / nu_k^2`만큼 등방 분산을 더해 이보다 가는 Gaussian이 생기지 않게 합니다. 학습이 끝나면 이 필터를 파라미터에 합쳐 렌더링 비용이 늘지 않습니다.
  2. **2D Mip filter**: dilation 대신 픽셀 하나의 면적 적분(box filter)을 흉내 내는 분산 0.1의 2D Gaussian을 더하고, **불투명도를 행렬식 비로 줄여 총량을 보존**합니다. 화면에 뿌려지는 "잉크의 총량"이 그대로라서, 작아진 Gaussian이 번져도 밝아지지 않습니다(5절 예제 5-2).

결과는 학습 스케일에서 3DGS와 같은 수준(Mip-NeRF 360 1×: 29.39 vs 29.19 dB)이고, 스케일이 바뀌면 차이가 큽니다. 8× 줌 인 26.22 vs 19.59 dB, Blender 1/8 줌 아웃 28.67 vs 17.69 dB입니다. 단, 공식 코드는 3DGS와 같은 **비상업 라이선스**입니다([Mip-Splatting 리뷰](../2024/2024_Yu_MipSplatting.md)).

### 3.2 정확한 표면: 2DGS와 그 밖의 방법

- **왜 필요한가**: 3DGS의 Gaussian은 부피가 있어서, 같은 Gaussian이 보는 방향마다 다른 깊이에서 평가됩니다. depth가 시점마다 흔들리고 법선이 정의되지 않아 mesh가 거칠어집니다. DTU 벤치마크의 Chamfer 거리(표면 오차, 낮을수록 좋음)가 3DGS는 1.96입니다([2DGS 리뷰](../2024/2024_Huang_2DGS.md) Table 1).
- **무엇인가**: 2DGS(SIGGRAPH 2024)는 세 번째 스케일을 0으로 둔 **납작한 2D Gaussian 원판(surfel)** 을 씁니다. 원판은 중심 `p_k`, 두 접선 벡터 `t_u, t_v`, 두 스케일 `s_u, s_v`로 정해지고, 법선은 `t_w = t_u × t_v`로 바로 나옵니다.
- **어떻게 하나**:
  1. **ray-splat 교차(ray-splat intersection)**: 3DGS처럼 1차 근사로 투영하지 않고, 픽셀 광선과 원판 평면의 **정확한 교점**을 구해 원판 좌표 (u, v)로 바꾼 뒤 `G = exp(-(u^2 + v^2)/2)`를 평가합니다. 원근이 정확하고 어느 시점에서나 같은 점에서 평가됩니다.
  2. **depth distortion 손실**: 한 광선 위 원판들의 깊이가 서로 떨어져 있으면 벌을 줘서 한 표면으로 모읍니다.
  3. **normal consistency 손실**: 원판의 법선이 렌더된 depth map의 기울기에서 구한 법선과 같아지게 합니다.
  4. 학습 후 학습 시점들의 depth를 **TSDF fusion**(부호 있는 거리를 복셀에 누적하는 방법, [3장](03_3DRepresentations.md))으로 합쳐 mesh를 뽑습니다.

DTU Chamfer는 1.96 → **0.80**으로 줄었고, Mip-NeRF 360 PSNR은 27.03 dB로 3DGS(27.20 dB)보다 약간 낮습니다. 표면을 얻는 대가로 화질이 조금 줄어드는 trade-off입니다. 비슷한 목표의 다른 방법으로, SuGaR(CVPR 2024)는 Gaussian을 표면에 붙도록 정규화한 뒤 Poisson 재구성으로 mesh를 만들고, GOF(Gaussian Opacity Fields, SIGGRAPH Asia 2024)는 Gaussian들이 만드는 불투명도 장의 등위면에서 mesh를 뽑습니다. 2DGS 공식 코드도 비상업 라이선스입니다.

### 3.3 용량 줄이기: 압축

- **왜 필요한가**: 3DGS는 Mip-NeRF 360 장면당 평균 734 MB로, Instant-NGP(13~48 MB)보다 수십 배 큽니다. 로봇 PC에 여러 장면을 올리거나 네트워크로 보내려면 줄여야 합니다.
- **무엇인가**: 용량 = (Gaussian 수) × (Gaussian당 숫자 수) × (숫자당 바이트)입니다. 압축 방법은 이 세 항 중 하나 이상을 줄입니다.
- **어떻게 하나**:

| 줄이는 항 | 방법 | 핵심 아이디어 |
| --- | --- | --- |
| Gaussian 수 | pruning | 렌더링 기여도(불투명도, 크기, 몇 픽셀에 영향을 주는지)가 작은 Gaussian을 지우고 다시 짧게 학습 |
| 숫자 수 | SH 축소·증류 | degree 3 → 1 또는 0으로 낮추고, 원래 모델의 렌더 결과를 따라 하도록 학습 (59 → 23 → 14개) |
| 숫자당 바이트 | fp16, 양자화 | 32비트 대신 16비트나 8비트로 저장 |
| 숫자당 바이트 | 벡터 양자화(코드북) | 비슷한 SH 벡터를 코드북의 대표 벡터 몇천 개로 묶고, Gaussian에는 번호만 저장 |
| 구조 자체 | anchor 기반 | 격자 위 anchor 점에 feature를 두고, 작은 MLP가 주변 Gaussian들을 그때그때 만들어 냄 |

LightGaussian(NeurIPS 2024)은 pruning + SH 증류 + 벡터 양자화를 묶어 평균 약 15배 압축을 보고했습니다. Scaffold-GS(CVPR 2024)는 anchor 기반 구조를 제안했고, HAC(ECCV 2024)는 Scaffold-GS의 anchor feature를 해시 격자([7장](07_FastAndAntiAliased.md))로 예측한 확률로 엔트로피 부호화해 더 줄였습니다. 압축률은 데이터셋과 화질 기준에 따라 크게 달라지므로, 논문 숫자 대신 **우리 데이터에서 같은 PSNR·LPIPS 조건으로** 비교해야 합니다. anchor 기반 방법은 렌더링 때 MLP를 다시 돌려야 하므로 속도도 함께 재야 합니다.

```mermaid
xychart-beta
    title "Gaussian 300만 개의 저장 용량 (MB)"
    x-axis ["SH3 fp32", "SH3 fp16", "SH1 fp32", "SH1 fp16", "SH0 fp32", "SH0 fp16"]
    y-axis "MB" 0 --> 750
    bar [708, 354, 276, 138, 168, 84]
```

### 3.4 핀홀이 아닌 카메라: 3DGUT와 ray tracing

- **왜 필요한가**: 3DGS의 투영 `J R Sigma R^T J^T`는 **핀홀 카메라**와 **한 순간에 찍힌 사진**을 가정하고, Gaussian 중심에서 투영을 1차 근사합니다. 어안(fisheye) 렌즈처럼 왜곡이 큰 카메라, 줄마다 노출 시각이 다른 **rolling shutter** 센서가 움직이며 찍은 사진은 이 가정을 깹니다. 구강 카메라는 대개 광각이고 대상이 아주 가까워서 왜곡과 근사 오차가 커질 수 있습니다. 로봇 팔이 움직이는 중에 rolling shutter로 찍으면 줄마다 카메라 포즈가 다릅니다.
- **무엇인가**: 3DGUT(2025, CVPR, NVIDIA)는 EWA의 1차 근사를 **unscented transform**으로 바꿉니다. 3D Gaussian을 대표하는 **시그마 점(sigma point)** 몇 개(3차원이면 2 × 3 + 1 = 7개)를 고르고, 각 점을 **임의의 카메라 모델로 정확히** 투영한 뒤, 투영된 점들의 평균과 공분산으로 2D Gaussian을 다시 맞춥니다. 카메라 모델의 야코비안이 필요 없고, 투영에 시간에 따라 변하는 포즈를 넣을 수 있어 rolling shutter도 다룹니다(줄별 시각을 정확히 어떻게 맞추는지는 원문 확인 필요). 래스터화의 속도는 유지합니다.
- **어떻게 하나**: 3DGRT(SIGGRAPH Asia 2024)는 아예 Gaussian을 **ray tracing**합니다. Gaussian들을 감싸는 BVH(경계 볼륨 계층) 구조를 만들고 GPU의 ray tracing 하드웨어로 광선마다 교차를 찾습니다. 반사·굴절 같은 2차 광선을 쓸 수 있지만 3DGS보다 느립니다. 3DGUT는 Gaussian 응답을 3DGRT와 같은 방식으로 평가하도록 맞춰, 같은 장면을 래스터화(1차 광선)와 ray tracing(2차 광선)으로 섞어 쓸 수 있게 했습니다. 프로젝트 페이지는 어안 데이터에서 FisheyeGS보다 적은 입자(0.38M vs 1.07M)로 같은 수준을 냈다고 보고합니다. 공식 코드는 [nv-tlabs/3dgrut](https://github.com/nv-tlabs/3dgrut)이고, 라이선스는 Apache-2.0이라는 미러 정보가 있으나 공식 저장소에서 직접 확인하지 못했습니다(확인 필요). NVIDIA는 3DGUT를 gsplat에도 넣었다고 발표했고, gsplat 문서에서도 왜곡 카메라·rolling shutter 렌더링의 근거로 3DGUT를 듭니다.

```mermaid
flowchart TD
    S["3D Gaussian<br/>mu_k, Sigma_k"] --> E1["EWA, 3DGS<br/>중심에서 투영을 1차 근사 J"]
    S --> U1["3DGUT<br/>시그마 점 7개 선택"]
    E1 --> E2["Sigma' = J R Sigma R^T J^T<br/>핀홀, 한 순간 촬영 가정"]
    U1 --> U2["점마다 실제 카메라 모델로 정확히 투영<br/>fisheye 왜곡, 줄마다 다른 포즈"]
    U2 --> U3["투영된 7점의 평균, 공분산<br/>→ 2D Gaussian"]
    E2 --> R["타일 래스터화"]
    U3 --> R
```

### 3.5 도구와 파일 형식

- **왜 필요한가**: 방법을 골라도 실제로 돌리고, 저장하고, 다른 프로그램에서 열어야 합니다. 공식 연구 코드는 대부분 비상업 라이선스입니다.
- **무엇인가**:
  - **gsplat**: nerfstudio 팀의 CUDA 래스터화 라이브러리(Apache-2.0). 3DGS 래스터화와 gradient를 제공하고, 앞에서 말했듯 3DGUT도 들어갔습니다.
  - **splatfacto**: nerfstudio의 3DGS 학습 방법. 내부에서 gsplat을 씁니다. 데이터 준비부터 뷰어까지 한 번에 돌려 볼 수 있습니다([14장](14_HandsOn.md)).
  - **.ply**: Inria 공식 코드의 출력. Gaussian당 float 62개(학습에 쓰지 않는 법선 3개 포함)를 저장하고, 스케일은 log, 불투명도는 sigmoid 이전 값(logit)으로 저장합니다.
  - **.spz**: Niantic이 공개한 압축 형식(MIT 라이선스). 같은 장면의 .ply보다 약 10배 작다고 밝힙니다. 버전 4는 속성별로 ZSTD 압축을 하고 품질 조절 옵션이 있습니다.
  - **glTF `KHR_gaussian_splatting`**: 3D 표준 형식 glTF 2.0의 점 primitive에 위치, 회전(쿼터니언), 스케일, 불투명도, SH(degree 0 필수, 1~3 선택)를 속성으로 붙이는 Khronos 확장입니다. 2026년 2월 release candidate가 발표되었고, glTF 확장 저장소에는 "Complete, Ratified"로 표시되어 있습니다(2026-12-10 확인). 이 확장 자체는 압축을 정의하지 않으며, SPZ 기반 압축 확장은 별도 초안 단계입니다(확인 필요).
  - **.splat**: 웹 뷰어에서 널리 쓰인 비공식 형식으로, SH를 버리고 Gaussian당 32바이트로 줄인 것으로 알려져 있습니다(확인 필요).
- **어떻게 하나**: 학습·실험은 gsplat/splatfacto로 하고, 장면 보관은 원본 .ply, 배포·뷰어 전송은 .spz나 glTF로 변환합니다. 변환할 때 **스케일과 불투명도의 저장 방식이 형식마다 다르다**는 점을 꼭 확인합니다. 학습용 .ply는 log 스케일과 logit 불투명도를 저장하지만, glTF 확장은 선형 스케일과 0~1 불투명도를 씁니다.

## 4. 수식

**식 1. Mip-Splatting 3D smoothing filter**

$$
\hat{\nu}_k = \max_n \frac{f_n}{d_n}, \qquad
\Sigma_k \leftarrow \Sigma_k + \frac{s_{3D}}{\hat{\nu}_k^{2}} I, \qquad
o_k \leftarrow o_k \sqrt{\frac{\det \Sigma_k}{\det\left(\Sigma_k + \frac{s_{3D}}{\hat{\nu}_k^{2}} I\right)}}
$$

**식 2. Mip-Splatting 2D Mip filter (3DGS의 dilation 대체)**

$$
\Sigma'_k \leftarrow \Sigma'_k + s_{2D} I, \qquad
o_k \leftarrow o_k \sqrt{\frac{\det \Sigma'_k}{\det\left(\Sigma'_k + s_{2D} I\right)}}
$$

**식 3. 저장 용량**

$$
\text{용량(바이트)} = N_G \times \left(11 + 3(\ell_{\max}+1)^2\right) \times B
$$

| 기호 | 뜻 | 단위·범위 |
| --- | --- | --- |
| `nu_k` | Gaussian k를 본 학습 카메라 중 최대 샘플링 비율 | 길이당 샘플 수 (예: 1/mm) |
| `f_n` | n번째 학습 카메라의 초점 거리 | 픽셀 |
| `d_n` | n번째 카메라에서 Gaussian k 중심까지의 깊이 (시야 안 카메라만) | 길이 |
| `s_3D` | 3D 필터 크기 계수 | 0.2 (논문 설정) |
| `s_2D` | 2D 필터 분산 | 0.1 픽셀² (논문 설정) |
| `Sigma_k, Sigma'_k` | 3D 공분산, 화면 2D 공분산 ([8장](08_3DGS.md)) | 길이², 픽셀² |
| `o_k` | Gaussian 불투명도 | 0~1 |
| `I` | 단위 행렬 | - |
| `N_G` | Gaussian 개수 | 정수 |
| `l_max` | SH 최대 degree | 0~3 |
| `B` | 숫자 하나의 바이트 수 | fp32 4, fp16 2 |

**말로 풀면**:

- 식 1: 가장 자세히 본 카메라의 픽셀 하나가 덮는 길이(1/`nu_k`)를 기준으로, 그보다 가는 Gaussian이 생기지 않게 분산을 더합니다. 분산을 더하면 Gaussian이 커져 잉크가 늘어나므로, 불투명도를 행렬식 비의 제곱근만큼 줄여 총량을 맞춥니다.
- 식 2: 화면에서 픽셀 하나 크기의 흐림을 더하고, 마찬가지로 불투명도를 줄여 총량을 맞춥니다. 3DGS는 분산 0.3을 더하면서 불투명도는 그대로 두었기 때문에, 작은 Gaussian이 줌 아웃에서 번지고 밝아졌습니다.
- 식 3: 위치 3 + 스케일 3 + 회전 4 + 불투명도 1 = 11개에 SH 계수 `3(l_max+1)^2`개를 더한 것이 Gaussian 하나의 숫자 수입니다.

## 5. 손으로 풀어 보는 예제

**예제 5-1. 저장 용량 계산**

Gaussian 300만 개(3DGS 논문 Mip-NeRF 360 평균 734 MB ÷ 236 B ≈ 311만 개와 비슷한 규모)를 저장합니다.

1. SH degree 3: 11 + 3 × 16 = 59개 → 3,000,000 × 59 × 4 B = **708 MB** (fp16이면 354 MB)
2. SH degree 1: 11 + 3 × 4 = 23개 → 3,000,000 × 23 × 4 B = **276 MB** (fp16이면 138 MB)
3. SH degree 0: 11 + 3 × 1 = 14개 → 3,000,000 × 14 × 4 B = **168 MB** (fp16이면 84 MB)
4. SH를 degree 1로 낮추고 fp16으로 바꾸기만 해도 708 → 138 MB로 약 5.1배 줄어듭니다. 여기서 Gaussian 수를 pruning으로 줄이면 그 비율만큼 더 줄어듭니다. 화질 손실은 따로 재야 합니다.

**예제 5-2. Mip-Splatting 필터 크기**

(1) **2D 필터**: 줌 아웃으로 화면에서 아주 작아진 Gaussian, `Sigma' = diag(0.01, 0.01)` 픽셀², `o_k = 1`

1. 3DGS dilation: 분산 0.01 + 0.3 = **0.31**, 불투명도 1 그대로
2. Mip filter: 분산 0.01 + 0.1 = **0.11**, 불투명도 × sqrt(0.01² / 0.11²) = 0.01 / 0.11 = **0.0909**
3. 화면에 뿌려지는 잉크 총량 = `o × 2π × sqrt(det Sigma')`
   - 원래: 1 × 2π × 0.01 = **0.0628**
   - dilation: 1 × 2π × 0.31 = **1.9478** (31배로 늘어남 → 번지고 밝아짐)
   - Mip: 0.0909 × 2π × 0.11 = **0.0628** (보존)

(2) **3D 필터**: 구강 카메라 `f = 1000` 픽셀, 치아까지 `d = 20 mm`, 두께 방향이 아주 얇은 Gaussian(표준편차 0.05, 0.05, 0.002 mm)

1. `nu = 1000 / 20 = 50` (1 mm당 50픽셀, 픽셀 하나가 0.02 mm를 덮음)
2. 더할 분산 = 0.2 / 50² = **0.00008 mm²**
3. 새 표준편차: 큰 축 sqrt(0.0025 + 0.00008) = **0.0508 mm**, 얇은 축 sqrt(0.000004 + 0.00008) = sqrt(0.000084) = **0.0092 mm**
4. 불투명도 배율 = sqrt((0.0025 × 0.0025 × 0.000004) / (0.00258 × 0.00258 × 0.000084)) = sqrt(0.0447) = **0.2115**

카메라가 실제로 구분할 수 없던 0.002 mm 두께가 0.0092 mm로 두꺼워지고, 그만큼 불투명도가 줄어 총량은 유지됩니다.

## 6. 코드로 확인

```python
import numpy as np

# (1) 저장 용량: N개 Gaussian, SH 차수와 자료형(fp32 4 B, fp16 2 B)에 따라
N = 3_000_000
for deg in [3, 1, 0]:
    n = 3 + 3 + 4 + 1 + 3 * (deg + 1) ** 2
    print(deg, n, N * n * 4 / 1e6, N * n * 2 / 1e6)   # 차수, float 수, MB, MB
# 3 59 708.0 354.0
# 1 23 276.0 138.0
# 0 14 168.0 84.0

# (2) 줌 아웃으로 화면에서 아주 작아진 Gaussian (분산 0.01 px^2, o = 1)
Sigma2D, I = np.diag([0.01, 0.01]), np.eye(2)
dil = Sigma2D + 0.3 * I                       # 3DGS: 분산 0.3 더하고 o 그대로
mip = Sigma2D + 0.1 * I                       # Mip: 분산 0.1 더하고 o 보정
k = np.sqrt(np.linalg.det(Sigma2D) / np.linalg.det(mip))
print(dil[0, 0], mip[0, 0], round(k, 4))      # 0.31 0.11 0.0909
# 화면에 뿌려지는 '총 잉크량' = o * 2*pi*sqrt(det(Sigma))
ink = lambda S, o: o * 2 * np.pi * np.sqrt(np.linalg.det(S))
print(round(ink(Sigma2D, 1), 4), round(ink(dil, 1), 4), round(ink(mip, k), 4))
# 0.0628 1.9478 0.0628

# (3) 3D smoothing filter: 초점거리 f = 1000 px, 거리 d = 20 mm
f_px, d_mm = 1000.0, 20.0
nu = f_px / d_mm                              # 1 mm당 샘플 수
add_var = 0.2 / nu ** 2                       # 더할 분산 (mm^2)
Sig3 = np.diag([0.05, 0.05, 0.002]) ** 2      # 얇은 Gaussian (표준편차 mm)
Sig3f = Sig3 + add_var * np.eye(3)
print(nu, add_var, np.round(np.sqrt(np.diag(Sig3f)), 4))
# 50.0 8e-05 [0.0508 0.0508 0.0092]
print(round(np.sqrt(np.linalg.det(Sig3) / np.linalg.det(Sig3f)), 4))   # 0.2115
```

**실제로는 이렇게**: Mip-Splatting의 3D 필터는 100 iteration마다 모든 학습 카메라에 대해 `nu_k`를 다시 계산하고, 학습이 끝나면 필터를 공분산과 불투명도에 합쳐 저장합니다. gsplat의 `rasterization()` 함수는 `rasterize_mode="antialiased"`로 Mip-Splatting식 불투명도 보정을 켜고, `with_ut=True`로 unscented transform 투영을 씁니다([gsplat 문서](https://docs.gsplat.studio/main/apis/rasterization.html), 2026-12-10 확인). 3D smoothing filter는 학습 코드에서 따로 넣어야 합니다(확인 필요).

## 7. 자주 하는 오해

- ❌ **오해**: Mip-Splatting은 렌더링을 흐리게 해서 aliasing을 숨긴다.
  ✅ **실제**: 학습 해상도에서는 3DGS와 화질이 같습니다(29.39 vs 29.19 dB). 3D 필터는 "학습 카메라가 볼 수 없던 디테일"만 막고, 2D 필터는 픽셀 하나 크기의 적분을 흉내 낼 뿐입니다. 줌 인에서 없는 디테일을 지어내지 않는 것이 목적입니다.
- ❌ **오해**: 2DGS는 3DGS보다 모든 면에서 낫다.
  ✅ **실제**: 표면 정확도(DTU Chamfer 0.80 vs 1.96)는 크게 좋아지지만, 새 시점 화질은 약간 낮습니다(Mip-NeRF 360 27.03 vs 27.20 dB). 목적이 "보이는 모습"이면 3DGS, "형상"이면 2DGS를 고릅니다.
- ❌ **오해**: 압축 논문의 "N배 압축"은 우리 데이터에도 그대로 적용된다.
  ✅ **실제**: 압축률은 장면, 화질 기준, 비교 대상(원본 3DGS 설정)에 따라 달라집니다. 우리 데이터에서 같은 화질 조건으로 다시 재야 합니다.
- ❌ **오해**: 렌즈 왜곡은 사진을 미리 펴(undistort) 두면 끝이므로 3DGUT 같은 방법은 필요 없다.
  ✅ **실제**: 어안 렌즈는 펴는 과정에서 가장자리 화질과 시야를 잃고, rolling shutter는 줄마다 포즈가 달라 사진 한 장을 펴는 것으로 해결되지 않습니다. 움직이는 로봇 카메라에서는 특히 문제가 됩니다.
- ❌ **오해**: .ply 파일을 다른 뷰어로 열면 똑같이 보인다.
  ✅ **실제**: 형식마다 스케일(log 또는 선형), 불투명도(logit 또는 0~1), SH 차수와 좌표계 관례가 다를 수 있습니다. 변환 후 반드시 같은 카메라로 렌더링해 비교합니다.

## 8. 연습문제

**문제 8-1 (★).** 3DGS로 학습한 장면을 (가) 줌 인했을 때와 (나) 줌 아웃했을 때 각각 어떤 아티팩트가 생기는지, 그 원인을 한 문장씩 쓰세요.

<details><summary>정답과 풀이</summary>

- (가) 줌 인: Gaussian이 너무 얇아 구조가 끊기거나 가늘어지는 erosion과 고주파 노이즈가 생깁니다. 3D Gaussian 크기에 주파수 제약이 없어 최적화가 실제보다 얇게 만들고, 학습 해상도에서는 dilation이 이를 가려 주었기 때문입니다.
- (나) 줌 아웃: 구조가 두꺼워지고 밝아지는 dilation 아티팩트와 aliasing이 생깁니다. 화면에서 작아진 Gaussian에도 분산 0.3 픽셀²을 고정으로 더하고 불투명도는 그대로 두기 때문입니다.

</details>

**문제 8-2 (★).** 2DGS에서 법선이 "매개변수에서 바로" 나온다는 말의 뜻을 설명하고, 이것이 mesh 품질에 왜 도움이 되는지 쓰세요.

<details><summary>정답과 풀이</summary>

원판은 두 접선 벡터 `t_u, t_v`로 방향이 정해지므로 법선이 `t_w = t_u × t_v`로 계산됩니다. 3DGS처럼 부피가 있는 타원체는 "어느 방향이 표면의 법선인가"가 정의되지 않습니다. 법선이 있으면 normal consistency 손실로 원판 법선과 depth 기울기 법선을 맞출 수 있어, 표면이 매끄럽고 다시점에서 일관된 depth가 나오고, 이 depth를 TSDF로 합친 mesh도 깨끗해집니다.

</details>

**문제 8-3 (★).** 3DGUT는 3차원 Gaussian 하나를 몇 개의 시그마 점으로 표현하나요? 이 방식이 어안 렌즈와 rolling shutter를 다룰 수 있는 이유를 쓰세요.

<details><summary>정답과 풀이</summary>

2n + 1 = 2 × 3 + 1 = **7개**입니다(중심 1개 + 세 주축의 양쪽 6개). 각 점을 실제 카메라 모델로 **정확히** 투영하므로 투영 함수의 미분(J)이 필요 없고 왜곡이 큰 어안 모델도 그대로 씁니다. 투영 단계에 시간에 따라 변하는 카메라 포즈를 넣을 수 있어 rolling shutter도 다룹니다.

</details>

**문제 8-4 (★★).** Gaussian 200만 개(SH degree 3, fp32) 장면을 (1) 불투명도 기준으로 60%를 지우고, (2) SH를 degree 1로 낮추고, (3) fp16으로 저장했습니다. 원래 용량과 최종 용량, 압축률을 구하세요.

<details><summary>정답과 풀이</summary>

- 원래: 2,000,000 × 59 × 4 B = **472 MB**
- 최종: 800,000개 × 23 × 2 B = **36.8 MB**
- 압축률: 472 / 36.8 ≈ **12.8배**
- 검산: `2e6*59*4/1e6, 2e6*0.4*23*2/1e6` → `472.0 36.8`

</details>

**문제 8-5 (★★).** 화면에서 보통 크기인 Gaussian `Sigma' = diag(4, 4)` 픽셀²(표준편차 2픽셀)에 2D Mip filter를 적용하면 불투명도 배율은 얼마인가요? 예제 5-2(1)의 아주 작은 Gaussian(배율 0.0909)과 비교해 무엇을 알 수 있나요?

<details><summary>정답과 풀이</summary>

배율 = sqrt(16 / 4.1²) = 4 / 4.1 = **0.9756**. 보통 크기의 Gaussian에는 필터가 거의 영향을 주지 않고(2.4% 감소), 픽셀보다 훨씬 작아진 Gaussian에만 크게 작동합니다. 그래서 학습 해상도에서는 화질이 그대로이고, 줌 아웃처럼 Gaussian이 작아질 때만 효과가 나타납니다.

</details>

**문제 8-6 (★★).** 2DGS 원판의 중심이 `p = (0, 0, 2)`, 접선이 `t_u = (1, 0, 0)`, `t_v = (0, 1, 0)`, 스케일이 `s_u = 0.2`, `s_v = 0.1`입니다(카메라 좌표, 단위 m). 원점에서 점 (0.1, 0.05, 2) 방향으로 쏜 광선과 원판의 교점에서 원판 좌표 (u, v)와 Gaussian 값 G를 구하세요.

<details><summary>정답과 풀이</summary>

- 원판 평면은 z = 2(법선 `t_u × t_v = (0, 0, 1)`)이므로 교점은 (0.1, 0.05, 2)입니다.
- u = (0.1 − 0) / 0.2 = **0.5**, v = (0.05 − 0) / 0.1 = **0.5**
- G = exp(−(0.25 + 0.25)/2) = exp(−0.25) = **0.7788**
- 검산 코드에서 광선 매개변수 t = 2.0031(방향을 단위 벡터로 정규화했을 때), u = v = 0.5, G = 0.7788이 나옵니다.

</details>

**문제 8-7 (★★).** 같은 치아 위 Gaussian을 초점 거리 1000픽셀인 구강 카메라가 40 mm와 10 mm 거리에서 각각 찍었습니다. Mip-Splatting의 `nu_k`는 얼마이고 어느 카메라가 정하나요? 3D 필터가 더하는 분산과 표준편차를 구하세요.

<details><summary>정답과 풀이</summary>

- 40 mm: 1000 / 40 = 25 /mm, 10 mm: 1000 / 10 = 100 /mm. 최댓값이므로 **`nu_k` = 100 /mm**이고, **가까운(10 mm) 카메라**가 정합니다.
- 더할 분산 = 0.2 / 100² = **0.00002 mm²**, 표준편차 = sqrt(0.00002) ≈ **0.0045 mm**
- 해석: 10 mm에서 픽셀 하나가 0.01 mm를 덮으므로, 그 절반 정도보다 가는 구조는 만들지 않습니다. 가까이서 찍은 사진이 하나라도 있으면 그 Gaussian은 세밀한 디테일을 가질 수 있습니다.

</details>

**문제 8-8 (★★★, 우리 프로젝트).** 치과 로봇의 광각 구강 카메라(rolling shutter 센서)가 움직이면서 촬영한 영상으로 환자 구강의 디지털 트윈을 만들려고 합니다. 요구 사항은 (1) 로봇이 치아에 5~40 mm까지 다가가는 화면을 실시간 렌더링, (2) 재구성 표면을 IOS 스캔과 mm 단위로 비교, (3) 장면을 원격 판독용 웹 뷰어로 전송, (4) 제품에 탑재 가능입니다. 이 장의 방법들로 파이프라인을 설계하고, 남는 위험을 두 가지 쓰세요.

<details><summary>정답과 풀이</summary>

- **(1) 거리 변화**: 5~40 mm는 샘플링 비율이 8배 차이 나므로 Mip-Splatting식 3D·2D 필터가 필요합니다. 학습 데이터는 이 거리 범위를 고루 포함하게 찍습니다. 실제 사용할 가장 가까운 거리보다 더 가까이 렌더링하면 디테일이 없다는 점(3D 필터의 의미)을 UI에 반영합니다.
- **카메라 모델**: 광각 렌즈 왜곡과 rolling shutter, 로봇 이동이 겹치므로 EWA 대신 3DGUT(gsplat 통합 버전)를 쓰고, 줄마다 포즈는 로봇 기구학과 타임스탬프로 보간해 넣습니다.
- **(2) 형상 비교**: 화면용 3DGS와 별도로 2DGS로 학습해 TSDF mesh를 뽑고, 로봇 포즈로 IOS 좌표계에 정합한 뒤 점-표면 거리를 mm로 보고합니다. CBCT는 치근·골 형상 기준으로만 씁니다.
- **(3) 전송**: SH degree를 1 이하로 낮추고 pruning한 뒤 .spz 또는 glTF `KHR_gaussian_splatting`으로 변환합니다. 변환 후 같은 카메라로 렌더링해 PSNR·LPIPS 차이를 확인합니다.
- **(4) 라이선스**: Inria 계열 공식 코드(3DGS, Mip-Splatting, 2DGS)는 비상업이므로 gsplat(Apache-2.0)으로 재구현하고 법무 검토를 받습니다. 3dgrut 저장소 라이선스는 직접 확인해야 합니다.
- **남는 위험**: ① 타액 반사와 카메라에 붙은 조명은 SH와 정적 조명 가정을 깨므로 floater와 popping이 남습니다. ② 혀·뺨 움직임과 기구 가림은 정적 장면 가정을 깹니다([12장](12_DynamicAndMedical.md)). ③ 2DGS 표면 오차가 IOS 정밀도 수준인지는 논문에 mm 수치가 없으므로 우리 데이터로 검증해야 합니다.

</details>

## 9. 정리

- ☐ 3DGS의 줌 인 erosion과 줌 아웃 dilation의 원인, Mip-Splatting의 3D smoothing filter와 2D Mip filter가 각각 무엇을 고치는지 설명할 수 있다
- ☐ 2DGS의 원판 표현, ray-splat 교차, depth distortion·normal consistency 손실, TSDF mesh 추출을 설명할 수 있다
- ☐ Gaussian 수, SH degree, 자료형으로 저장 용량을 계산하고, pruning·SH 축소·양자화·anchor 기반 압축의 차이를 설명할 수 있다
- ☐ 3DGUT의 unscented transform이 어안 렌즈와 rolling shutter를 다룰 수 있는 이유를 설명할 수 있다
- ☐ gsplat, splatfacto, .ply, .spz, glTF 확장 중 목적에 맞는 도구와 형식을 고르고 변환 시 주의점을 말할 수 있다

## 10. 더 알아보기

- 논문 리뷰: [Mip-Splatting](../2024/2024_Yu_MipSplatting.md) · [2DGS](../2024/2024_Huang_2DGS.md) · [3DGS](../2023/2023_Kerbl_3DGS.md) · 구강 적용 [DentalSplat](../2025/2025_DentalSplat.md), [DentalGS](../2026/2026_DentalGS.md) · 내시경 변형 [Deform3DGS](../2024/2024_Yang_Deform3DGS.md)
- 리뷰가 없는 관련 논문:
  - 표면: [SuGaR (CVPR 2024)](https://arxiv.org/abs/2311.12775) · [GOF (SIGGRAPH Asia 2024)](https://arxiv.org/abs/2404.10772)
  - 압축: [LightGaussian (NeurIPS 2024)](https://arxiv.org/abs/2311.17245) · [Scaffold-GS (CVPR 2024)](https://arxiv.org/abs/2312.00109) · [HAC (ECCV 2024)](https://arxiv.org/abs/2403.14530)
  - 카메라 모델: [3DGUT (2025, CVPR)](https://arxiv.org/abs/2412.12507), [프로젝트 페이지](https://research.nvidia.com/labs/toronto-ai/3DGUT/) · [3DGRT (SIGGRAPH Asia 2024)](https://research.nvidia.com/labs/toronto-ai/3DGRT/) · [NVIDIA 블로그: gsplat에 3DGUT 통합](https://developer.nvidia.com/blog/revolutionizing-neural-reconstruction-and-rendering-in-gsplat-with-3dgut/)
- 도구와 형식: [gsplat](https://github.com/nerfstudio-project/gsplat) · [SPZ (Niantic)](https://github.com/nianticlabs/spz) · [glTF KHR_gaussian_splatting](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_gaussian_splatting) · [Khronos 발표 기사 (2026-02)](https://www.cgchannel.com/2026/02/3d-gaussian-splats-are-being-added-to-the-gltf-standard/)
- 이전 장: [8장 3D Gaussian Splatting](08_3DGS.md) · 다음 장: [10장 Feed-forward 복원](10_FeedForward.md), [12장 동적 장면과 의료 영상](12_DynamicAndMedical.md)
