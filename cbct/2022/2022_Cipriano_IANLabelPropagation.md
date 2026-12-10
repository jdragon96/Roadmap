# [Cipriano 2022 / PosPadUNet] Improving Segmentation of the Inferior Alveolar Nerve through Deep Label Propagation

> **한 줄 요약**: 하치조신경관(IAN canal)에 대한 voxel 단위 3D 라벨 데이터셋(Maxillo)을 처음 공개했다. 이 데이터로 2D sparse 라벨을 3D dense 라벨로 바꾸는 deep label propagation 네트워크를 학습하고, 그렇게 만든 합성 라벨로 사전학습했다. 그 결과 IAN 분할 Dice가 0.56(Jaskari 재구현)에서 0.79로 올랐다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Marco Cipriano, Stefano Allegretti, Federico Bolelli, Federico Pollastri, Costantino Grana (5명) · University of Modena and Reggio Emilia(UNIMORE), Dept. of Engineering "Enzo Ferrari" |
| 학회/저널 · 연도 | CVPR 2022, pp. 21137–21146 |
| 링크 | [Paper (CVF Open Access)](https://openaccess.thecvf.com/content/CVPR2022/html/Cipriano_Improving_Segmentation_of_the_Inferior_Alveolar_Nerve_Through_Deep_Label_CVPR_2022_paper.html) · [PDF](https://openaccess.thecvf.com/content/CVPR2022/papers/Cipriano_Improving_Segmentation_of_the_Inferior_Alveolar_Nerve_Through_Deep_Label_CVPR_2022_paper.pdf) · arXiv: 없음(검색으로 찾지 못함) · [Code](https://github.com/AImageLab-zip/alveolar_canal) · [Data + 체크포인트](https://ditto.ing.unimore.it/maxillo/) |
| 태스크 | (1) sparse 2D 라벨 → dense 3D 라벨 변환(label propagation), (2) IAN canal binary 3D segmentation |
| 대상 구조 | 하치조신경관(IAN / IAC) |
| 데이터 | Maxillo 데이터셋 · CBCT 347개(NewTom/NTVGiMK4, 3 mA, 110 kV) · 0.3 mm isotropic · 공개 · sparse 라벨 347개 전체 + dense 3D 라벨 91개(primary: 학습 68 / 검증 8 / 테스트 15), sparse 라벨만 있는 256개(secondary, 사전학습용) |
| 핵심 지표 | dense 테스트 15개 기준 Dice 0.79, IoU 0.65 (Table 2 #8). 6개 split 평균 Dice 0.78±0.023 (Table 5) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#CBCT` `#IAN` `#inferior-alveolar-canal` `#label-propagation` `#sparse-to-dense` `#positional-embedding` `#public-dataset` `#CVPR2022`

---

## 1. 3줄 요약

1. **문제**: 병원에서는 panoramic view에서 관의 윗선만 긋는 **2D sparse 라벨**을 매일 대량으로 만든다. 하지만 3D 분할 학습에는 voxel 단위 dense 라벨이 필요하다. 유일한 기존 label propagation인 Jaskari 2020의 "지름 3 mm 원통 확장(Circle Expansion)"은 관 굵기 변화를 무시한다. 게다가 공개된 3D 라벨 데이터셋이 하나도 없었다.
2. **방법**: (a) 3D dense 라벨 91개를 공개한다. (b) 같은 3D U-Net 변형(**PosPadUNet**: padding을 유지하는 conv와 sub-volume 좌표의 positional embedding)을 두 용도로 쓴다. 하나는 **[CBCT + sparse 라벨] → dense 라벨** 확장기(Deep Expansion)이고, 다른 하나는 분할기다. (c) Deep Expansion으로 sparse 전용 256개에 합성 dense 라벨을 만들어 사전학습하고, 실제 dense 라벨로 fine-tune한다.
3. **결과**: Jaskari 재구현 Dice 0.56에서 출발한다. 샘플링을 바꾸면 0.61, 모델을 바꾸면 0.65, dense 라벨로 학습하면 0.75, Deep Expansion 사전학습을 더하면 **0.79**가 된다(상대 +41%). 합성 라벨 품질 자체도 Circle Expansion Dice 0.55에서 Deep Expansion 0.78로 좋아졌다.

## 2. 그림으로 보는 논문

> CVF Open Access는 HTML figure anchor가 없어서 PDF의 해당 페이지(`#page=N`)로 링크했다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart TB
    subgraph S1["1단계: Deep Expansion 학습, primary 68+8개"]
        A1["CBCT sub-volume 80³"] --> C1["입력 2채널 concat"]
        A2["sparse 2D 라벨<br/>binary 채널"] --> C1
        C1 --> N1["PosPadUNet<br/>+ cut 좌표 positional embedding"]
        N1 --> O1["dense 3D 라벨 예측"]
        GT1["전문가 dense 3D 라벨<br/>alpha-shape로 정제"] -.->|"supervision"| O1
    end
    subgraph S2["2단계: 합성 라벨 생성"]
        B1["secondary 256개<br/>sparse 라벨만 존재"] --> N2["학습된 Deep Expansion"]
        N2 --> O2["합성 dense 라벨 256개"]
    end
    subgraph S3["3단계: 분할 네트워크"]
        P1["PosPadUNet 1채널 입력<br/>합성 라벨로 사전학습"] --> P2["primary dense 라벨로 fine-tune"]
        P2 --> P3["sigmoid, 0.5 threshold<br/>후처리 없음"]
        P3 --> OUT["IAN 3D 마스크"]
    end
    O1 --> N2
    O2 --> P1
```

### 2.2 핵심 Figure 해설

읽는 순서: 데이터와 라벨 정의(Fig. 1–3) → 구조(Fig. 8, Table 1) → 라벨 확장 품질(Fig. 7) → 분할 정성 결과(Fig. 6) → 수치(Table 2, 4, 5).

#### Fig. 1: sparse vs dense 라벨 예시 ([원문 보기, PDF p.2](https://openaccess.thecvf.com/content/CVPR2022/papers/Cipriano_Improving_Segmentation_of_the_Inferior_Alveolar_Nerve_Through_Deep_Label_CVPR_2022_paper.pdf#page=2))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 환자별로 한 줄씩, (a) 좌측면 (b) 정면 (c) 우측면 CBCT 렌더와 (d) sparse 라벨 (e) dense 라벨 | (d)는 관 윗선을 따라 그은 얇은 선이고, (e)는 관 전체 부피를 채운 튜브다 | 임상 표준인 2D 라벨은 관의 "위치"만 주고 "굵기와 단면"은 주지 않는다. 이 간극이 논문 전체의 동기다 |

#### Fig. 2 · Fig. 3: 라벨링 절차, panoramic view와 Cross-Sectional View ([원문 보기, PDF p.3](https://openaccess.thecvf.com/content/CVPR2022/papers/Cipriano_Improving_Segmentation_of_the_Inferior_Alveolar_Nerve_Through_Deep_Label_CVPR_2022_paper.pdf#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Fig. 2: axial 슬라이스에 그린 panoramic base curve(빨강)와 이로부터 만든 panoramic view. Fig. 3: 관에 직교하는 단면(CSV)에서 관 경계를 닫힌 spline으로 그린 예 | sparse 라벨은 Fig. 2(b)에서, dense 라벨은 Fig. 3 같은 CSV를 수십 장 그려서 만든다 | dense 라벨 비용이 비싼 이유가 보인다. 단면마다 닫힌 곡선을 그린 뒤 점들을 alpha-shape(Fig. 4–5)로 메쉬화하고 voxel화한다. 라벨 정의(관 벽 내부 전체)가 Jaskari의 3 mm 튜브와 다르다 |

#### Fig. 8 + Table 1: Positional PadUNet 구조 ([원문 보기, PDF p.6](https://openaccess.thecvf.com/content/CVPR2022/papers/Cipriano_Improving_Segmentation_of_the_Inferior_Alveolar_Nerve_Through_Deep_Label_CVPR_2022_paper.pdf#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| encoder–decoder 3D CNN. 입력 sub-volume(Deep Expansion은 sparse 라벨 채널 추가)과 "Cut Coords" → Linear → 10×10×10 positional embedding이 bottleneck(512채널)에 concat된다 | 파란 블록은 Conv+BN+ReLU+MaxPool(encoder), 주황 블록은 transposed conv + Conv(decoder)다. 아래쪽 화살표가 좌표 임베딩 경로다. Table 1에서 bottleneck 입력이 513채널(512 + 위치 1)인 것을 확인할 수 있다 | 패치 학습의 약점(전역 위치를 모름)을 **sub-volume의 좌상단·우하단 좌표 6개 값**만으로 보완한다. 효과는 두 가지다. 가장자리 오탐이 줄어 후처리가 필요 없고, 이공 쪽과 하악공 쪽의 관 굵기 차이를 학습할 수 있다 |

#### Fig. 7: Circle Expansion vs Deep Expansion vs 수작업 3D 라벨 ([원문 보기, PDF p.5](https://openaccess.thecvf.com/content/CVPR2022/papers/Cipriano_Improving_Segmentation_of_the_Inferior_Alveolar_Nerve_Through_Deep_Label_CVPR_2022_paper.pdf#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 서로 다른 z 깊이의 단면에서 (a) Circle Expansion (b) Deep Expansion (c) 전문가 3D 라벨을 비교한다 | 빨간 영역이 라벨이다. (a)는 위치·크기와 무관하게 같은 원이고, (b)와 (c)는 단면마다 모양과 크기가 다르다 | Deep Expansion 결과가 수작업 라벨과 거의 같아 보인다. 수치로는 Table 4에서 Dice 0.55 → 0.78이다 |

#### Fig. 6: 분할 정성 결과와 오탐 ([원문 보기, PDF p.5](https://openaccess.thecvf.com/content/CVPR2022/papers/Cipriano_Improving_Segmentation_of_the_Inferior_Alveolar_Nerve_Through_Deep_Label_CVPR_2022_paper.pdf#page=5))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (a) GT, (b) Jaskari 모델 후처리 전, (c) 후처리 후, (d) PosPadUNet을 primary로만 학습한 결과, (e) Deep Expansion 사전학습을 추가한 결과. 좌우 관의 3D 렌더다 | (b)에서 관 사이에 흩어진 점들이 false positive다. (d)와 (e)는 후처리 없이 깨끗하다 | 관 voxel이 있는 패치만 학습하면 오탐이 많아진다(b). weighted grid sampling과 positional embedding을 쓰면 후처리 없이 해결된다(d, e) |

**실패 사례**: 논문은 실패 사례 그림을 따로 싣지 않았다(원문 미제시). 확인되는 한계는 다음과 같다. (1) Fig. 6(b): 관 근처 패치만 학습한 baseline의 대량 오탐. (2) Fig. 7(a): Circle Expansion 라벨이 관 굵기를 반영하지 못함. 금속 아티팩트, 결손치, 해부학적 변이(bifid canal 등)별 성능 분석은 없다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Table 2의 Dice(×100)를 실험 번호 순서대로 그렸다. 왼쪽에서 오른쪽으로 갈수록 구성요소가 하나씩 추가된다. 테스트 세트는 Maxillo primary dense 15개다.

```mermaid
xychart-beta
    title "IAN segmentation Dice by setting, Table 2"
    x-axis ["1 Jaskari", "2 Jaskari+WGrid", "3 PadUNet CE", "4 PosPadUNet CE", "5 PadUNet 3D", "6 PosPadUNet 3D", "7 +CE pretrain", "8 +DeepExp pretrain"]
    y-axis "Dice x100" 50 --> 85
    bar [56, 61, 64, 65, 73, 75, 77, 79]
```

Table 4의 라벨 확장(label propagation) 품질도 함께 그렸다. 합성 라벨과 수작업 dense 라벨을 비교한 값이다.

```mermaid
xychart-beta
    title "Label propagation quality vs manual 3D labels, Table 4"
    x-axis ["Circle Expansion", "DeepExp no sparse", "DeepExp with sparse"]
    y-axis "Dice" 0.4 --> 0.85
    bar [0.55, 0.75, 0.78]
```

### 3.2 핵심 수치 표

Table 2 전체(CE = Circle Expansion 라벨, 3D Ann. = 전문가 dense 라벨, 패치 #1만 32³이고 나머지는 80³):

| 방법 | Dice ↑ | HD95 (mm) ↓ | 기타 지표 | 비고 |
| --- | --- | --- | --- | --- |
| 1 Jaskari et al. 재구현 (CE, Grid 샘플링, batch 24) | 0.56 | 원문 미보고 | IoU 0.39 | 원 논문 0.57과 사실상 동일해 재구현이 정확하다는 근거 |
| 2 Jaskari et al. + Weighted Grid, 80³, batch 6 | 0.61 | 원문 미보고 | IoU 0.44 | 후처리 없이 +5 Dice |
| 3 PadUNet (CE) | 0.64 | 원문 미보고 | IoU 0.48 | |
| 4 PosPadUNet (CE) | 0.65 | 원문 미보고 | IoU 0.48 | |
| 5 PadUNet (3D Ann.) | 0.73 | 원문 미보고 | IoU 0.58 | |
| 6 PosPadUNet (3D Ann.) | 0.75 | 원문 미보고 | IoU 0.61 | 같은 모델을 CE로 학습한 #4 대비 +10 Dice |
| 7 PosPadUNet, CE 사전학습 → 3D Ann. | 0.77 | 원문 미보고 | IoU 0.63 | |
| **8 PosPadUNet, Deep Expansion 사전학습 → 3D Ann.** | **0.79** | 원문 미보고 | **IoU 0.65** | 최종 제안 |

Table 5: 6개의 서로 다른 random split(테스트 세트끼리 겹치지 않음)으로 반복한 결과다.

| 설정 | IoU (± std) | Dice (± std) |
| --- | --- | --- |
| 6 (dense만) | 0.60 ± 0.014 | 0.75 ± 0.013 |
| 7 (CE 사전학습) | 0.62 ± 0.021 | 0.76 ± 0.017 |
| 8 (Deep Expansion 사전학습) | 0.64 ± 0.017 | 0.78 ± 0.023 |

> 이 논문은 Dice와 IoU만 보고한다. HD95 같은 경계 거리 지표가 없어, 안전 마진 관점의 mm 단위 오차는 알 수 없다(원문 미보고).

### 3.3 Ablation: 무엇이 효과가 있었나

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| 관 포함 패치만 Grid 샘플링(32³) → Weighted Grid 샘플링(80³, 빈 패치 허용 + foreground 비율 가중) | Dice 0.56 → 0.61 (#1→#2) | 배경 패치를 보여 줘야 오탐이 사라진다. 후처리 없이 end-to-end가 가능해진다 |
| Jaskari 구조 → PadUNet(채널 증가, max pooling, residual 합 제거) | 0.61 → 0.64 (#2→#3) | 백본 용량과 구조 효과 |
| positional embedding 추가 | CE 라벨: 0.64 → 0.65 (#3→#4) / dense 라벨: 0.73 → 0.75 (#5→#6) | 위치 정보는 dense 라벨일 때 더 효과적이다. 관 굵기가 위치에 따라 변한다는 사실이 dense 라벨에만 담겨 있기 때문이다(저자 해석) |
| 학습 라벨: CE → 전문가 dense | 0.65 → 0.75 (#4→#6) | **가장 큰 단일 효과(+10)**. 라벨 품질이 모델 개선보다 중요하다 |
| 사전학습: 없음 → CE → Deep Expansion | 0.75 → 0.77 → 0.79 (#6→#7→#8) | 합성 라벨이라도 품질이 좋을수록 사전학습 이득이 크다(+2 vs +4) |
| Deep Expansion 입력에서 sparse 라벨 채널 제거 | 라벨 품질 Dice 0.78 → 0.75 (Table 4) | 임상 2D 라벨이 실제로 정보를 더한다. 단, 이것이 없어도 Circle Expansion(0.55)보다 훨씬 좋다 |

## 4. 방법 핵심

- **입력/출력**: 볼륨 중심에서 168×280×360 sub-volume을 자르고(학습 시), 이를 80³ 블록 grid로 나눈다. 추론 시에는 center crop 없이 전체 볼륨을 넣는다. 분할기 입력은 1×80³, Deep Expansion 입력은 2×80³(CBCT + sparse 라벨)다. 출력은 1채널 sigmoid에 0.5 threshold다.
- **백본**: 3D U-Net 변형 PosPadUNet. conv에 padding을 줘 해상도를 보존하고, max pooling 3회로 bottleneck은 512×10³다. transposed conv(k=2, s=2)로 복원하고, bottleneck에 좌표 Linear 임베딩 1채널을 concat한다.
- **핵심 아이디어**:
  1. 공개 3D dense 라벨 데이터셋(alpha-shape 정제)을 만들었다.
  2. sparse → dense **학습형** label propagation(Deep Expansion)으로 sparse 전용 데이터를 사전학습 자원으로 바꾼다.
  3. sub-volume 좌표 positional embedding으로 패치 학습의 전역 문맥 부족을 보완해 후처리를 없앴다.
- **손실 함수**: 논문 본문에는 명시가 없다(원문 미확인). 공개 코드의 `configs/seg-finetuning.yaml`에는 `Jaccard` loss로 되어 있다. weighted grid 샘플링의 패치 가중치가 loss에 곱해진다고 본문에 서술돼 있다.
- **학습 설정**: batch 6, augmentation은 random affine(scale 0.5–1.5, 회전 ±10°, p=0.5)과 x축 flip(p=0.7)이다. GPU, epoch, optimizer는 본문에 없다(원문 미확인). 공개 코드 fine-tune config는 SGD lr 0.1, ReduceLROnPlateau, 100 epoch, seed 47이다. 추론 시간은 원문 미보고.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| **최초의 공개 IAN 3D dense 라벨 데이터셋**과 코드, 체크포인트를 공개했다. 이후 ToothFairy 챌린지의 토대가 됐다 | 단일 기관, 단일 장비(NewTom VGi, 0.3 mm)라 도메인 일반화를 검증하지 않았다. 후속 ToothFairy에서 외부 장비(i-CAT)로 평가하자 분포 차이가 드러났다 |
| 경쟁 방법을 직접 재구현하고 원 논문 수치를 재현(0.56 vs 0.57)한 뒤 개선 단계를 하나씩 분리했다(Table 2) | 테스트 세트가 15개뿐이다. Table 5로 6개 split을 돌렸지만 여전히 소규모다 |
| 임상에서 넘쳐나는 2D 라벨을 3D 학습 자원으로 바꾸는 실용적 레시피다 | Dice와 IoU만 보고한다. HD95, 표면 거리, 위치별 오차가 없어 안전 마진 판단에 쓸 수 없다 |
| positional embedding으로 후처리 없는 end-to-end 분할을 달성했다 | 손실 함수, optimizer, epoch 같은 학습 세부가 본문에 없어 코드에 의존해야 한다 |
| | 아티팩트나 병변별 실패 분석과 inter-observer 기준선이 없다(후속 ToothFairy에서 inter-annotator Dice 0.81을 보고) |

**재현성**: 코드 ☑ ([GitHub AImageLab-zip/alveolar_canal](https://github.com/AImageLab-zip/alveolar_canal), GitHub상 LICENSE 파일 없음, 즉 라이선스 미명시) · 가중치 ☑ (README가 [ditto 체크포인트](https://ditto.ing.unimore.it/maxillo/download/checkpoints) 링크 제공) · 데이터 ☑ ([ditto.ing.unimore.it/maxillo](https://ditto.ing.unimore.it/maxillo/), 등록 후 다운로드. Maxillo 데이터 자체의 라이선스는 원문 미확인. 후속 ToothFairy 학습 데이터는 공식 다운로드 페이지 기준 CC BY-NC-SA 4.0)

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**
  - **Maxillo / ToothFairy 데이터**: IAC 3D 라벨이 있는 몇 안 되는 공개 데이터다. 우리 IAC 모델의 사전학습과 외부 벤치마크로 바로 쓸 수 있다. 단, 지금은 이 데이터를 확장한 ToothFairy(153 dense + 290 sparse) 버전을 받는 편이 낫다.
  - **sparse → dense 확장 레시피**: 우리 임상 파트너가 쓰는 임플란트 플래닝 SW는 대개 panoramic 상에서 관을 선으로 표시한다. 이 선 라벨을 모아 Deep Expansion 방식으로 합성 3D 라벨을 만들면 적은 수의 정밀 라벨로도 사전학습 데이터를 크게 늘릴 수 있다. 본 논문에서 이 사전학습의 이득은 +4 Dice였다.
  - **positional embedding**: 우리가 패치 기반 3D 모델을 쓸 경우, 하악 내 위치에 따라 관 굵기가 변한다는 사전지식을 싸게 주입하는 방법이다. 다만 후속 ToothFairy 챌린지 상위 4팀(그 논문 Table IV)의 기법 요약에는 이런 위치 임베딩이 없고, 3팀이 nnU-Net 기반이었다.
- **주의할 점**
  - **안전 마진에 필요한 지표가 없다.** Dice 0.79는 겹침 비율일 뿐, "관 경계를 몇 mm 놓칠 수 있는가"를 말해 주지 않는다. 로봇 드릴 정지 거리를 정하려면 HD95나 위치별 표면 거리를 우리가 다시 측정해야 한다.
  - **단일 장비 데이터**: NewTom VGi 0.3 mm만으로 학습하고 평가했다. 후속 ToothFairy에서는 같은 계열 데이터로 학습한 모델이 외부 i-CAT 0.4 mm에서 강도 분포 차이를 겪었다. 우리 장비에서는 반드시 재평가해야 한다.
  - **라벨 정의 차이**: 이 데이터의 dense 라벨은 단면 spline과 alpha-shape로 만든 관 내부 전체다. 우리 임상의가 정의하는 "안전 경계"(관 벽 기준 또는 신경 다발 기준)와 맞는지 확인해야 한다.
  - **라이선스**: 코드 저장소에 LICENSE가 없어 상업 제품 코드로 직접 쓰기는 어렵다. 데이터 라이선스(CC BY-NC-SA 등)의 비상업·ShareAlike 조건이 학습된 가중치에 어떻게 적용되는지 법무 검토가 필요하다.
- **다음 액션**
  - [ ] ditto에서 ToothFairy 데이터(Maxillo 상위 버전) 접근을 신청하고 라이선스 조항을 확인한다 · 담당: TBD · 기한: TBD
  - [ ] 공개 체크포인트(PosPadUNet)를 우리 CBCT 몇 건에 돌려 도메인 갭을 정성 확인한다. Dice와 함께 HD95, 위치별 거리도 측정한다 · 담당: TBD · 기한: TBD
  - [ ] 임상 파트너 SW에서 2D 관 라벨(panoramic 선) export가 가능한지 확인한다. Deep Expansion 재현 가능성을 판단하기 위해서다 · 담당: TBD · 기한: TBD

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Jaskari 2020: Mandibular Canal](../2020/2020_Jaskari_MandibularCanal.md) | 선행 연구이자 직접 비교 대상. Circle Expansion 라벨과 3D FCN을 재구현해 baseline(#1, #2)으로 사용했다 |
| [Bolelli 2024/2025: ToothFairy Challenge](../2024/2024_Bolelli_ToothFairy.md) | 후속. Maxillo를 ToothFairy(443 스캔, 153 dense)로 확장하고 외부 기관 테스트 세트로 챌린지를 열었다. 본 논문의 PosPadUNet3D와 deep label expansion은 그 논문 Related Work에서 첫 공개 데이터셋의 기준 모델로 소개된다 |
| [Bolelli 2025: ToothFairy2](../2025/2025_Bolelli_ToothFairy2.md) | 같은 그룹의 다구조 확장 데이터셋 |
| [Bolelli 2026: ToothFairy2 Challenge](../2026/2026_Bolelli_ToothFairy2Challenge.md) | 같은 그룹의 다구조 챌린지 결과 |
| [Cui 2019: ToothNet](../2019/2019_Cui_ToothNet.md) | 같은 CVPR 계열의 CBCT 치아 인식. IAC와 결합할 치아 분할 축 |
