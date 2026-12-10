# [TSegAgent] TSegAgent: Zero-Shot Tooth Segmentation via Geometry-Aware Vision-Language Agents

> **한 줄 요약**: IOS mesh를 곡률 heatmap과 함께 여러 시점으로 렌더링하고, SAM3에 text prompt "tooth"를 줘서 **학습 없이** 치아 instance를 뽑는다. 이를 mesh에 합친 뒤, 치열궁 곡선 순서, OBB 크기, 다단계 대화를 쓰는 VLM agent(ChatGPT 5.2)가 비치아 영역 제거와 FDI 번호 부여를 맡는다. 이렇게 Teeth3DS에서 mIoU 93.37%, 도메인이 다른 자체 데이터 340건에서 mIoU 82.10% / TLA 96.68%를 냈다. 지도학습한 3DTeethSAM과 DBGANet보다 높다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | Shaojie Zhuang 외 5명 (Lu Yin\*, Guangshun Wei, Yunpeng Li, Xilu Wang, Yuanfeng Zhou\*; \*교신 Yuanfeng Zhou, Lu Yin) · Shandong University(Zhuang, Wei, Zhou), University of Surrey(Yin, Wang), King's College London(Li) |
| 학회/저널 · 연도 | arXiv 2603.19684 (v1 2026-03-20, v2 2026-04-19, **v3 2026-06-23**, 이 리뷰는 v3 기준). v1 comments는 "MICCAI 2026; Under review"였고, v3 abs 페이지에는 comments가 없다. 공식 GitHub README는 "official implementation of **MICCAI 2026 paper**"라고 적었다. MICCAI 2026 프로시딩(LNCS)의 서지 정보는 **원문 미확인**. 어느 쪽이든 연도는 2026 |
| 링크 | [arXiv](https://arxiv.org/abs/2603.19684) · [arXiv HTML v3](https://arxiv.org/html/2603.19684v3) · [PDF v3](https://arxiv.org/pdf/2603.19684v3) · [Code](https://github.com/znshje/TSegAgent) (Apache-2.0) · [Data: Teeth3DS+ (OSF)](https://osf.io/xctdy/) · 자체 데이터는 비공개 |
| 태스크 | IOS 치아 instance 분할 + FDI 번호 부여, **zero-shot**(치아용 학습 없음) |
| 대상 구조 | IOS mesh의 치관 instance와 비치아 영역(잇몸, 치간 유두) |
| 데이터 | ① Teeth3DS: 논문은 "1200 3D tooth models"라고 씀(아래 불일치 메모 참고). 비교 방법은 Teeth3DS 학습셋으로 학습하고 테스트셋으로 평가. 테스트 건수는 **원문 미확인**(코드는 공식 `Teeth3DS_train_test_split`의 testing 목록 사용) ② 협력 치과의 자체 데이터 340건(테스트 전용, Teeth3DS와 같은 라벨 체계, 대부분 **석고 모델 스캔**이라 결손·간섭·아티팩트가 더 심함) |
| 핵심 지표 | Teeth3DS: mIoU 93.37 · TLA 96.40 · TSA 96.76 · TIR 97.46 · TIR₌₁ 87.17 / 자체 데이터: 82.10 · 96.68 · 95.99 · 85.41 · 51.96 (Table 1, %) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#IOS` `#zero-shot` `#SAM3` `#text-prompt` `#VLM-agent` `#multi-view-rendering` `#FDI-numbering` `#dental-arch-prior` `#Teeth3DS` `#domain-generalization`

---

## 1. 3줄 요약

1. **문제** — 기존 IOS 치아 분할·번호 방법은 촘촘히 라벨링한 데이터로 3D 네트워크를 학습한다. 라벨 비용이 크고, 다른 스캐너, 기관, 석고 모델로 가면 성능이 급락한다. SAM 기반 방법(IOSSAM, 3DTeethSAM)도 치아 검출기나 refiner를 학습해야 하고, 스스로 오류를 감지하지 못한다.
2. **방법** — 분할과 번호 부여를 "학습 문제"가 아니라 "zero-shot 기하 추론 문제"로 다시 정의한다. ① 다시점 렌더링 + 곡률 heatmap → SAM3("tooth") → IoU, 포함 관계 기반 다시점 mask 병합. ② 치열궁 2차 곡선으로 instance 순서 정렬. ③ OBB 크기를 텍스트로 준 VLM과 4라운드 대화: 비치아 제거 → 중절치 식별 → 전체 번호 부여 → 대칭, 순서, 부피 일관성 기반 오류 수정.
3. **결과** — Teeth3DS에서 학습 없이 mIoU 93.37%(3DTeethSAM 재평가 92.03%)를 냈다. 석고 모델 위주 자체 데이터에서는 지도학습 방법들의 TLA가 34–97로 흔들리는 반면 TSegAgent는 96.68을 유지했다. 다만 TIR₌₁(모든 치아 번호가 다 맞은 스캔 비율)은 51.96%라 절반 정도의 스캔은 여전히 어딘가 틀린다.

## 2. 그림으로 보는 논문

> 그림 링크는 arXiv HTML v3의 figure anchor다. 쪽 번호는 arXiv PDF v3 기준(10쪽)이다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력: IOS mesh<br/>상악 또는 하악"] --> R["다시점 렌더링<br/>교합면 수직, 전후, 좌우 측면<br/>각 축 10-30도 섭동 시점 추가<br/>곡률 heatmap 합성"]
    R --> S["SAM3, 동결<br/>text prompt: tooth<br/>시점별 후보 mask"]
    S --> P["mesh로 역투영<br/>face 단위 대응"]
    P --> M["다시점 mask 병합<br/>IoU가 임계값을 넘으면 같은 instance<br/>포함 관계는 시점 간 다수결"]
    M --> O["Instance ID 재정렬<br/>centroid를 XY 평면에 투영<br/>2차 다항식 치열궁 fitting<br/>곡선 매개변수 순으로 정렬"]
    O --> V1["VLM 1라운드<br/>비치아 영역 제거<br/>잇몸, 치간 유두"]
    V1 --> V2["VLM 2라운드<br/>중절치 식별<br/>치열궁 대칭과 크기 대응"]
    V2 --> V3["VLM 3라운드<br/>전체 치열 FDI 분류<br/>상대 위치, 형태, 부피"]
    V3 --> V4["오류 감지와 수정<br/>좌우 대칭, 순서 일관성<br/>대응 치아 부피 유사성"]
    V4 -->|"위반 시 추가 대화"| V3
    V4 --> OUT["출력: 치아 instance별 FDI 번호"]
    B["VLM 입력<br/>임시 ID가 찍힌 다시점 렌더링<br/>+ 치아별 OBB 3축 크기 텍스트"] --> V1
```

학습하는 부분이 전혀 없다. 사용하는 VLM은 논문 실험에서 "ChatGPT 5.2"이고, 코드는 doubao-seed 1.8도 지원한다(README). 상세 text prompt는 논문이 아니라 소스 코드에 있다고 밝혔다.

### 2.2 핵심 Figure 해설

#### Fig. 1 — TSegAgent 파이프라인 ([원문 보기](https://arxiv.org/html/2603.19684v3#S1.F1), [PDF p.3](https://arxiv.org/pdf/2603.19684v3#page=3))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 위쪽은 다시점 이미지 → zero-shot instance 분할 → 치아 식별 agent의 큰 흐름. 아래쪽은 상세 내용: 곡률을 입힌 렌더링, SAM3(눈송이 = 동결)의 시점별 mask, Mask Merging, ID Reordering, OBB Size, 임시 ID가 찍힌 렌더링 입력, VLM 대화 4단계 | 왼쪽부터 오른쪽으로 읽는다. VLM 대화 상자는 위에서 아래로 진행한다 | **분할은 SAM3, 번호는 VLM**으로 역할이 나뉜다. 기하 사전지식(치열궁 순서, OBB 크기)은 학습 대신 **입력 텍스트와 이미지 위 ID 표기**로 VLM에 전달된다 |

#### Fig. 2 — 치아 분류의 대표적 어려운 경우 ([원문 보기](https://arxiv.org/html/2603.19684v3#S2.F2), [PDF p.4](https://arxiv.org/pdf/2603.19684v3#page=4))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| SAM3 단계 직후 남는 오류 세 종류: (a) 비치아 영역(잇몸)이 instance로 잡힘, (b) 가림이나 복잡한 형태 때문에 한 치아가 여러 instance로 과분할, (c) 이웃 치아 사이 작은 치간 유두가 치아로 오인 | 세 개의 하위 그림 | **SAM3 zero-shot의 전형적 실패 모드**다. 이 오류들을 VLM 1라운드(크기, 위치, 형태 검사)가 대부분 걸러낸다고 주장한다. 우리가 SAM3를 IOS에 직접 쓸 때 예상해야 할 오류 목록으로 그대로 쓸 수 있다 |

#### Fig. 3 — 정성 비교 ([원문 보기](https://arxiv.org/html/2603.19684v3#S3.F3), [PDF p.6](https://arxiv.org/pdf/2603.19684v3#page=6))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| Teeth3DS 4건(위)과 자체 데이터 2건(아래)에서 MeshSegNet, TSGCNet, PTv3, DBGANet, CrossTooth, 3DTeethSAM, Ours, GT 비교 | 색이 FDI 번호, 빨간 화살표가 오류 지점 | 자체 데이터(석고 모델, 결손 심함)에서 PTv3, TSGCNet은 잇몸까지 색이 번지고, 3DTeethSAM도 번호 오류가 보인다. Ours 열에는 화살표가 없다. 하지만 **Ours의 실패 사례는 그림에 없다** |

**실패 사례**: 논문은 자기 방법의 실패 사례를 그림으로 보여주지 않는다. 표에서 읽을 수 있는 약점은 다음과 같다. (1) 자체 데이터에서 TIR₌₁ = 51.96%다. 스캔의 약 절반에서 적어도 한 치아의 번호가 틀린다. mIoU도 82.10%로 Teeth3DS보다 11점 낮다. (2) VLM이 없는 분할 단계만으로는 TLA가 75.21%다. 과분할, 잇몸 오검출이 많고, 이를 VLM이 정리하는 구조다. 따라서 VLM의 판단 오류가 곧 최종 오류가 된다. (3) Teeth3DS에서 TSA(치아-비치아 vertex F1)는 96.76%로, 지도학습한 3DTeethSAM(97.12%)보다 낮다. 치아와 잇몸 경계 자체의 정밀도는 지도학습보다 약간 떨어진다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

Teeth3DS mIoU (Table 1, %):

```mermaid
xychart-beta
    title "Table 1 Teeth3DS mIoU (%)"
    x-axis ["CrossTooth", "TSGCNet", "MeshSegNet", "DBGANet", "PTv3", "3DTeethSAM", "TSegAgent"]
    y-axis "mIoU (%)" 40 --> 100
    bar [47.51, 53.45, 76.46, 83.51, 83.61, 92.03, 93.37]
```

자체 데이터(도메인 이동) mIoU (Table 1, %): 지도학습 방법은 3DTeethSAM을 빼고 모두 20–40%대로 떨어진다.

```mermaid
xychart-beta
    title "Table 1 Private dataset mIoU (%)"
    x-axis ["TSGCNet", "CrossTooth", "PTv3", "MeshSegNet", "DBGANet", "3DTeethSAM", "TSegAgent"]
    y-axis "mIoU (%)" 0 --> 100
    bar [28.75, 35.17, 36.42, 38.69, 41.59, 81.42, 82.10]
```

자체 데이터 TIR₌₁ (Table 1, %, 모든 치아 번호가 맞은 스캔 비율):

```mermaid
xychart-beta
    title "Table 1 Private dataset TIR=1 (%)"
    x-axis ["TSGCNet", "CrossTooth", "PTv3", "DBGANet", "3DTeethSAM", "MeshSegNet", "TSegAgent"]
    y-axis "TIR=1 (%)" 0 --> 60
    bar [3.83, 6.76, 21.76, 22.06, 37.06, 39.41, 51.96]
```

### 3.2 핵심 수치 표

지표(3.2절): TLA = exp(−평균 정규화 centroid 거리), TSA = 치아/비치아 vertex 이진 F1, TIR = 매칭된 GT 치아 중 번호가 맞은 비율, TIR₌₁ = TIR이 1인 스캔의 비율, mIoU = GT 치아마다 같은 라벨의 예측과 계산한 IoU의 평균. 모두 클수록 좋다. ±는 스캔 간 표준편차다.

Table 1 (%):

| 방법 | mIoU ↑ | TLA ↑ | TSA ↑ | TIR ↑ | TIR₌₁ ↑ |
| --- | --- | --- | --- | --- | --- |
| *Teeth3DS* |  |  |  |  |  |
| MeshSegNet | 76.46 ± 13.2 | 90.98 ± 11.8 | 89.70 ± 4.5 | 95.09 ± 14.3 | 83.33 |
| PTv3 | 83.61 ± 11.6 | 94.45 ± 8.3 | 95.22 ± 1.5 | 95.29 ± 12.1 | 79.67 |
| TSGCNet | 53.45 ± 14.4 | 82.80 ± 10.8 | 85.23 ± 3.7 | 85.99 ± 20.3 | 51.17 |
| DBGANet | 83.51 ± 13.1 | 95.37 ± 7.0 | 96.09 ± 1.4 | 95.80 ± 13.2 | 86.50 |
| CrossTooth | 47.51 ± 29.0 | 63.57 ± 47.2 | 72.29 ± 34.69 | 70.21 ± 40.0 | 49.17 |
| 3DTeethSAM | 92.03 ± 9.5 | 93.64 ± 13.9 | **97.12 ± 2.5** | 96.03 ± 12.0 | 85.00 |
| **TSegAgent** | **93.37 ± 2.8** | **96.40 ± 7.4** | 96.76 ± 1.5 | **97.46 ± 7.6** | **87.17** |
| *자체 데이터 (340건)* |  |  |  |  |  |
| MeshSegNet | 38.69 ± 22.7 | 80.83 ± 36.8 | 85.69 ± 9.1 | 76.33 ± 24.4 | 39.41 |
| PTv3 | 36.42 ± 19.3 | 81.40 ± 34.8 | 86.67 ± 4.6 | 60.84 ± 32.7 | 21.76 |
| TSGCNet | 28.75 ± 10.8 | 68.21 ± 12.8 | 80.70 ± 4.9 | 53.63 ± 22.7 | 3.83 |
| DBGANet | 41.59 ± 17.4 | 96.60 ± 10.7 | 91.10 ± 4.2 | 61.83 ± 26.9 | 22.06 |
| CrossTooth | 35.17 ± 22.1 | 34.48 ± 46.8 | 87.68 ± 6.6 | 46.99 ± 29.1 | 6.76 |
| 3DTeethSAM | 81.42 ± 14.1 | 70.98 ± 26.3 | 94.63 ± 8.5 | 82.42 ± 19.6 | 37.06 |
| **TSegAgent** | **82.10 ± 11.1** | **96.68 ± 1.8** | **95.99 ± 3.1** | **85.41 ± 17.9** | **51.96** |

**읽을 때 주의**:
- Teeth3DS에서 TSegAgent가 1위가 아닌 지표가 있다. TSA는 3DTeethSAM(97.12)이 더 높다. 본문의 "competitive performance"라는 표현이 정확하다.
- 자체 데이터에서 mIoU 차이(82.10 대 81.42)는 표준편차(±11–14)에 비해 아주 작다. 큰 차이는 **TLA**(96.68 대 70.98)와 **TIR₌₁**(51.96 대 37.06)에서 난다. 즉 SAM 계열 두 방법의 마스크 품질은 비슷하고, 차이는 **instance 구분과 번호 부여**에서 생긴다.
- **CrossTooth가 Teeth3DS에서 mIoU 47.51 ± 29.0**으로 매우 낮다. CVPR 2025 논문인 점을 생각하면 재학습 과정에 문제가 있었을 가능성이 있다. CrossTooth 원 논문 수치와 대조하지는 않았다([CrossTooth 리뷰](../2025/2025_CrossTooth.md)에서 확인할 것).
- 3DTeethSAM 재평가 값 mIoU 92.03은 원 논문의 T-mIoU 91.90과 가깝다. 다만 정의(GT 기준 같은 라벨 IoU)가 완전히 같은지는 확인하지 않았다.

**불일치 메모**:
- 3.1절은 "각 비교 방법을 Teeth3DS 학습셋으로 **처음부터(from scratch)** 학습"했다고 쓴다. 하지만 3DTeethSAM은 사전학습된 SAM2 위에 adapter를 학습하는 방법이라 "from scratch"가 아니다. 표현이 부정확하다.
- Teeth3DS를 "1200 3D tooth models"라고 썼다. 3DTeethSAM 논문과 OSF 데이터 페이지는 1,800건(환자 900명)이다. 1,200은 3DTeethSeg'22 공식 **학습** 분할 수와 같다. 테스트 건수는 논문에 없다.
- 렌더링 시점을 "**다섯** 방향에서 선택"한다고 하면서 실제로는 네 방향(교합면 수직, 전후, 좌, 우)만 나열한다.
- 3.4절은 "VLM 도입이 분할 품질을 크게 개선"한다고 쓰지만, TSA는 VLM 도입 후 96.45 → 95.59로 오히려 내려간다(Table 2). 올라가는 것은 TLA(75.21 → 91.67)다.

### 3.3 Ablation — 무엇이 효과가 있었나

Table 2 (Teeth3DS). VLM = VLM 사용, Conv. = 다단계 대화(문제 분해), Arch = 치열궁 기반 ID 재정렬, OBB = OBB 크기 텍스트:

| 제거·변경한 구성요소 | 성능 변화 (mIoU / TLA / TSA / TIR / TIR₌₁) | 해석 |
| --- | --- | --- |
| SAM3 분할만 (VLM 없음) | – / 75.21 / 96.45 / – / – | 번호가 없어 mIoU, TIR은 계산 불가. **TSA는 높지만 TLA가 낮다**: 치아/비치아 구분은 되지만 instance가 쪼개지거나 잇몸 조각이 섞인다 |
| + VLM + 대화 | 85.49 / 91.67 / 95.59 / 89.64 / 66.72 | VLM이 과분할과 비치아 영역을 걸러 TLA +16.46 |
| + Arch | 86.20 / 92.26 / 96.02 / 90.43 / 74.83 | 순서 정렬로 TIR₌₁ +8.11 |
| 전체에서 대화 분해 제거 (VLM + Arch + OBB, 한 번에 예측) | 83.14 / 95.73 / 96.27 / 86.36 / 71.17 | 전체 대비 mIoU −10.23, TIR −11.10. **문제를 라운드로 쪼개는 것이 가장 큰 기여** |
| 전체 (VLM + 대화 + Arch + OBB) | **93.37 / 96.40 / 96.76 / 97.46 / 87.17** | +Arch 설정 대비 OBB 추가로 mIoU +7.17, TIR +7.03, TIR₌₁ +12.34 |

OBB만 빼거나 Arch만 빼는 "전체에서 하나씩 제거" 설정은 대화 분해(Conv.)에 대해서만 있다. 그래서 OBB와 Arch의 단독 기여는 누적 순서에 따라 달라질 수 있다. VLM 종류(ChatGPT 5.2 대 doubao-seed 1.8 등)를 바꾼 비교, 시점 수나 곡률 heatmap 유무, 병합 임계값에 대한 ablation은 **없다**.

## 4. 방법 핵심

- **입력/출력**: IOS mesh → face 단위 치아 instance + FDI 번호. 학습 데이터 불필요.
- **백본**: SAM3(text prompt "tooth", 동결) + 범용 VLM(논문은 ChatGPT 5.2, 코드는 doubao-seed 1.8도 지원). 둘 다 치과 데이터로 fine-tune하지 않는다.
- **핵심 아이디어**:
  1. **다시점 + 곡률**: 교합면, 전후, 좌우 방향과 10–30° 섭동 시점에서 렌더링하고, 곡률 heatmap을 겹쳐 흐릿한 경계를 강조한다. 정확한 시점 수는 **원문 미확인**.
  2. **다시점 mask 병합**: IoU가 임계값을 넘으면 같은 instance로 본다. 한쪽 포함 비율이 임계값을 넘으면 "포함/비포함" 관계를 전 시점 다수결로 정해 instance를 나눈다. 임계값은 **원문 미확인**.
  3. **기하 사전지식을 텍스트·이미지로 주입**: 치열궁 2차 곡선으로 ID를 정렬하고 이미지에 임시 ID를 찍는다. 치아별 OBB 3축 크기를 프롬프트에 넣는다.
  4. **문제 분해 + 자기 수정**: 비치아 제거 → 중절치 → 전체 → 대칭, 순서, 부피 위반 검사 후 재질문. 저자는 분할 이득이 주로 비치아 필터링과 과분할 제거에서, 번호 이득은 주로 오류 수정에서 온다고 쓴다.
- **손실 함수**: 없음(학습하지 않음).
- **학습 설정**: 없음. 실행 환경은 README 기준 Python 3.12 이상, PyTorch 2.7 이상, CUDA 12.6 이상 GPU, OpenGL. **추론 시간, VLM API 호출 수, 스캔당 비용은 보고하지 않았다**(초록과 서론은 "low computational cost"를 주장하지만 수치는 **원문 미확인**).

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| **치아 라벨 0건**으로 Teeth3DS에서 지도학습 SOTA급 성능(mIoU 93.37) | 번호 부여의 핵심이 **상용 VLM API(ChatGPT 5.2)**다. 환자 데이터 렌더링이 외부로 나가고, 비용·지연·버전 변경·비결정성에 따른 재현성 문제가 있다. 로컬 오픈 VLM으로 실험한 결과는 없다 |
| 도메인 이동(석고 모델 위주 자체 데이터 340건)에서 가장 견고하다. 표준편차도 작다(Teeth3DS mIoU ±2.8) | 자체 데이터가 비공개이고, 스캐너와 획득 조건이 불명확하다. 자체 데이터에서 TIR₌₁ 51.96%로 완전 자동화에는 아직 부족 |
| 기하 사전지식을 학습 없이 프롬프트로 넣는다. 해석 가능한 중간 산출물(비치아 판정, 중절치 ID)이 남는다 | 시점 수, 병합 임계값, 추론 시간, 비용 등 핵심 하이퍼파라미터와 비용 수치가 논문에 없다. 프롬프트는 코드에만 있다 |
| 코드 공개(Apache-2.0), Teeth3DS 평가 스크립트 포함 | 비교 방법 재학습 결과 일부가 의심스럽다(CrossTooth 47.51). "from scratch" 서술, 데이터 수, 시점 수 등 서술 오류 |
| ablation으로 "문제를 라운드로 쪼개기"와 "OBB 크기 텍스트"의 효과를 수치로 보였다 | 경계 정밀도는 지도학습보다 약간 낮다(TSA 96.76 대 3DTeethSAM 97.12). mm 거리 지표가 없다 |

**재현성**: 코드 ☑ (Apache-2.0) · 가중치: 자체 학습 가중치는 없음. 의존성 SAM3 가중치는 Meta의 **SAM License**(Apache 아님, 접근 승인 필요. README도 "SAM3 가중치 접근 권한 확보"를 요구), VLM은 **상용 API**(OpenAI 또는 ByteDance Ark 키 필요) · 데이터 ◐ (Teeth3DS 공개, CC BY-NC-ND 4.0 / 자체 340건 비공개). 논문 텍스트 라이선스는 CC BY-NC-SA 4.0.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **라벨 예산이 작은 팀에 가장 직접적인 도구.** 코드가 Apache-2.0이고 학습이 필요 없다. 우리 IOS에 그대로 돌려서 (a) 치아 instance + FDI 번호 **사전 라벨**을 만들고, (b) 사람은 틀린 번호와 경계만 고치면 된다. 자체 데이터 기준 스캔의 약 절반은 번호가 전부 맞는다(TIR₌₁ 51.96%). 나머지도 대부분은 일부 치아만 고치면 될 것으로 보인다(TIR 85.41%).
  - **SAM3 단독도 쓸모가 있다**: VLM 없이 SAM3 + 다시점 병합만으로 TSA 96.45%(치아 대 비치아 vertex F1)가 나온다. **치아-잇몸 이진 분할(치은연 위치)만 필요하다면** VLM API 없이 로컬에서 SAM3만으로 출발할 수 있다. 로봇이 "어디까지가 치아인가"를 아는 데에는 이것으로 충분할 수 있다. instance 구분(TLA 75.21%)은 부족하므로, 치아별 정보가 필요하면 후처리가 필요하다.
  - **CBCT–IOS 정합**: TSegAgent의 FDI 번호를 CBCT 쪽 번호([ToothSeg](../../cbct/2025/2025_ToothSeg.md) 등)와 맞추면 치아별 대응점(centroid)으로 초기 정합을 만들 수 있다. 번호가 한 칸 밀리면 정합이 크게 틀리므로, 정합 단계에서는 TIR₌₁이 핵심 지표다. 자체 데이터에서 51.96%이므로 사람 확인이나 정합 잔차 기반 자동 검증 단계를 반드시 둔다.
  - **"문제 분해 + 기하 사전지식을 텍스트로" 패턴**: Table 2에서 대화 분해를 빼면 mIoU가 10점 떨어진다. VLM을 다른 치과 작업(예: 로봇 작업 대상 치아 지정 확인)에 쓸 때도 한 번에 묻지 말고 단계별로 묻는 설계가 효과적이라는 근거다.
- **주의할 점**:
  - **환자 데이터 외부 전송**: 번호 부여 단계가 OpenAI나 ByteDance API를 호출한다. IOS 렌더링 이미지는 얼굴이 없어도 의료 데이터이므로, 내부 IRB나 개인정보 규정상 외부 API 사용이 가능한지 먼저 확인해야 한다. 불가능하면 로컬 오픈 VLM으로 바꿔야 하는데, 그 경우의 성능은 논문에 없어서 우리가 직접 측정해야 한다.
  - **SAM3 라이선스**: SAM3는 Meta의 "SAM License"(2025-11-19)다. 사용, 수정, 재배포, 파생물 작성을 허용하지만 다음 조건이 붙는다. 논문 발표 시 SAM 사용을 명시해야 하고, 무역통제나 ITAR 관련 용도(군사 등)는 금지되며, Meta가 약관을 바꿀 수 있고, 가중치는 접근 승인을 받아야 한다. 제품에 넣기 전에 법무 검토가 필요하다. 반면 **SAM2는 코드와 가중치 모두 Apache-2.0**이라 조건이 단순하다. 같은 zero-shot 구조를 SAM2(점, box prompt)로 대체하면 text prompt가 없어 자동화가 어렵다. 3DTeethSAM 결과(GT 점 prompt로도 T-mIoU 52%)를 보면 SAM2 점 prompt 대체는 비관적이다.
  - **결정성과 재현성**: 상용 VLM은 버전과 샘플링에 따라 답이 달라질 수 있다. 로봇 경로 계획의 입력으로 쓰려면 같은 스캔에 여러 번 돌려서 번호 일관성부터 측정해야 한다.
  - **경계 정밀도와 가림**: 2D 다시점 투영 방식이라 렌더링에서 가려지는 치간부나 언더컷은 mask가 비거나 시점 간에 충돌한다. 치은연 mm 오차는 보고되지 않았으므로 로봇 안전 마진을 정하려면 우리가 측정해야 한다.
  - **비용과 지연**: 스캔당 VLM 호출 수, 시간, 비용이 없다. 수술 중 실시간용이 아니라 **수술 전 계획 단계**의 오프라인 도구로 보는 것이 현실적이다.
- **다음 액션**:
  - [ ] SAM3 가중치 접근 승인을 받고, VLM 없이 `--disable-gpt` 모드로 우리 IOS 20건을 돌려 치아-잇몸 이진 분할(TSA)과 치은연 표면 거리(mm)를 측정 — 담당자 미정 — 기한 미정
  - [ ] 외부 VLM API에 IOS 렌더링을 보내도 되는지 내부 규정과 IRB 확인. 안 되면 로컬 오픈 VLM으로 대체했을 때의 TIR, TIR₌₁ 측정 — 담당자 미정 — 기한 미정
  - [ ] 같은 스캔을 5회 반복 실행해 FDI 번호 일관성(VLM 비결정성) 측정 — 담당자 미정 — 기한 미정
  - [ ] TSegAgent 사전 라벨 → 사람 수정에 드는 시간을 처음부터 라벨링하는 시간과 비교. 결과를 3DTeethSAM adapter 학습 데이터로 쓰는 반자동 루프 설계 — 담당자 미정 — 기한 미정
  - [ ] SAM3 License와 Teeth3DS CC BY-NC-ND의 제품화 영향 법무 검토 요청 — 담당자 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [3DTeethSAM (Lu et al., 2025)](../2026/2026_Lu_3DTeethSAM.md) | **직접 선행·비교 대상.** 같은 다시점 렌더링 + SAM 아이디어지만, SAM2 위에 adapter를 지도학습한다. TSegAgent Table 1에서 Teeth3DS mIoU 92.03, 자체 데이터 TLA 70.98 |
| [Teeth3DS (Ben-Hamadou et al., 2022)](../2022/2022_BenHamadou_Teeth3DS.md) | 평가 데이터셋([1]) |
| [3DTeethSeg'22 Challenge (Ben-Hamadou et al., 2023)](../2023/2023_BenHamadou_3DTeethSeg22.md) | TLA, TSA, TIR 지표의 출처 |
| [MeshSegNet (Lian et al., 2020)](../2020/2020_Lian_MeshSegNet.md) | 비교 대상. 자체 데이터 TIR₌₁ 39.41로 지도학습 중에서는 오히려 견고 |
| [TSGCNet (Zhang et al., 2021)](../2021/2021_Zhang_TSGCNet.md) | 비교 대상(도메인 이동에 가장 취약, 자체 데이터 TIR₌₁ 3.83) |
| [CrossTooth (2025)](../2025/2025_CrossTooth.md) | 비교 대상(Xi et al., CVPR 2025, 인용 [21]). TSegAgent의 재학습 수치가 비정상적으로 낮아 원 논문과 대조가 필요 |
| [TSegNet (Cui et al., 2021)](../2020/2020_Cui_TSegNet.md) | 지도학습 instance 분할 선행 연구(인용 [3]) |
| [BATISNet (2025)](../2025/2025_BATISNet.md) | 대조: 3D point cloud 지도학습 instance 분할. TSegAgent 사전 라벨로 학습 데이터를 만들 때의 경량 3D 모델 후보 |
| [Mask3D (Schult et al., 2023)](../2023/2023_Schult_Mask3D.md) · [OneFormer3D (Kolodiazhnyi et al., 2024)](../2024/2024_Kolodiazhnyi_OneFormer3D.md) | 범용 3D instance 분할. zero-shot 사전 라벨을 정답 삼아 학습할 3D 모델 후보 |
| [SegDINO3D (2025)](../2026/2026_SegDINO3D.md) | 2D foundation feature를 3D instance 분할에 결합하는 범용 접근. "2D foundation model을 3D로" 노선의 다른 형태 |
| [3D-U-SAM (Zhang et al., 2023)](../../cbct/2023/2023_Zhang_3D-U-SAM.md) | CBCT 쪽 SAM few-shot 적응. CBCT는 few-shot 학습, IOS는 zero-shot 추론이라는 대조 |
| [ToothSeg (2025)](../../cbct/2025/2025_ToothSeg.md) | CBCT 치아 instance + FDI. TSegAgent의 IOS FDI 출력과 번호 단위로 대응시켜 CBCT–IOS 정합 가능 |
