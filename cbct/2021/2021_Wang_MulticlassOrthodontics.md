# [Wang 2021] Multiclass CBCT Image Segmentation for Orthodontics with Deep Learning

> **한 줄 요약**: 파라미터가 적은 2D MS-D(mixed-scale dense) CNN 하나로 CBCT의 턱뼈(상·하악)와 치아를 동시에 분할(3-class)했다. 28개 스캔 4-fold 교차검증에서 DSC는 턱 0.934, 치아 0.945였고, 표면 편차(MAD)는 턱 0.390 mm, 치아 0.204 mm였다. 성능은 binary 네트워크 2개를 따로 쓰는 경우와 통계적으로 동등했고, 라벨 충돌은 없었다.

| 항목 | 내용 |
| --- | --- |
| 저자 · 소속 | H. Wang, J. Minnema, K.J. Batenburg, T. Forouzanfar, F.J. Hu, G. Wu (6명) · Amsterdam UMC / Vrije Universiteit Amsterdam(ACTA), Centrum Wiskunde & Informatica(CWI), Zhejiang Shuren University |
| 학회/저널 · 연도 | Journal of Dental Research 100(9):943–949, 2021 (온라인 2021-03-30) |
| 링크 | [Paper (DOI)](https://doi.org/10.1177/00220345211005338) · [PMC8293763 (Open Access, CC BY-NC 4.0)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8293763/) · [CWI 저장소 PDF](https://ir.cwi.nl/pub/30755/30755.pdf) · [Supplemental Appendix](https://journals.sagepub.com/doi/suppl/10.1177/00220345211005338) · arXiv: 없음 · Code: [msd_pytorch (MS-D 구현체, GPL-3.0)](https://github.com/ahendriksen/msd_pytorch). 학습 스크립트와 가중치는 없음 · Data: 없음 |
| 태스크 | 3-class semantic segmentation (jaw / teeth / background), 2D slice 단위 |
| 대상 구조 | 턱뼈(상악+하악을 1 클래스), 치아(상·하악 치아 전체를 1 클래스). 개별 치아·하치조관(IAN)은 대상 아님 |
| 데이터 | Shanghai Xuhui Dental Center 교정 환자 CBCT 30개(11~24세, 평균 14.2±3.4세) · 4-fold 교차검증 28개 + epoch 결정용 검증 2개 · 비공개 · NewTom VGi, axial 512×512, voxel 0.3 mm · 금속 수복물·임플란트·크라운 없음, 결손치 없음 |
| 핵심 지표 | Multiclass DSC: jaw 0.934±0.019 · teeth 0.945±0.021 / MAD: jaw 0.390±0.093 mm · teeth 0.204±0.061 mm / 스캔당 약 25 s (수동 약 5 h) |
| 읽은 날 · 읽은 사람 | 2026-12-10 · Claude |

**키워드**: `#CBCT` `#multiclass-segmentation` `#jaw` `#teeth` `#MS-D-network` `#orthodontics` `#surface-deviation` `#JDR`

---

## 1. 3줄 요약

1. **문제** — 교정 진단·치료 계획에는 상·하악과 치아의 3D 모델이 모두 필요하다. 그런데 기존 CNN 연구는 하악이나 치아 중 하나만 분할(binary)했다. binary 네트워크 2개를 따로 돌리면 학습 시간이 2배가 되고, 같은 voxel을 둘 다 "내 것"으로 칠하는 라벨 충돌이 생긴다.
2. **방법** — dilated convolution과 dense connection으로 파라미터 수를 크게 줄인 MS-D 네트워크(depth 100, width 1)로 jaw / teeth / background를 한 번에 분할한다. 같은 네트워크로 binary(jaw만, teeth만) 실험도 해서 동등성 검정으로 비교한다.
3. **결과** — DSC는 jaw 0.934, teeth 0.945(multiclass)로 binary(0.933, 0.948)와 95% 신뢰도로 동등했다. 스캔당 약 25초였다(수동 약 5시간).

## 2. 그림으로 보는 논문

> PMC 전문(CC BY-NC 4.0)에서 Figure 1~5를 볼 수 있다. 상세 학습 설정과 MAD 표는 Supplemental Appendix에 있다.

### 2.1 전체 파이프라인 (다시 그리기)

```mermaid
flowchart LR
    A["입력 CBCT<br/>NewTom VGi<br/>axial 512x512, 0.3 mm"] --> B["턱과 치아 영역으로 crop<br/>axial 크기 255~384<br/>30 스캔 9507 slice"]
    B --> C["2D axial slice 입력<br/>batch size 1"]
    C --> D["MS-D network<br/>depth 100, width 1<br/>dilation 1~10 반복, dense 연결"]
    D --> E["3-class 출력<br/>jaw / teeth / background"]
    E --> F["slice를 쌓아 3D 볼륨 복원"]
    F --> G["3D Slicer로 3D 모델 변환"]
    G --> H["평가: 볼륨 DSC<br/>GOM Inspect 표면 편차, MAD"]
```

### 2.2 핵심 Figure 해설

#### Fig. 1 — MS-D 구조와 4-fold 교차검증 ([원문 보기](https://pmc.ncbi.nlm.nih.gov/articles/PMC8293763/figure/fig1-00220345211005338/))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (A) depth 3, width 1 MS-D 예시: 각 층이 이전 모든 층의 출력을 입력으로 받고(dense), 층마다 dilation이 다르다. (B) 28 스캔을 S1~S4(각 7개)로 나눠 3개로 학습하고 1개로 테스트하는 4-fold 구성 | (A)의 화살표가 모든 앞 층에서 뒤 층으로 이어지는 것이 dense 연결이다. 실제 모델은 depth 100이며, dilation을 1→10으로 키운 뒤 다시 1로 돌아가는 패턴을 반복한다 | U-Net 같은 down/up-sampling 없이 dilation으로 다중 스케일을 잡는다. 그래서 파라미터가 적어 30 스캔 같은 소규모 데이터에서 과적합 위험이 낮다는 것이 저자들의 선택 이유다. (B)는 테스트 세트를 고정하지 않고 28개 전부를 한 번씩 테스트하는 방식이다 |

#### Fig. 2 — multiclass vs binary DSC 비교 ([원문 보기](https://pmc.ncbi.nlm.nih.gov/articles/PMC8293763/figure/fig2-00220345211005338/))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (A) jaw, (B) teeth의 환자별 DSC 산점도(검은 점 = multiclass, 흰 점 = binary, 가로선 = 평균±SD). (C)(D) DSC가 가장 낮았던 환자의 3D 모델 | 두 열의 분포가 거의 겹친다. (B) teeth에서 0.88~0.89에 떨어진 점 2개가 이상치(환자 2) | 동등성 검정(90% CI가 ±0.005 이내)을 통과했다. 최저 DSC는 모델 오류가 아니라 **GT 오류** 때문이었다. 환자 3은 GT에서 상악 일부가 빠졌고, 환자 2는 GT에 미맹출 치아가 빠졌는데 모델은 이를 분할했다 |

#### Fig. 3 — 정성 결과(Qualitative) ([원문 보기](https://pmc.ncbi.nlm.nih.gov/articles/PMC8293763/figure/fig3-00220345211005338/))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| 환자 9의 서로 다른 높이 axial slice 5장: 원본 / GT / MS-D 결과 / 차이 지도 | 차이 지도에서 jaw의 FN·FP와 teeth의 FN·FP를 각각 다른 색으로 표시 | 오차는 대부분 구조물 **경계에서 약 1 pixel(0.3 mm)** 수준이다. (E) slice에서는 상악동 주변의 얇은 뼈가 누락됐다 |

#### Fig. 4·5 — 표면 편차 박스플롯과 색 지도 ([Fig. 4 원문](https://pmc.ncbi.nlm.nih.gov/articles/PMC8293763/figure/fig4-00220345211005338/) · [Fig. 5 원문](https://pmc.ncbi.nlm.nih.gov/articles/PMC8293763/figure/fig5-00220345211005338/))

| 무엇을 보여주나 | 어떻게 읽나 | 핵심 포인트 |
| --- | --- | --- |
| (A) 환자별 표면 편차 분포(상자 = IQR, 수염 = 10~90 백분위), multiclass와 binary 비교. (B) MAD 최소·평균·최대 환자의 3D 색 지도(정면·후면·등각) | 0 mm 근처에 몰릴수록 좋다. 색 지도에서는 경계가 크게 벗어난 부위가 붉은색이나 푸른색으로 나타난다. 편차는 ±5 mm 범위에서 분석했다 | Jaw MAD는 multiclass 0.390 mm vs binary 0.410 mm, teeth MAD는 0.204 mm vs 0.163 mm. 최대 MAD 환자(jaw: 환자 12)는 **움직임 아티팩트** 때문에 하악지(ramus)와 과두(condyle) 분할이 나빴다 |

**실패 사례**: (1) 경계의 partial volume 효과로 인한 약 1 pixel 오차(Fig. 3). (2) 상악동 주변 얇은 뼈 누락(Fig. 3E). (3) 움직임 아티팩트가 있는 스캔에서 ramus·condyle 분할 불량(Fig. 4B, 환자 12). (4) GT 오류(미맹출 치아 누락, 상악 일부 누락)로 생긴 낮은 DSC(Fig. 2C·D). 금속 아티팩트는 데이터에 **없어서** 평가되지 않았다. binary 방식에서 생기는 jaw/teeth 라벨 충돌은 Appendix Figure에 있다.

## 3. 그래프·표로 보는 결과

### 3.1 주요 결과 차트 (다시 그리기)

```mermaid
xychart-beta
    title "Multiclass vs Binary - DSC (%), 28 스캔 평균"
    x-axis ["Jaw multiclass", "Jaw binary", "Teeth multiclass", "Teeth binary"]
    y-axis "DSC (%)" 90 --> 96
    bar [93.4, 93.3, 94.5, 94.8]
```

```mermaid
xychart-beta
    title "Multiclass vs Binary - 표면 MAD (mm, 낮을수록 좋음)"
    x-axis ["Jaw multiclass", "Jaw binary", "Teeth multiclass", "Teeth binary"]
    y-axis "MAD (mm)" 0 --> 0.5
    bar [0.390, 0.410, 0.204, 0.163]
```

### 3.2 핵심 수치 표

| 방법 | Dice ↑ | HD95 (mm) ↓ | 기타 지표 | 비고 |
| --- | --- | --- | --- | --- |
| MS-D binary — jaw | 0.933±0.020 (0.892~0.966) | 보고 안 함 | MAD 0.410±0.103 mm | 네트워크 2개 필요, 라벨 충돌 발생 |
| MS-D binary — teeth | 0.948±0.021 (0.889~0.973) | 보고 안 함 | MAD 0.163±0.051 mm | 〃 |
| **MS-D multiclass — jaw** | **0.934±0.019** (0.901~0.968) | 보고 안 함 | MAD 0.390±0.093 mm | 네트워크 1개 |
| **MS-D multiclass — teeth** | **0.945±0.021** (0.881~0.971) | 보고 안 함 | MAD 0.204±0.061 mm | 〃 |
| 수동 분할 | (GT) | – | 약 5 h/스캔 | MS-D 추론 약 25 s/스캔 |

동등성 검정: multiclass − binary DSC 차이의 90% CI는 jaw −0.001~0.003, teeth −0.004~−0.001. 둘 다 ±0.005 안에 있어 95% 신뢰도로 동등하다.

참고로 Discussion에 나온 문헌 수치(**데이터셋이 모두 달라 직접 비교 불가**라고 저자들이 명시):

| 문헌 | 대상 | 보고 수치 |
| --- | --- | --- |
| Qiu et al. 2018 | 하악 | DSC 0.896 |
| S. Chen et al. 2020 | 상악 | DSC 0.800±0.029 |
| Lee et al. 2020 | 치아 | DSC 0.910~0.918 |
| Cui et al. 2019 (ToothNet) | 치아 | DSC 0.926 |
| Wang et al. 2016 (random forest) | 하악 / 상·하악 치아 | 표면 편차 0.420±0.150 / 0.312±0.103, 0.346±0.154 mm |
| Y. Chen et al. 2020 | 개별 치아 | 표면 편차 0.363±0.145 mm |

### 3.3 Ablation — 무엇이 효과가 있었나

| 제거·변경한 구성요소 | 성능 변화 | 해석 |
| --- | --- | --- |
| multiclass(3 클래스) → binary 2개(jaw만 / teeth만) | DSC jaw 0.934 → 0.933, teeth 0.945 → 0.948. MAD jaw 0.390 → 0.410 mm, teeth 0.204 → 0.163 mm | DSC는 동등하다. 치아 표면 편차만 binary가 약간 낫다. multiclass는 학습 시간이 절반이고(네트워크 1개, 약 20 h) 라벨 충돌이 없다 |
| 네트워크 구조 비교 (U-Net 등) | 이 논문에서는 실험하지 않음 | MS-D와 U-Net이 비슷한 정확도라는 근거로 선행 연구(Pelt & Sethian 2018)만 인용 |

## 4. 방법 핵심

- **입력/출력**: 2D axial slice(턱·치아 영역 crop, 255~384 크기) 입력 → slice별 3-class 마스크 출력 → 3D로 쌓음. 3D 문맥은 쓰지 않는다.
- **백본**: MS-D network(Pelt & Sethian 2018, PNAS). depth 100, width 1, 3×3 dilated conv. dilation은 1층에서 1로 시작해 층마다 1씩 늘리고, 10층마다 1로 리셋한다. 모든 층이 densely connected. 구현은 Hendriksen의 `msd_pytorch`.
- **핵심 아이디어**:
  1. 파라미터가 적은 MS-D로 소규모 데이터(30 스캔)에서도 과적합 없이 학습한다.
  2. jaw와 teeth를 한 네트워크에서 voxel마다 하나의 클래스만 고르게 분할해 binary 2개 방식의 라벨 충돌을 구조적으로 없앤다.
  3. 테스트 세트를 고정하지 않고 4-fold로 28개 전부를 테스트해, 적은 데이터에서 평가 편향을 줄인다.
- **손실 함수**: 원문·Appendix에 명시 없음(원문 미확인).
- **학습 설정**: PyTorch 0.3.1, Python 3.6.1, Adam(기본값), batch size 1, 20 epoch(검증 스캔 2개로 결정), 1 epoch 약 1 h → 학습 약 20 h. HP Z840, Xeon E5-2687 v4, 64 GB RAM, GTX 1080 Ti. 추론 약 25 s/스캔. augmentation 언급 없음.
- **GT**: 치과의사 4명(경력 2년 이상)이 Mimics 21.0에서 전역 임계값 처리 후 수동 보정. 스캔당 1명만 라벨링해서 annotator 간 변동이 있다.

## 5. 평가

| 👍 강점 | 👎 한계 |
| --- | --- |
| "multiclass 하나 = binary 둘"이라는 실무 질문을 동등성 검정으로 깔끔하게 답했다 | 30 스캔, 1개 기관, 1개 장비(NewTom VGi), 11~24세 교정 환자로 매우 동질적이다. 외부 검증이 없다 |
| 볼륨 지표(DSC)와 표면 지표(표면 편차, MAD)를 함께 보고하고, 환자별 MAD 표까지 공개했다 | 금속 수복물·임플란트·크라운·결손치가 **전부 없는** 스캔만 썼다. 임상 현장 데이터와 거리가 멀다 |
| GT 오류를 숨기지 않고 최저 DSC의 원인으로 분석했다(미맹출 치아, 상악 누락) | 상악과 하악이 1 클래스, 치아도 1 클래스다. 개별 치아·하치조관이 없다. 상·하악 분리는 region growing 후처리로 하면 된다고만 언급한다 |
| 전문이 PMC에 CC BY-NC로 공개되어 있고, MS-D 구현체도 공개되어 있다 | 2D slice 단위라 slice 간 일관성을 보장하지 않는다. HD95 등 최대 오차 지표가 없다. 학습 스크립트·가중치·데이터는 비공개 |

**재현성**: 코드 ◐(MS-D 구현체 `msd_pytorch`만 공개, GPL-3.0. 학습 파이프라인은 없음) · 가중치 ☐ · 데이터 ☐(비공개). 논문 본문은 CC BY-NC 4.0 Open Access.

## 6. 우리 프로젝트에 주는 시사점

- **바로 쓸 수 있는 것**:
  - **평가 방법**: DSC와 함께 3D 모델 간 **표면 편차(MAD, 백분위 박스플롯, 색 지도)**를 보고하는 방식. 로봇 경로 계획은 메시 표면 기준이므로 이 지표가 우리에게 더 직접적이다. 환자별 표 형식(Appendix Table)도 그대로 차용할 수 있다.
  - **설계 교훈**: 뼈·치아·신경관을 따로 학습하지 말고 하나의 multi-class 모델로 학습해야 라벨 충돌(한 voxel이 뼈이면서 치아)이 구조적으로 없어진다. 로봇 안전 영역 계산에서 라벨 충돌은 모호성 그 자체이므로 중요하다.
  - **데이터가 적을 때의 평가 설계**: 고정 hold-out 대신 k-fold 테스트 + 별도 소규모 검증 세트.
- **주의할 점**:
  - 코드 라이선스: `msd_pytorch`는 **GPL-3.0**이다. 상용 로봇 소프트웨어에 링크하면 소스 공개 의무가 생길 수 있으므로 참고·연구용으로만 쓴다.
  - 도메인 갭: 금속 없음, 결손치 없음, 청소년 교정 환자, 0.3 mm, NewTom 1종. 임플란트 로봇 대상(성인, 결손 부위, 기존 수복물·임플란트로 인한 금속 아티팩트)과 정반대다. 이 수치를 우리 환경 기대치로 쓰면 안 된다.
  - 경계 오차가 약 1 pixel(0.3 mm)이고 MAD가 jaw 0.39 mm다. 평균 편차가 서브밀리미터여도 상악동 얇은 뼈 누락, 움직임 아티팩트에서의 ramus 붕괴 같은 **국소 대형 오류**가 있다. 안전 마진은 평균이 아닌 최대·상위 백분위 편차로 잡아야 한다.
  - 하치조관 클래스가 없으므로 신경 안전 마진 용도로는 쓸 수 없다.
- **다음 액션**:
  - [ ] 내부 분할 평가 파이프라인에 메시 기반 표면 편차(MAD, 90/95 백분위, 최대값)와 색 지도 출력을 추가 — 담당 미정 — 기한 미정
  - [ ] 뼈/치아/하악관을 단일 multi-class 모델로 학습할 때와 개별 binary 모델로 학습할 때의 라벨 충돌 voxel 수를 우리 데이터로 측정(DentalSegmentator 기반) — 담당 미정 — 기한 미정

## 7. 관련 논문

| 논문 | 관계 |
| --- | --- |
| [Cui et al. 2019, ToothNet](../2019/2019_Cui_ToothNet.md) | 선행 연구 — Discussion에서 치아 DSC 0.926으로 비교 인용 |
| [Shaheen et al. 2021, Multi-class Tooth](./2021_Shaheen_MultiClassTooth.md) | 동시기 연구 — 개별 치아 32 클래스 분할과 번호 부여. 본 논문을 multiclass CBCT 분할 사례로 인용 |
| [Jaskari et al. 2020, Mandibular Canal](../2020/2020_Jaskari_MandibularCanal.md) | 보완 — 본 논문에 없는 하악관(IAN) 분할 |
| [Cui et al. 2022, Tooth & Alveolar Bone](../2022/2022_Cui_ToothAlveolarBone.md) | 후속 — 치아 instance + 치조골을 대규모 다기관 데이터로 확장 |
| [Dot et al. 2024, DentalSegmentator](../2024/2024_Dot_DentalSegmentator.md) | 후속 — 상악/하악/상·하악 치아/하악관 5 클래스를 nnU-Net으로 공개. 본 논문을 "수동 분할 2~5시간" 근거와 선행 DL 연구로 인용 |
