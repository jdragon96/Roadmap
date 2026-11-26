# MLOps 개발 로드맵

> 모델을 "만드는 것"에서 끝나지 않고, **재현 가능하게 학습하고 · 안전하게 배포하고 · 지속적으로 감시하고 · 자동으로 개선하는** 시스템을 구축하기 위한 학습/개발 로드맵

- 작성일: 2026-11-26
- 예상 기간: 약 6~9개월 (주 10~15시간 기준)
- 대상: ML 모델은 다뤄봤지만 운영 환경 경험이 부족한 개발자 / 데이터 사이언티스트, 또는 ML 시스템으로 확장하려는 백엔드·DevOps 엔지니어

---

## 목차

1. [MLOps란?](#1-mlops란)
2. [전체 로드맵 한눈에 보기](#2-전체-로드맵-한눈에-보기)
3. [단계별 로드맵](#3-단계별-로드맵)
   - [Phase 0. 기초 다지기](#phase-0-기초-다지기-34주)
   - [Phase 1. ML을 위한 소프트웨어 엔지니어링](#phase-1-ml을-위한-소프트웨어-엔지니어링-34주)
   - [Phase 2. 컨테이너 & 인프라](#phase-2-컨테이너--인프라-46주)
   - [Phase 3. 데이터 관리 & 데이터 파이프라인](#phase-3-데이터-관리--데이터-파이프라인-34주)
   - [Phase 4. 실험 관리 & 모델 레지스트리](#phase-4-실험-관리--모델-레지스트리-23주)
   - [Phase 5. ML 파이프라인 오케스트레이션](#phase-5-ml-파이프라인-오케스트레이션-34주)
   - [Phase 6. ML을 위한 CI/CD/CT](#phase-6-ml을-위한-cicdct-34주)
   - [Phase 7. 모델 서빙 & 배포 전략](#phase-7-모델-서빙--배포-전략-34주)
   - [Phase 8. 모니터링 & 관측성](#phase-8-모니터링--관측성-34주)
   - [Phase 9. 심화: LLMOps · 거버넌스 · 비용](#phase-9-심화-llmops--거버넌스--비용-지속)
4. [MLOps 성숙도 레벨](#4-mlops-성숙도-레벨)
5. [실습 프로젝트 (캡스톤)](#5-실습-프로젝트-캡스톤)
6. [추천 기술 스택 조합](#6-추천-기술-스택-조합)
7. [학습 자료](#7-학습-자료)
8. [진행 체크리스트](#8-진행-체크리스트)

---

## 1. MLOps란?

MLOps는 **ML + DevOps + Data Engineering**의 교집합으로, ML 모델의 전체 생명주기를 자동화·표준화하는 실천 방법입니다.

| 구분 | 전통적 소프트웨어 (DevOps) | ML 시스템 (MLOps) |
|------|---------------------------|-------------------|
| 변경 요인 | 코드 | 코드 + **데이터** + **모델** |
| 테스트 | 단위/통합 테스트 | + 데이터 검증, 모델 성능 검증 |
| 배포 대상 | 애플리케이션 | 학습 파이프라인 + 추론 서비스 |
| 장애 형태 | 명확한 에러 | **조용한 성능 저하** (데이터 드리프트) |
| 지속적 프로세스 | CI / CD | CI / CD / **CT (Continuous Training)** / **CM (Continuous Monitoring)** |

### ML 생명주기

```mermaid
flowchart LR
    A[문제 정의] --> B[데이터 수집/정제]
    B --> C[피처 엔지니어링]
    C --> D[모델 학습/실험]
    D --> E[평가/검증]
    E --> F[모델 등록]
    F --> G[배포/서빙]
    G --> H[모니터링]
    H -- 드리프트/성능저하 --> B
```

---

## 2. 전체 로드맵 한눈에 보기

```mermaid
flowchart TD
    P0[Phase 0<br/>기초: Python·Linux·Git·SQL·ML] --> P1[Phase 1<br/>ML 소프트웨어 엔지니어링]
    P1 --> P2[Phase 2<br/>Docker·Kubernetes·Cloud·IaC]
    P1 --> P3[Phase 3<br/>데이터 관리·파이프라인]
    P1 --> P4[Phase 4<br/>실험 관리·모델 레지스트리]
    P2 --> P5[Phase 5<br/>파이프라인 오케스트레이션]
    P3 --> P5
    P4 --> P5
    P5 --> P6[Phase 6<br/>CI/CD/CT]
    P6 --> P7[Phase 7<br/>모델 서빙·배포 전략]
    P7 --> P8[Phase 8<br/>모니터링·관측성]
    P8 --> P9[Phase 9<br/>LLMOps·거버넌스·비용 최적화]
```

| Phase | 주제 | 기간 | 핵심 산출물 |
|-------|------|------|-------------|
| 0 | 기초 | 3~4주 | 로컬에서 학습되는 간단한 ML 모델 |
| 1 | ML 소프트웨어 엔지니어링 | 3~4주 | 노트북 → 테스트된 Python 패키지 |
| 2 | 컨테이너 & 인프라 | 4~6주 | Docker 이미지, K8s 배포, Terraform 코드 |
| 3 | 데이터 관리 | 3~4주 | 버전 관리·검증되는 데이터셋 |
| 4 | 실험 관리 | 2~3주 | MLflow 트래킹 서버 + 모델 레지스트리 |
| 5 | 오케스트레이션 | 3~4주 | 자동화된 학습 파이프라인 (DAG) |
| 6 | CI/CD/CT | 3~4주 | PR → 테스트 → 학습 → 배포 자동화 |
| 7 | 모델 서빙 | 3~4주 | REST/gRPC 추론 API, 카나리 배포 |
| 8 | 모니터링 | 3~4주 | 드리프트 감지 대시보드 + 알림 |
| 9 | 심화 | 지속 | LLM 서비스 운영, 거버넌스 체계 |

---

## 3. 단계별 로드맵

### Phase 0. 기초 다지기 (3~4주)

> 이미 익숙한 항목은 건너뛰세요.

**학습 주제**
- **Python**: 가상환경(venv, uv, conda), 타입 힌트, 데코레이터, 제너레이터, `asyncio` 기초
- **Linux & Shell**: 파일 시스템, 권한, 프로세스, `ssh`, `cron`, 환경 변수, Bash 스크립팅
- **Git**: 브랜치 전략(GitHub Flow / Trunk-based), PR, rebase, `.gitignore`
- **SQL**: JOIN, 윈도우 함수, 집계, 인덱스 개념
- **ML 기초**: 지도/비지도 학습, 과적합, 교차 검증, 평가 지표(Accuracy, F1, AUC, RMSE)
- **라이브러리**: NumPy, pandas, scikit-learn, PyTorch (또는 TensorFlow) 기초
- **네트워크 기초**: HTTP, REST, DNS, 포트, 로드밸런서 개념

**실습**
- [ ] 공개 데이터셋(예: Titanic, California Housing)으로 scikit-learn 모델 학습·평가
- [ ] 학습 스크립트를 Git 저장소로 관리

---

### Phase 1. ML을 위한 소프트웨어 엔지니어링 (3~4주)

> 목표: **"노트북에서만 돌아가는 코드"를 "누구나 재현 가능한 코드"로**

**학습 주제**
- **프로젝트 구조화**: `src/` 레이아웃, 모듈 분리 (data / features / train / evaluate / serve)
- **의존성 관리**: `pyproject.toml`, uv / Poetry, 버전 고정(lock 파일)
- **설정 관리**: YAML 설정, Hydra, pydantic-settings, 환경 변수 분리
- **코드 품질**: Ruff(lint/format), mypy(타입 체크), pre-commit 훅
- **테스트**: pytest, fixture, 모킹, 데이터/모델용 테스트 작성법
- **로깅**: `logging` 모듈, 구조화 로그(JSON)
- **재현성**: 랜덤 시드 고정, 결정론적 학습, 환경 기록
- **Makefile / Taskfile**로 공통 명령어 표준화

**실습**
- [ ] Phase 0의 노트북을 패키지 구조로 리팩터링
- [ ] pre-commit + Ruff + mypy 적용
- [ ] 데이터 전처리·피처 함수에 대한 pytest 작성 (커버리지 70% 이상)
- [ ] `make train`, `make test` 한 줄로 실행되게 만들기

**권장 디렉터리 구조**
```
ml-project/
├── pyproject.toml
├── Makefile
├── configs/
│   └── train.yaml
├── src/ml_project/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── pipelines/
│   └── serving/
├── tests/
├── notebooks/        # 탐색용 (프로덕션 코드 X)
└── .pre-commit-config.yaml
```

---

### Phase 2. 컨테이너 & 인프라 (4~6주)

> 목표: **어디서나 동일하게 실행되는 환경 + 코드로 관리되는 인프라**

**2-1. Docker**
- Dockerfile 작성, 레이어 캐싱, 멀티 스테이지 빌드
- 이미지 경량화 (slim 베이스, 불필요 의존성 제거)
- Docker Compose로 로컬 멀티 서비스 구성 (API + DB + MLflow 등)
- GPU 컨테이너 (NVIDIA Container Toolkit)
- 이미지 레지스트리 (Docker Hub, ECR, GCR, Harbor)

**2-2. Kubernetes**
- 핵심 리소스: Pod, Deployment, Service, Ingress, ConfigMap, Secret, PVC
- Job / CronJob (배치 학습·추론)
- HPA (오토스케일링), 리소스 requests/limits
- Helm 차트 작성 및 사용
- 로컬 클러스터: kind, minikube, k3d
- GPU 스케줄링 (node selector, taints/tolerations)

**2-3. 클라우드 (하나 선택해 깊게)**
- AWS: S3, EC2, EKS, ECR, IAM, SageMaker
- GCP: GCS, GKE, Artifact Registry, Vertex AI
- Azure: Blob Storage, AKS, Azure ML

**2-4. IaC (Infrastructure as Code)**
- Terraform 기초: provider, resource, module, state 관리(원격 백엔드)
- 환경 분리 (dev / staging / prod)

**실습**
- [ ] 학습 스크립트를 Docker 이미지로 패키징
- [ ] kind 클러스터에 학습 Job 배포
- [ ] Terraform으로 오브젝트 스토리지 버킷 + K8s 클러스터 생성

---

### Phase 3. 데이터 관리 & 데이터 파이프라인 (3~4주)

> 목표: **"어떤 데이터로 학습했는지" 언제든 추적 가능하게**

**학습 주제**
- **데이터 버전 관리**: DVC, lakeFS — 데이터·모델 파일을 Git처럼 관리
- **데이터 검증**: Great Expectations, Pandera — 스키마·분포·결측치 검사
- **데이터 저장 포맷**: Parquet, Delta Lake, Apache Iceberg
- **데이터 처리**: pandas → Polars / DuckDB → Spark (규모에 따라)
- **피처 스토어**: Feast — 학습/서빙 간 피처 일관성(Training-Serving Skew 방지)
- **데이터 라벨링**: Label Studio
- **데이터 품질 & 리니지** 개념

**실습**
- [ ] DVC로 데이터셋 버전 관리 + 원격 저장소(S3/MinIO) 연결
- [ ] Pandera 또는 Great Expectations로 입력 데이터 검증 단계 추가
- [ ] Feast로 오프라인/온라인 피처 정의 및 조회

---

### Phase 4. 실험 관리 & 모델 레지스트리 (2~3주)

> 목표: **모든 실험이 기록되고, 최고의 모델이 체계적으로 승격되도록**

**학습 주제**
- **실험 트래킹**: MLflow Tracking, Weights & Biases
  - 파라미터, 메트릭, 아티팩트, 코드 버전, 데이터 버전 기록
- **하이퍼파라미터 튜닝**: Optuna, Ray Tune
- **모델 레지스트리**: MLflow Model Registry — 버전, 별칭(alias)/스테이지, 승인 흐름
- **모델 패키징 포맷**: MLflow pyfunc, ONNX, TorchScript
- **모델 카드**: 모델 목적, 학습 데이터, 성능, 한계 문서화

**실습**
- [ ] MLflow 트래킹 서버 구축 (백엔드 DB: PostgreSQL, 아티팩트: S3/MinIO)
- [ ] Optuna로 튜닝하며 모든 trial을 MLflow에 기록
- [ ] 최고 성능 모델을 레지스트리에 등록하고 `champion` 별칭 부여

---

### Phase 5. ML 파이프라인 오케스트레이션 (3~4주)

> 목표: **데이터 수집 → 학습 → 평가 → 등록을 하나의 자동화된 파이프라인으로**

**도구 비교**

| 도구 | 특징 | 추천 상황 |
|------|------|-----------|
| **Apache Airflow** | 업계 표준, 풍부한 생태계 | 데이터 엔지니어링과 함께 운영 |
| **Prefect** | Pythonic, 쉬운 시작 | 빠른 프로토타이핑, 소규모 팀 |
| **Dagster** | 자산(Asset) 중심, 강력한 타이핑 | 데이터 자산·리니지 중시 |
| **Kubeflow Pipelines** | K8s 네이티브 | K8s 기반 대규모 ML 플랫폼 |
| **ZenML / Metaflow** | ML 특화 추상화 | 인프라 교체 가능성이 큰 경우 |
| **Argo Workflows** | K8s 네이티브 범용 워크플로 | GitOps/K8s 중심 조직 |

**학습 주제**
- DAG 설계, 태스크 의존성, 재시도·타임아웃, 멱등성
- 파라미터화된 파이프라인, 스케줄링 vs 이벤트 트리거
- 분산 학습/처리: Ray, Spark
- 캐싱과 증분 실행

**실습**
- [ ] 하나의 오케스트레이터를 선택해 `수집 → 검증 → 전처리 → 학습 → 평가 → 조건부 등록` 파이프라인 구현
- [ ] 평가 지표가 기준치 이상일 때만 모델을 레지스트리에 등록하는 **품질 게이트** 추가

---

### Phase 6. ML을 위한 CI/CD/CT (3~4주)

> 목표: **코드·데이터 변경이 자동으로 테스트·학습·배포까지 이어지도록**

**학습 주제**
- **CI**: GitHub Actions / GitLab CI
  - lint, 타입 체크, 단위 테스트, 데이터 검증 테스트, Docker 빌드
- **ML 특화 CI**: CML(Continuous Machine Learning) — PR에 학습 결과/메트릭 리포트 자동 코멘트
- **CD**: 이미지 빌드 → 레지스트리 푸시 → 배포
- **GitOps**: Argo CD, Flux — Git 상태 = 클러스터 상태
- **CT (Continuous Training)**: 스케줄/데이터 변경/드리프트 감지 시 재학습 트리거
- **ML 테스트 피라미드**
  - 코드 테스트 (단위/통합)
  - 데이터 테스트 (스키마, 분포)
  - 모델 테스트 (성능 기준, 불변성 테스트, 방향성 테스트, 공정성)
  - 인프라 테스트 (서빙 지연시간, 부하 테스트)

**실습**
- [ ] PR 생성 시: lint → test → 소규모 학습 → 메트릭 리포트 코멘트
- [ ] main 머지 시: Docker 빌드 → 레지스트리 푸시 → staging 자동 배포
- [ ] Argo CD로 prod 배포를 GitOps 방식으로 관리

---

### Phase 7. 모델 서빙 & 배포 전략 (3~4주)

> 목표: **안정적이고 확장 가능한 추론 서비스**

**서빙 패턴**
- **온라인(실시간)**: REST / gRPC API
- **배치**: 주기적 대량 추론 (Spark, K8s CronJob)
- **스트리밍**: Kafka 기반 실시간 이벤트 추론
- **엣지/온디바이스**: ONNX Runtime, TensorFlow Lite

**도구**

| 도구 | 용도 |
|------|------|
| FastAPI | 커스텀 추론 API (가장 기본) |
| BentoML | 모델 패키징 + 서빙 프레임워크 |
| KServe / Seldon Core | K8s 네이티브 모델 서빙, 카나리·A/B |
| NVIDIA Triton | 고성능 GPU 추론, 다중 프레임워크 |
| TorchServe | PyTorch 모델 서빙 |
| vLLM / TGI / SGLang | LLM 추론 서빙 |
| Ray Serve | 복합 모델 파이프라인 서빙 |

**배포 전략**
- Blue/Green, **Canary**, **Shadow (Mirror)**, A/B 테스트, Multi-armed bandit
- 롤백 전략 및 모델 버전 고정

**성능 최적화**
- 양자화(INT8/FP16), 프루닝, 지식 증류
- 동적 배칭, 모델 캐싱, 비동기 처리
- 부하 테스트: Locust, k6

**실습**
- [ ] FastAPI로 추론 API 작성 (입력 검증: pydantic, 헬스체크 엔드포인트 포함)
- [ ] BentoML 또는 KServe로 동일 모델 배포 후 비교
- [ ] 카나리 배포 (트래픽 10% → 50% → 100%) 구성
- [ ] Locust로 부하 테스트 후 p95/p99 지연시간 측정

---

### Phase 8. 모니터링 & 관측성 (3~4주)

> 목표: **모델이 "조용히" 망가지는 것을 조기에 발견**

**모니터링 계층**

| 계층 | 지표 예시 | 도구 |
|------|-----------|------|
| 인프라 | CPU/GPU/메모리 사용률, 노드 상태 | Prometheus, Grafana, DCGM Exporter |
| 서비스 | 요청 수, 지연시간(p50/p95/p99), 에러율 | Prometheus, OpenTelemetry |
| 데이터 | 입력 스키마 위반, 결측치, **데이터 드리프트** | Evidently, WhyLabs, NannyML |
| 모델 | 예측 분포, **컨셉 드리프트**, 실제 성능(라벨 도착 후) | Evidently, Arize, NannyML |
| 비즈니스 | 전환율, 매출 영향 등 KPI | BI 도구 |

**학습 주제**
- 드리프트 종류: 데이터(공변량) 드리프트, 라벨 드리프트, 컨셉 드리프트
- 통계 기법: PSI, KS 검정, KL/JS Divergence, Wasserstein 거리
- 라벨 지연 상황에서의 성능 추정
- 로깅 파이프라인: 예측 요청/응답 저장 (추후 재학습 데이터로 활용)
- 알림: Alertmanager, Slack/PagerDuty 연동
- SLO/SLI 정의, 온콜 런북 작성

**실습**
- [ ] Prometheus + Grafana로 추론 API 대시보드 구성
- [ ] Evidently로 일 단위 드리프트 리포트 생성
- [ ] 드리프트 임계치 초과 시 → 알림 + **재학습 파이프라인 자동 트리거** (Phase 5/6과 연결)

---

### Phase 9. 심화: LLMOps · 거버넌스 · 비용 (지속)

**9-1. LLMOps**
- 프롬프트 버전 관리 및 평가 (LLM-as-a-judge, 골든 데이터셋)
- RAG 파이프라인 운영: 임베딩 파이프라인, 벡터 DB(pgvector, Qdrant, Milvus), 인덱스 갱신
- 파인튜닝 운영: LoRA/QLoRA, 학습 데이터 큐레이션
- LLM 관측성: 토큰 사용량, 지연시간, 비용, 트레이스 (Langfuse, Phoenix 등)
- 가드레일: 프롬프트 인젝션 방어, PII 마스킹, 출력 검증
- LLM 게이트웨이: 모델 라우팅, 폴백, 레이트 리밋, 캐싱

**9-2. 거버넌스 & 보안**
- 모델 리니지·감사 추적 (어떤 데이터·코드·파라미터로 만들어졌는가)
- 접근 제어(RBAC), 시크릿 관리(Vault, External Secrets)
- 공급망 보안: 이미지 스캔(Trivy), SBOM, 모델 파일 서명
- 책임 있는 AI: 공정성, 설명 가능성(SHAP), 규제 대응 (개인정보보호법, EU AI Act 등)

**9-3. 비용 최적화 (FinOps for ML)**
- Spot/Preemptible 인스턴스 학습, 체크포인팅
- GPU 활용률 개선 (MIG, 타임 슬라이싱)
- 서빙 오토스케일링 (KEDA, scale-to-zero)
- 비용 가시화 (Kubecost, OpenCost)

**9-4. ML 플랫폼 엔지니어링**
- 셀프 서비스 ML 플랫폼 설계 (템플릿, 골든 패스)
- 내부 개발자 포털 (Backstage)
- 멀티 테넌시, 리소스 쿼터

---

## 4. MLOps 성숙도 레벨

Google의 MLOps 성숙도 모델을 기준으로 현재 위치와 목표를 점검합니다.

| 레벨 | 이름 | 특징 | 이 로드맵의 해당 Phase |
|------|------|------|------------------------|
| **Level 0** | 수동 프로세스 | 노트북 기반, 수동 학습·배포, 모니터링 없음 | Phase 0~1 |
| **Level 1** | ML 파이프라인 자동화 | 학습 파이프라인 자동화, CT 가능, 피처 스토어·메타데이터 관리 | Phase 2~5 |
| **Level 2** | CI/CD 파이프라인 자동화 | 파이프라인 자체의 CI/CD, 자동 테스트·배포, 모니터링 기반 재학습 | Phase 6~8 |

> 💡 모든 조직이 Level 2가 필요한 것은 아닙니다. 모델 수·변경 빈도·비즈니스 임팩트에 맞춰 **필요한 만큼만** 자동화하세요.

---

## 5. 실습 프로젝트 (캡스톤)

단계별로 쌓아 올려 **하나의 엔드투엔드 프로젝트**를 완성하는 것을 권장합니다.

### 🎯 프로젝트 예시: "실시간 이탈(Churn) 예측 서비스"

| 단계 | 추가 기능 | 관련 Phase |
|------|-----------|-----------|
| v0.1 | 노트북에서 모델 학습 | 0 |
| v0.2 | 패키지화 + 테스트 + pre-commit | 1 |
| v0.3 | Docker화 + Docker Compose 로컬 환경 | 2 |
| v0.4 | DVC 데이터 버전 관리 + 데이터 검증 | 3 |
| v0.5 | MLflow 실험 추적 + 모델 레지스트리 | 4 |
| v0.6 | Airflow/Prefect 학습 파이프라인 | 5 |
| v0.7 | GitHub Actions CI/CD + CML 리포트 | 6 |
| v0.8 | FastAPI/KServe 서빙 + 카나리 배포 | 7 |
| v0.9 | Prometheus/Grafana + Evidently 드리프트 감지 | 8 |
| v1.0 | 드리프트 감지 → 자동 재학습 → 자동 배포 (완전 자동 루프) | 5~8 통합 |

### 최종 아키텍처

```mermaid
flowchart LR
    subgraph Data
        DS[(Raw Data<br/>S3/MinIO)] --> DV[DVC + 검증]
        DV --> FS[(Feature Store<br/>Feast)]
    end
    subgraph Training
        ORC[Orchestrator<br/>Airflow/Prefect] --> TR[학습 Job<br/>K8s]
        TR --> ML[MLflow<br/>Tracking]
        ML --> REG[Model Registry]
    end
    subgraph CICD
        GH[GitHub Actions] --> IMG[Container Registry]
        IMG --> ARGO[Argo CD]
    end
    subgraph Serving
        ARGO --> SV[KServe / FastAPI]
        REG --> SV
        FS --> SV
    end
    subgraph Monitoring
        SV --> PROM[Prometheus/Grafana]
        SV --> EV[Evidently<br/>Drift]
    end
    FS --> TR
    EV -- 재학습 트리거 --> ORC
```

### 추가 프로젝트 아이디어
- **LLM RAG 챗봇 운영**: 문서 수집 → 임베딩 파이프라인 → 벡터 DB → LLM 서빙 → 평가·관측성
- **이미지 분류 GPU 서빙**: Triton + 동적 배칭 + 양자화 + GPU 오토스케일링
- **배치 추천 시스템**: 일 단위 Spark 배치 추론 + 피처 스토어 + A/B 테스트

---

## 6. 추천 기술 스택 조합

### 🟢 입문 / 로컬 (무료, 빠른 시작)
```
Python + uv  ·  Docker Compose  ·  DVC  ·  MLflow  ·  Prefect
FastAPI  ·  GitHub Actions  ·  Evidently  ·  Prometheus + Grafana  ·  MinIO
```

### 🟡 오픈소스 프로덕션 (K8s 기반)
```
Kubernetes + Helm  ·  Terraform  ·  DVC/lakeFS  ·  Feast  ·  MLflow
Airflow 또는 Kubeflow Pipelines  ·  KServe  ·  Argo CD  ·  Prometheus + Grafana + Evidently
```

### 🔵 매니지드 클라우드
| 클라우드 | 통합 플랫폼 |
|----------|------------|
| AWS | SageMaker (Pipelines, Model Registry, Endpoints, Model Monitor) |
| GCP | Vertex AI (Pipelines, Model Registry, Endpoints, Model Monitoring) |
| Azure | Azure Machine Learning |
| 기타 | Databricks (MLflow 통합) |

> 💡 **학습 단계에서는 오픈소스로 원리를 익히고**, 실무에서는 팀 규모·예산에 맞게 매니지드 서비스를 조합하는 것이 효율적입니다.

---

## 7. 학습 자료

### 📚 도서
- *Designing Machine Learning Systems* — Chip Huyen (O'Reilly)
- *Machine Learning Engineering* — Andriy Burkov
- *Introducing MLOps* — Mark Treveil 외 (O'Reilly)
- *Practical MLOps* — Noah Gift, Alfredo Deza (O'Reilly)
- *Reliable Machine Learning* — Cathy Chen 외 (O'Reilly)
- *Kubernetes in Action* — Marko Lukša (Manning)

### 🎓 강의 / 코스 (무료 포함)
- **MLOps Zoomcamp** — DataTalks.Club (무료, 실습 중심)
- **Made With ML** — Goku Mohandas (무료, MLOps 엔드투엔드)
- **Full Stack Deep Learning** (무료 강의 아카이브)
- **Machine Learning Engineering for Production (MLOps) Specialization** — DeepLearning.AI

### 📄 필독 문서 / 논문
- *Hidden Technical Debt in Machine Learning Systems* (Sculley et al., NeurIPS 2015)
- *The ML Test Score: A Rubric for ML Production Readiness* (Breck et al., Google)
- Google Cloud — *MLOps: Continuous delivery and automation pipelines in machine learning*
- *Rules of Machine Learning* — Martin Zinkevich (Google)

### 🔗 커뮤니티
- MLOps Community (Slack, 팟캐스트)
- awesome-mlops (GitHub 큐레이션 리스트)
- 각 도구 공식 문서 (MLflow, Kubeflow, KServe, Evidently 등)

---

## 8. 진행 체크리스트

진행 상황을 체크하며 관리하세요.

- [ ] **Phase 0** 기초 다지기
- [ ] **Phase 1** ML 소프트웨어 엔지니어링 — 노트북 → 테스트된 패키지
- [ ] **Phase 2** 컨테이너 & 인프라 — Docker / K8s / Terraform
- [ ] **Phase 3** 데이터 관리 — DVC / 데이터 검증 / 피처 스토어
- [ ] **Phase 4** 실험 관리 — MLflow 트래킹 + 레지스트리
- [ ] **Phase 5** 오케스트레이션 — 자동 학습 파이프라인 + 품질 게이트
- [ ] **Phase 6** CI/CD/CT — PR → 배포 자동화, GitOps
- [ ] **Phase 7** 모델 서빙 — API + 카나리 배포 + 부하 테스트
- [ ] **Phase 8** 모니터링 — 대시보드 + 드리프트 감지 + 자동 재학습
- [ ] **Phase 9** 심화 — LLMOps / 거버넌스 / 비용 최적화
- [ ] **캡스톤 v1.0** 완전 자동화된 ML 루프 완성 🎉

---

## 학습 팁

1. **도구보다 원리가 먼저**: "왜 데이터 버전 관리가 필요한가?"를 이해하면 도구는 바뀌어도 적용할 수 있습니다.
2. **작게 시작해 점진적으로**: 처음부터 Kubeflow를 올리기보다 로컬 Docker Compose로 전체 흐름을 먼저 완성하세요.
3. **하나의 프로젝트를 계속 발전시키기**: 단계마다 새 프로젝트를 만들기보다 캡스톤을 버전업하는 방식이 실전 감각을 키웁니다.
4. **문서화 습관**: 각 Phase를 마칠 때마다 아키텍처 다이어그램과 회고(ADR)를 남기세요.
5. **실패 시나리오 연습**: 일부러 드리프트를 주입하고, 배포를 롤백해보고, 파이프라인을 중간에 실패시켜 보세요.
