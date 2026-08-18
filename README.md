# Solar vs GLM vs Phi 파라미터 비교

이 프로젝트는 다음 세 언어 모델의 내부 파라미터를 여러 통계 지표로 비교합니다.

- [Solar-Open-100B](https://huggingface.co/upstage/Solar-Open-100B)
- [GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air)
- [Phi-3.5-MoE-instruct](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct)

핵심 질문은 **LayerNorm 파라미터의 높은 cosine 유사도만으로 두 모델의 파생 관계를 판단할 수 있는가?**입니다.

## 핵심 결론

LayerNorm 또는 RMSNorm의 weight는 보통 1에 가까운 값으로 초기화되고 학습 후에도 좁은 분포를 유지합니다. 따라서 서로 독립적인 모델에서도 일반 cosine 유사도가 매우 높게 나올 수 있습니다.

이번 비교에서는 다음 결과를 확인했습니다.

- 서로 다른 모델의 LayerNorm weight는 일반 cosine에서 높은 유사도를 보였습니다.
- 평균을 제거한 centered cosine과 Pearson 상관계수에서는 모델 간 유사도가 대부분 0에 가까워졌습니다.
- 절대 차이와 분포 지표에서도 Solar가 GLM에 일관되게 더 가깝다는 패턴은 나타나지 않았습니다.
- `k_proj`, `v_proj`에서도 파생 관계를 뒷받침하는 일관된 패턴을 찾지 못했습니다.

따라서 **LayerNorm weight의 cosine 유사도 하나만으로 모델의 복제 또는 파생 관계를 주장하기는 어렵습니다.** 여러 파라미터와 거리 지표를 함께 검토해야 합니다.

## 비교 대상

각 모델의 10, 20, 30번 레이어에서 다음 파라미터를 비교합니다.

- `input_layernorm`
- `post_attention_layernorm`
- `k_proj`
- `v_proj`

비교는 두 가지 방식으로 진행합니다.

1. 같은 모델 내부의 서로 다른 레이어 비교
2. 서로 다른 모델의 같은 레이어 비교

## 사용 지표

| 지표 | 의미 | 해석 |
| --- | --- | --- |
| `cosine` | 벡터 방향의 유사도 | 1에 가까울수록 유사 |
| `centered_cosine` | 평균을 제거한 cosine 유사도 | 공통 오프셋의 영향을 줄임 |
| `pearson` | 평균 제거 후 패턴의 상관관계 | 1에 가까울수록 같은 패턴 |
| `mean_abs_diff` | 원소별 절대 차이의 평균 | 0에 가까울수록 유사 |
| `normalized_l2` | 두 벡터 norm의 평균으로 정규화한 대칭 L2 거리 | 0에 가까울수록 유사 |
| `cv_diff` | 변동계수의 차이 | 분포의 상대적 산포를 비교 |
| `p99_abs_diff` | 절대값 분포의 99퍼센타일 차이 | 큰 값과 tail 스케일을 비교 |

## 주요 결과

### 1. 같은 모델 내부 비교

Solar, GLM, Phi 모두 10, 20, 30번 레이어의 LayerNorm weight 사이에서 높은 일반 cosine 유사도를 보였습니다. 즉, 같은 모델의 레이어가 서로 다르더라도 LayerNorm weight의 방향은 비슷할 수 있습니다.

![Solar 내부 cosine 비교](./outputs/within_model/cosine/within_solar_cosine_layers_10_20_30.png)

![GLM 내부 cosine 비교](./outputs/within_model/cosine/within_glm_cosine_layers_10_20_30.png)

![Phi 내부 cosine 비교](./outputs/within_model/cosine/within_phi_cosine_layers_10_20_30.png)

### 2. 서로 다른 모델 비교

세 모델의 같은 레이어를 비교해도 LayerNorm weight의 일반 cosine 유사도는 높게 나타났습니다.

![20번 레이어 모델 간 cosine 비교](./outputs/between_models/cosine/between_models_cosine_layer_20.png)

그러나 이 결과만으로 모델의 파생 관계를 판단할 수는 없습니다. LayerNorm 계열 파라미터가 공통적으로 1 근처에서 시작하고 낮은 분산을 유지하기 때문에 높은 값이 발생할 수 있기 때문입니다.

### 3. 평균 제거 후 비교

centered cosine은 각 벡터의 평균을 뺀 뒤 방향을 비교합니다. 이 방법을 적용하면 일반 cosine에서 보였던 높은 모델 간 유사도가 대부분 크게 낮아집니다.

![20번 레이어 모델 간 centered cosine 비교](./outputs/between_models/centered_cosine/between_models_centered_cosine_layer_20.png)

이는 일반 cosine의 높은 값이 실제 원소별 패턴보다 공통 평균과 초기화 특성의 영향을 크게 받았음을 보여줍니다. Pearson 상관계수에서도 비슷한 경향이 나타났습니다.

### 4. 거리와 분포 비교

`mean_abs_diff`, `p99_abs_diff`, `cv_diff`를 함께 확인했지만 Solar와 GLM만 특별히 가깝다는 일관된 결과는 나타나지 않았습니다. 일부 파라미터에서는 Phi와 GLM 또는 Solar와 Phi가 더 가깝게 측정되었습니다.

기존의 방향성 있는 `rel_l2(a, b) = ||a-b|| / ||a||` 값을 대칭 행렬로 복사하던 구현은 제거했습니다. 새 `normalized_l2`는 다음 대칭 공식을 사용합니다.

```text
normalized_l2(a, b) = 2 × ||a-b|| / (||a|| + ||b||)
```

이 변경은 기존 값만으로 정확히 역산할 수 없으므로, 잘못 해석될 수 있는 이전 `rel_l2` 결과는 제거했습니다. `normalized_l2` 결과는 모델 파라미터 비교를 다시 실행할 때 생성됩니다.

## GPT-2 보조 실험

`run_gpt2_initialization_experiment.py`는 서로 다른 seed와 입력 데이터로 작은 GPT-2 모델을 학습하는 실험입니다.

- LayerNorm weight를 모두 1로 초기화하면 독립적으로 학습한 모델 사이에서도 cosine 유사도가 매우 높게 유지됩니다.
- LayerNorm weight를 무작위로 초기화하면 모델 사이의 cosine 유사도는 0에 가까워집니다.

이 실험은 높은 LayerNorm cosine 유사도가 모델의 파생 관계보다 **공통 초기화 방식**을 반영할 수 있음을 보여줍니다.

## 실행 방법

필요한 Python 패키지는 다음과 같습니다.

```bash
python -m pip install -r requirements.txt
```

세 모델의 파라미터 비교:

```bash
python compare_models.py
```

GPT-2 보조 실험:

```bash
python run_gpt2_initialization_experiment.py
```

> [!WARNING]
> `compare_models.py`는 매우 큰 모델을 다운로드합니다. 실행하려면 충분한 저장 공간과 시스템 메모리가 필요하며, GPU 사용 시 충분한 GPU 메모리도 필요합니다. 환경에 따라 전체 모델을 동시에 로드하지 못할 수 있습니다.

메모리 사용량을 줄이기 위해 세 모델을 동시에 유지하지 않습니다. 각 모델을 하나씩 로드하고 필요한 레이어의 파라미터만 CPU에 복사한 뒤 전체 모델을 메모리에서 해제합니다.

기본 설정을 변경하려면 CLI 옵션을 사용할 수 있습니다.

```bash
python compare_models.py --layers 10 20 30 --device auto --log-level INFO
```

전체 옵션:

```bash
python compare_models.py --help
```

이미 계산된 JSON 값으로 그래프와 보고서만 다시 생성할 수도 있습니다. 이 명령은 대형 언어 모델을 로드하지 않습니다.

```bash
python regenerate_reports.py --dpi 240
```

## 코드 구조

```text
compare_models.py          # CLI 진입점과 로그 설정
regenerate_reports.py      # 기존 JSON으로 그래프와 보고서 재생성
run_gpt2_initialization_experiment.py
                           # LayerNorm 초기화 보조 실험
requirements.txt           # 실행 의존성
model_analysis/
├── config.py              # 모델 ID와 실행 설정
├── logging_utils.py       # 공통 로그 설정
├── models.py              # 모델 로드와 파라미터 접근
├── metrics.py             # 비교 지표
├── comparison.py          # 비교 행렬 계산
├── reporting.py           # PNG와 JSON 저장
├── runtime.py             # device와 dtype 처리
└── runner.py              # 전체 분석 실행 순서
tests/
└── test_analysis.py       # 메트릭과 JSON 보고서 테스트
assets/
├── diagrams/              # 구조와 설명용 이미지
└── reference_results/     # 추가 모델의 참고 실험 결과
```

## 결과 파일

실행 결과는 `outputs` 디렉터리에 PNG와 JSON 형식으로 저장됩니다. 실행 로그는 `outputs/logs/model_comparison.log`에 기록됩니다.

```text
outputs/
├── between_models/ # 서로 다른 모델 간 비교
├── within_model/  # 같은 모델의 레이어 간 비교
└── logs/          # 실행 로그
```

각 지표는 별도 하위 디렉터리에 저장됩니다. PNG는 고해상도 시각화이며 JSON schema v3는 행렬, 메트릭 공식, 데이터 출처, 생성 방식, 가장 가까운 조합과 가장 먼 조합의 요약을 포함합니다.

파일 이름은 비교 종류, 모델, 지표와 레이어를 바로 확인할 수 있도록 구성됩니다.

- `between_models_cosine_layer_20.png`
- `between_models_cosine_mixed_layers_solar_10_glm_20_phi_30.png`
- `within_solar_cosine_layers_10_20_30.png`

## 테스트

대형 모델을 다운로드하지 않고 핵심 로직을 확인할 수 있습니다.

```bash
python -m unittest discover -s tests -v
```

## 해석 시 주의사항

- 높은 유사도는 모델의 파생 관계를 직접 증명하지 않습니다.
- 한 가지 지표나 한 종류의 파라미터만으로 결론을 내리면 안 됩니다.
- 모델 구조, 초기화, 학습 방식과 파라미터 분포를 함께 고려해야 합니다.
- 이 저장소의 결과는 통계적 비교이며 모델 계보에 대한 법적·결정적 판정이 아닙니다.
