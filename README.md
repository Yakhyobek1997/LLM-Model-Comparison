# LLM-Model-Comparison

대규모 언어 모델 간의 파라미터와 각 모델 내부의 레이어별 파라미터를 재현 가능한 방식으로 비교하는 분석 도구입니다.

현재 다음 모델을 비교합니다.

- [Solar-Open-100B](https://huggingface.co/upstage/Solar-Open-100B)
- [GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air)
- [Phi-3.5-MoE-instruct](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct)

분석에 필요한 텐서가 포함된 체크포인트 샤드만 선택적으로 다운로드합니다. 따라서 40~100B 규모의 전체 모델을 메모리에 로드하지 않습니다.

## 주요 기능

- 동일한 레이어 또는 서로 다른 레이어를 사용한 모델 간 비교
- 한 모델 내부의 여러 레이어 간 비교
- 유사도, 거리, 분포를 측정하는 7가지 지표
- 원본 좌표 정렬과 순열 불변 정렬 분위수 방식 지원
- 재현성을 위한 Hugging Face 체크포인트 리비전 고정
- 메모리 및 다운로드 사용량을 줄이는 선택적 Safetensors 로딩
- PNG 비교 대시보드와 기계 판독 가능한 JSON 보고서 생성
- 모델을 다시 다운로드하지 않고 기존 JSON에서 보고서 재생성
- 별도의 GPT-2 LayerNorm 초기화 대조 실험 제공

## 분석 대상 파라미터

다음 텐서를 선택하여 분석할 수 있습니다.

| CLI 이름 | 텐서 접미사 | 설명 |
| --- | --- | --- |
| `input_layernorm` | `input_layernorm.weight` | Self-attention 이전의 LayerNorm |
| `post_attention_layernorm` | `post_attention_layernorm.weight` | Attention 블록 이후의 LayerNorm |
| `k_proj` | `self_attn.k_proj.weight` | Key projection 가중치 |
| `v_proj` | `self_attn.v_proj.weight` | Value projection 가중치 |

기본 설정에서는 레이어 `10`, `20`, `30`의 네 파라미터를 모두 분석합니다.

## 분석 지표

| 지표 | 정의 | 해석 |
| --- | --- | --- |
| `cosine` | `dot(a, b) / (norm(a) * norm(b))` | 값이 높을수록 벡터 방향이 유사함 |
| `centered_cosine` | `cosine(a - mean(a), b - mean(b))` | 공통 오프셋을 제거한 뒤 방향을 비교함 |
| `pearson` | `mean(zscore(a) * zscore(b))` | 값이 높을수록 선형 패턴이 유사함 |
| `mean_abs_diff` | `mean(abs(a - b))` | 값이 낮을수록 원소별 차이가 작음 |
| `normalized_l2` | `2 * norm(a - b) / (norm(a) + norm(b))` | 값이 낮을수록 대칭 정규화 L2 거리가 작음 |
| `cv_diff` | `abs(CV(a) - CV(b))` | 값이 낮을수록 상대적 산포가 유사함 |
| `p99_abs_diff` | `abs(p99(abs(a)) - p99(abs(b)))` | 값이 낮을수록 분포의 꼬리 부분이 유사함 |

각 원시 지표는 `0~100` 범위의 단조 유사도 점수로도 변환됩니다. 이 점수는 항상 높을수록 더 유사하다는 의미이며, 원시 값도 JSON 보고서에 그대로 저장됩니다.

## 정렬 방식

기본 정렬 방식은 `sorted_quantile`입니다.

| 방식 | 동작 | 권장 용도 |
| --- | --- | --- |
| `sorted_quantile` | 선택한 텐서를 평탄화하고 정렬한 뒤 비교 | 인덱스 순서에 영향을 받지 않는 분포 수준 비교 |
| `raw` | 평탄화된 원본 좌표 순서를 유지 | 정확한 뉴런 또는 좌표의 대응 관계가 의미 있는 비교 |

`sorted_quantile`은 임의적인 인덱스 순서의 영향을 제거하지만 좌표의 원래 정체성도 제거합니다. 검증하려는 가설에 맞는 방식을 선택해야 합니다.

## 요구 사항

- Python 3.10 이상
- 최초 Hugging Face 파일 다운로드를 위한 인터넷 연결
- 필요한 체크포인트 샤드를 저장할 충분한 디스크 공간
- CPU 또는 선택적으로 CUDA를 지원하는 GPU

의존성을 설치합니다.

```bash
python -m pip install -r requirements.txt
```

주요 의존성은 PyTorch, Transformers, Accelerate, Safetensors, NumPy, Matplotlib입니다.

## 빠른 시작

기본 설정으로 전체 분석을 실행합니다.

```bash
python analyze_model_parameters.py
```

기본 설정은 다음과 같습니다.

```text
레이어:        10 20 30
혼합 레이어:   Solar 10, GLM 20, Phi 30
파라미터:      input_layernorm post_attention_layernorm k_proj v_proj
지표:          cosine centered_cosine pearson mean_abs_diff normalized_l2 cv_diff p99_abs_diff
정렬 방식:     sorted_quantile
장치:          auto
데이터 타입:   float32
출력 경로:     outputs/
```

모델 체크포인트 리비전은 `parameter_analysis/analysis_settings.py`에 명시적으로 고정되어 있습니다.

## 실행 예시

특정 레이어만 사용합니다.

```bash
python analyze_model_parameters.py --layers 5 10 15
```

혼합 비교에 서로 다른 레이어를 사용합니다. 입력 순서는 항상 Solar, GLM, Phi입니다.

```bash
python analyze_model_parameters.py --mixed-layers 10 20 30
```

일부 지표와 파라미터만 분석합니다.

```bash
python analyze_model_parameters.py --metrics cosine centered_cosine normalized_l2 --parameters input_layernorm k_proj
```

원본 좌표 정렬을 사용합니다.

```bash
python analyze_model_parameters.py --alignment raw
```

실행 장치와 계산 데이터 타입을 지정합니다.

```bash
python analyze_model_parameters.py --device cuda:0 --dtype float16
python analyze_model_parameters.py --device cpu --dtype float32
```

출력 경로, 이미지 해상도 또는 로그 수준을 변경합니다.

```bash
python analyze_model_parameters.py --output-dir outputs --dpi 240 --log-level DEBUG
```

사용 가능한 모든 옵션을 확인합니다.

```bash
python analyze_model_parameters.py --help
```

## 보고서 재생성

기존 JSON 결과를 이용하면 모델 가중치를 다시 다운로드하거나 로드하지 않고 PNG 대시보드를 재생성할 수 있습니다.

```bash
python rebuild_analysis_reports.py --dpi 240
```

필요하면 입력 경로와 출력 경로를 별도로 지정할 수 있습니다.

```bash
python rebuild_analysis_reports.py --source-dir outputs --output-dir rebuilt_outputs --dpi 300
```

재생성 명령은 보고서 스키마 `3`, `4`, `5`를 읽을 수 있습니다. 새로 생성되는 보고서는 스키마 `5`를 사용합니다.

## LayerNorm 초기화 대조 실험

저장소에는 1로 초기화한 LayerNorm과 무작위로 초기화한 LayerNorm을 학습 후 비교하는 소규모 GPT-2 스타일 대조 실험이 포함되어 있습니다.

```bash
python run_layernorm_initialization_study.py
```

더 짧은 설정으로 실행하는 예시입니다.

```bash
python run_layernorm_initialization_study.py --steps 50 --batch-size 8 --sequence-length 64 --device auto
```

실험의 JSON과 PNG 결과는 `outputs/layernorm_initialization_study/`에 저장되며, 실행 로그는 `outputs/logs/layernorm_initialization_study.log`에 저장됩니다.

## 출력 구조

```text
outputs/
├── cross_model_comparison/
│   ├── cosine_similarity/
│   │   ├── same_layer_10.json
│   │   ├── same_layer_10.png
│   │   ├── same_layer_20.json
│   │   ├── same_layer_20.png
│   │   ├── same_layer_30.json
│   │   ├── same_layer_30.png
│   │   ├── mixed_layers_solar_10_glm_20_phi_30.json
│   │   └── mixed_layers_solar_10_glm_20_phi_30.png
│   └── ...
├── within_model_comparison/
│   ├── cosine_similarity/
│   │   ├── solar_layers_10_20_30.json
│   │   ├── solar_layers_10_20_30.png
│   │   ├── glm_layers_10_20_30.json
│   │   ├── glm_layers_10_20_30.png
│   │   ├── phi_layers_10_20_30.json
│   │   └── phi_layers_10_20_30.png
│   └── ...
├── layernorm_initialization_study/
│   ├── layernorm_initialization_study.json
│   └── layernorm_initialization_study.png
└── logs/
    ├── parameter_analysis.log
    ├── report_rebuild.log
    └── layernorm_initialization_study.log
```

지표별 출력 디렉터리 이름은 다음과 같습니다.

| 지표 | 출력 디렉터리 |
| --- | --- |
| `cosine` | `cosine_similarity/` |
| `centered_cosine` | `centered_cosine_similarity/` |
| `pearson` | `pearson_correlation/` |
| `mean_abs_diff` | `mean_absolute_difference/` |
| `normalized_l2` | `normalized_l2_distance/` |
| `cv_diff` | `coefficient_of_variation_difference/` |
| `p99_abs_diff` | `p99_absolute_difference/` |

실행 로그는 `.gitignore`에 의해 Git에서 제외됩니다. JSON과 PNG 결과 파일은 제외되지 않으므로 저장소에 커밋할 수 있습니다.

## JSON 보고서 구성

스키마 v5 보고서에는 다음 정보가 포함됩니다.

- 비교 유형과 선택한 지표
- 지표 정의와 값의 방향성
- 파라미터 정렬 방식
- 고정된 모델 체크포인트 리비전
- 선택한 모델, 레이어 및 파라미터
- 원시 쌍별 비교 행렬
- 정규화된 `0~100` 유사도 점수 행렬
- 가장 가까운 조합과 가장 먼 조합의 요약
- 데이터 출처와 보고서 생성 방식

## 대시보드 예시

20번 레이어의 모델 간 cosine 비교입니다.

![모델 간 cosine 비교](./outputs/cross_model_comparison/cosine_similarity/same_layer_20.png)

Solar 모델 내부의 레이어 간 비교입니다.

![Solar 모델 내부 cosine 비교](./outputs/within_model_comparison/cosine_similarity/solar_layers_10_20_30.png)

## 프로젝트 구조

```text
LLM-Model-Comparison/
├── analyze_model_parameters.py
├── rebuild_analysis_reports.py
├── run_layernorm_initialization_study.py
├── requirements.txt
├── parameter_analysis/
│   ├── analysis_settings.py
│   ├── analysis_workflow.py
│   ├── comparison_matrices.py
│   ├── log_configuration.py
│   ├── metric_definitions.py
│   ├── parameter_extraction.py
│   ├── report_generation.py
│   └── runtime_options.py
├── tests/
│   └── test_parameter_analysis.py
├── assets/
└── outputs/
```

## 테스트

단위 테스트를 실행합니다.

```bash
python -m unittest discover -s tests -v
```

## 결과 해석 시 주의 사항

- 높은 cosine 점수만으로 모델의 계보, 복제 또는 공통 학습 데이터를 입증할 수 없습니다.
- LayerNorm 가중치는 초기화 및 학습된 스케일 특성 때문에 일반 cosine 값이 자연스럽게 높게 나타날 수 있습니다.
- 결론은 여러 파라미터, 지표 및 레이어 선택을 함께 검토하여 뒷받침해야 합니다.
- `sorted_quantile`은 정렬된 경험적 분포를 비교하고, `raw`는 원본 좌표를 직접 비교합니다.
- 모델 구조, 텐서 크기, 초기화, 학습 절차 및 체크포인트 리비전을 함께 고려해야 합니다.
- 이 보고서는 기술적 비교 결과이며 법적 또는 정책적 판단이 아닙니다.