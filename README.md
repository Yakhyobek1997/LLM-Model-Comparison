# LLM-Model-Comparison

A reproducible toolkit for comparing selected neural-network parameters across large language models and across layers within each model.

The current analysis targets:

- [Solar-Open-100B](https://huggingface.co/upstage/Solar-Open-100B)
- [GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air)
- [Phi-3.5-MoE-instruct](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct)

The project downloads only the checkpoint shards containing the requested tensors. It does not materialize the complete 40–100B models in memory.

## Features

- Cross-model comparisons at matching or mixed layer indices
- Within-model comparisons across multiple layers
- Seven similarity, distance, and distribution metrics
- Raw and permutation-invariant sorted-quantile alignment modes
- Pinned Hugging Face checkpoint revisions for reproducibility
- Selective Safetensors loading to reduce memory and download requirements
- PNG comparison dashboards and machine-readable JSON reports
- Report regeneration without downloading model checkpoints again
- A separate GPT-2 LayerNorm initialization control study

## Parameters analyzed

The following tensors can be selected:

| CLI name | Tensor suffix | Description |
| --- | --- | --- |
| `input_layernorm` | `input_layernorm.weight` | LayerNorm before self-attention |
| `post_attention_layernorm` | `post_attention_layernorm.weight` | LayerNorm after the attention block |
| `k_proj` | `self_attn.k_proj.weight` | Key-projection weights |
| `v_proj` | `self_attn.v_proj.weight` | Value-projection weights |

By default, all four parameters are analyzed at layers `10`, `20`, and `30`.

## Metrics

| Metric | Definition | Interpretation |
| --- | --- | --- |
| `cosine` | `dot(a, b) / (norm(a) * norm(b))` | Higher values indicate more similar vector directions |
| `centered_cosine` | `cosine(a - mean(a), b - mean(b))` | Removes the common offset before comparing directions |
| `pearson` | `mean(zscore(a) * zscore(b))` | Higher values indicate a stronger linear pattern match |
| `mean_abs_diff` | `mean(abs(a - b))` | Lower values indicate smaller element-wise differences |
| `normalized_l2` | `2 * norm(a - b) / (norm(a) + norm(b))` | Lower values indicate a smaller symmetric L2 distance |
| `cv_diff` | `abs(CV(a) - CV(b))` | Lower values indicate more similar relative dispersion |
| `p99_abs_diff` | `abs(p99(abs(a)) - p99(abs(b)))` | Lower values indicate more similar distribution tails |

Each raw metric is also converted to a monotonic similarity score from `0` to `100`, where a higher score always means more similar. Raw values remain in the JSON reports.

## Alignment modes

The default alignment mode is `sorted_quantile`.

| Mode | Behavior | Recommended use |
| --- | --- | --- |
| `sorted_quantile` | Flattens and sorts each selected tensor before comparison | Distribution-level, permutation-invariant comparison |
| `raw` | Preserves the original flattened coordinate order | Comparison where exact neuron or coordinate identity is meaningful |

Sorted-quantile alignment removes arbitrary index ordering, but it also discards coordinate identity. Choose the mode according to the claim being tested.

## Requirements

- Python 3.10 or newer
- Internet access for the initial Hugging Face downloads
- Enough disk space for the required checkpoint shards
- CPU execution or an optional CUDA-compatible GPU

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The dependency set includes PyTorch, Transformers, Accelerate, Safetensors, NumPy, and Matplotlib.

## Quick start

Run the complete analysis with the defaults:

```bash
python analyze_model_parameters.py
```

Default configuration:

```text
layers:       10 20 30
mixed layers: Solar 10, GLM 20, Phi 30
parameters:   input_layernorm post_attention_layernorm k_proj v_proj
metrics:      cosine centered_cosine pearson mean_abs_diff normalized_l2 cv_diff p99_abs_diff
alignment:    sorted_quantile
device:       auto
dtype:        float32
output:       outputs/
```

The model checkpoints are pinned to explicit revisions in `parameter_analysis/analysis_settings.py`.

## Usage examples

Use specific layers:

```bash
python analyze_model_parameters.py --layers 5 10 15
```

Use different layers for the mixed comparison. The order is always Solar, GLM, Phi:

```bash
python analyze_model_parameters.py --mixed-layers 10 20 30
```

Run only selected metrics and parameters:

```bash
python analyze_model_parameters.py \
  --metrics cosine centered_cosine normalized_l2 \
  --parameters input_layernorm k_proj
```

Use raw coordinate alignment:

```bash
python analyze_model_parameters.py --alignment raw
```

Choose the execution device and calculation dtype:

```bash
python analyze_model_parameters.py --device cuda:0 --dtype float16
python analyze_model_parameters.py --device cpu --dtype float32
```

Change the destination, image resolution, or log verbosity:

```bash
python analyze_model_parameters.py \
  --output-dir outputs \
  --dpi 240 \
  --log-level DEBUG
```

Display every available option:

```bash
python analyze_model_parameters.py --help
```

## Rebuilding reports

Existing JSON results can be used to regenerate PNG dashboards without downloading or loading model weights:

```bash
python rebuild_analysis_reports.py --dpi 240
```

Use separate source and destination directories when needed:

```bash
python rebuild_analysis_reports.py \
  --source-dir outputs \
  --output-dir rebuilt_outputs \
  --dpi 300
```

The rebuild command accepts report schemas `3`, `4`, and `5`. Newly generated reports use schema `5`.

## LayerNorm initialization control study

The repository includes a small GPT-2-style control experiment that compares one-initialized and randomly initialized LayerNorm weights after training:

```bash
python run_layernorm_initialization_study.py
```

A shorter example run:

```bash
python run_layernorm_initialization_study.py \
  --steps 50 \
  --batch-size 8 \
  --sequence-length 64 \
  --device auto
```

The study writes its JSON and PNG results to `outputs/layernorm_initialization_study/` and its execution log to `outputs/logs/layernorm_initialization_study.log`.

## Output structure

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

Metric directory names:

| Metric | Output directory |
| --- | --- |
| `cosine` | `cosine_similarity/` |
| `centered_cosine` | `centered_cosine_similarity/` |
| `pearson` | `pearson_correlation/` |
| `mean_abs_diff` | `mean_absolute_difference/` |
| `normalized_l2` | `normalized_l2_distance/` |
| `cv_diff` | `coefficient_of_variation_difference/` |
| `p99_abs_diff` | `p99_absolute_difference/` |

Execution logs are intentionally excluded from Git by `.gitignore`. JSON and PNG result files are not ignored and can be committed.

## JSON report contents

Schema v5 reports include:

- comparison type and selected metric
- metric definition and direction
- alignment method
- pinned model revisions
- selected models, layers, and parameters
- raw pairwise matrices
- normalized `0–100` similarity-score matrices
- closest and farthest pair summaries
- data origin and report generation mode

## Example dashboards

Cross-model cosine comparison at layer 20:

![Cross-model cosine comparison](./outputs/cross_model_comparison/cosine_similarity/same_layer_20.png)

Solar layer comparison:

![Solar within-model cosine comparison](./outputs/within_model_comparison/cosine_similarity/solar_layers_10_20_30.png)

## Project structure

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

## Testing

Run the unit tests:

```bash
python -m unittest discover -s tests -v
```

## Interpretation cautions

- A high cosine score alone does not establish model lineage, copying, or shared training data.
- LayerNorm weights can naturally produce high raw cosine values because of their initialization and learned scale patterns.
- Conclusions should be supported by multiple parameters, metrics, and layer selections.
- `sorted_quantile` compares ordered empirical distributions, while `raw` compares coordinates directly.
- Model architecture, tensor shape, initialization, training procedure, and checkpoint revision must be considered together.
- These reports are technical comparisons, not legal or policy determinations.