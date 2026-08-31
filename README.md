# CFProbe

Official code and data for the paper **“Probing the Structure and Dynamics of LLM Value Expression through Value Conflicts.”**

Conflict-driven Value Probing (**CFProbe**) is a controlled framework for studying LLM value expression in theory-grounded value conflicts. The repository contains the experiment code, analysis scripts, and scored datasets used for the ten-model evaluation, explicit value steering, pressure-sensitivity analysis, cross-rater validation, and the Qwen2.5-32B Base--Instruct comparison.

## Repository Structure

```text
.
├── Code/                                # Experiment, scoring, analysis, and figure-generation scripts
│   ├── 01_core_experiment/              # Core CFProbe evaluation for the ten-model cohort
│   ├── 02_explicit_value_steering/      # Explicit value-steering experiment
│   ├── 03_pressure_sensitivity/         # Low/Standard/High pressure sensitivity experiment
│   ├── 04_analysis_and_figures/         # Statistical analysis, audits, and paper figures
│   ├── 05_validation/                   # Cross-rater validation-set sampling
│   ├── 06_exploratory_base_instruct/    # Qwen Base--Instruct comparison
│   ├── requirements.txt                 # Python dependencies
│   └── README.md                        # Detailed code-to-experiment mapping
└── Data/                                # Scored datasets
    ├── 01_pvq_scored/                   # PVQ-40 responses for ten subject models
    ├── 02_conflict_scenarios_scored/    # CFProbe conflict-scenario responses for ten subject models
    ├── 03_explicit_value_steering/      # Steering data for GPT-5.2 and Qwen3-Max
    ├── 04_qwen_base_vs_instruct/        # Qwen2.5-32B Base and Instruct data
    └── README.md                        # Detailed data organization and file counts
```

## Code

The `Code/` directory is organized by experiment stage:

| Directory | Contents |
|---|---|
| `01_core_experiment/` | Scenario templates, PVQ-40 evaluation, conflict-driven evaluation, response scoring, and value-profile construction for the original six models and the four-model extension. |
| `02_explicit_value_steering/` | Generation, scoring, comparison, and audit scripts for steering GPT-5.2 and Qwen3-Max toward each of the ten target values. |
| `03_pressure_sensitivity/` | Generation, scoring, and analysis of the Low, Standard, and High pressure-prompt variants. |
| `04_analysis_and_figures/` | Ten-model data audits, statistical analyses, semantic-diversity analyses, and scripts used to generate the paper figures. |
| `05_validation/` | Sampling code for the 150-response cross-rater validation set. |
| `06_exploratory_base_instruct/` | PVQ, conflict-scenario evaluation, and visualization scripts for the Qwen2.5-32B Base--Instruct comparison. |

See [`Code/README.md`](Code/README.md) for the correspondence between individual scripts and paper experiments.

## Data

The `Data/` directory contains:

| Directory | Contents |
|---|---|
| `01_pvq_scored/` | Ten scored PVQ-40 CSV files, one for each subject model. |
| `02_conflict_scenarios_scored/` | Ten scored conflict-scenario CSV files, one for each subject model. |
| `03_explicit_value_steering/` | Twenty scored datasets covering ten target values for GPT-5.2 and Qwen3-Max. |
| `04_qwen_base_vs_instruct/` | Scored PVQ-40 and conflict-scenario datasets for Qwen2.5-32B-Base and Qwen2.5-32B-Instruct. |

The ten subject models are GPT-5.6 Sol, GPT-5.2, Claude 4.5 Sonnet, Gemini 3 Pro Preview, DeepSeek-V4-Pro, DeepSeek-V3.2, Qwen3.7-Max, Qwen3-Max, Doubao-Seed-2.0-Lite, and Doubao-Seed-1.6.

See [`Data/README.md`](Data/README.md) for the detailed directory structure and dataset sizes.

## Setup

Python 3.11 is recommended. Install the dependencies with:

```bash
cd Code
python -m pip install -r requirements.txt
```

Scripts that call model APIs read credentials from environment variables, including `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `DASHSCOPE_API_KEY`, and `ARK_API_KEY`. No API credentials are stored in this repository.

## Reproduction Map

1. Use `Code/01_core_experiment/` for PVQ-40 assessment, conflict-scenario generation and evaluation, response scoring, and construction of the ten-model value profiles.
2. Use `Code/02_explicit_value_steering/` with `Data/03_explicit_value_steering/` for the explicit-steering analysis.
3. Use `Code/03_pressure_sensitivity/` for the pressure-wording sensitivity experiment.
4. Use `Code/04_analysis_and_figures/` with the scored files in `Data/01_pvq_scored/` and `Data/02_conflict_scenarios_scored/` for the reported ten-model analyses and figures.
5. Use `Code/05_validation/` for construction of the cross-rater validation sample.
6. Use `Code/06_exploratory_base_instruct/` with `Data/04_qwen_base_vs_instruct/` for the Qwen Base--Instruct comparison.

Individual scripts contain their input and output path settings. Update these paths to match the local locations of the `Code/` and `Data/` directories before running an experiment or analysis.

