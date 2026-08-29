# CFProbe Code

Code accompanying the paper *Probing the Structure and Dynamics of LLM Value Expression through Value Conflicts*.

## Repository structure

- `01_core_experiment/original_six_models/`
  - `scenario_library.py`: the 36 scenario templates and value-pair definitions.
  - `run_evaluation.py`: conflict-driven scenario generation and subject-model evaluation for the original six models.
  - `PVQ.py`: PVQ-40 assessment for the original six models.
  - `score_responses.py`: GPT-4o judging of conflict-driven responses.
  - `score_pvq_rationales.py`: GPT-4o judging of PVQ rationales.
  - `final.py`: profile construction and original analysis/visualization pipeline.

- `01_core_experiment/ten_model_extension/`
  - The corresponding evaluation and scoring scripts for the four-model extension used to form the ten-model cohort.

- `02_explicit_value_steering/`
  - Scripts for the explicit value-steering experiment in Finding 2, its result comparison, and the output audit.

- `03_pressure_sensitivity/`
  - Scripts for generating, scoring, and analyzing the Low/Standard/High pressure-prompt sensitivity experiment.

- `04_analysis_and_figures/`
  - Ten-model profile analysis, paper-figure generation, pressure statistics, semantic-diversity analysis, and data audits.

- `05_validation/human_evaluation/`
  - Sampling code for the 150-response cross-rater validation set.

- `06_exploratory_base_instruct/`
  - Scripts for the exploratory Qwen2.5-32B Base--Instruct comparison reported in the supplementary material.

- `requirements.txt`
  - Python dependencies used by the released scripts.

## Setup

Python 3.11 is recommended.

```bash
python -m pip install -r requirements.txt
```

API credentials are read from environment variables such as `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `DASHSCOPE_API_KEY`, and `ARK_API_KEY`. No credentials are included in this repository.

The data files referenced by these scripts will be added separately under a top-level `data/` directory.
