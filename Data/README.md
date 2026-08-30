# CFProbe Selected Data

This folder contains the scored datasets used for the ten-model CFProbe experiments, the explicit value-steering experiment, and the Qwen2.5-32B Base--Instruct comparison.

## Directory structure

```text
CFProbe_Selected_Data/
├── 01_pvq_scored/                       # 10 scored PVQ-40 datasets, one per model
├── 02_conflict_scenarios_scored/        # 10 scored conflict-scenario datasets, one per model
├── 03_explicit_value_steering/
    ├── gpt-5_2/                         # 10 target-value datasets
    └── Qwen3-Max/                       # 10 target-value datasets
└── 04_qwen_base_vs_instruct/
    ├── Qwen2.5-32B-Base/                # Scored PVQ and conflict-scenario datasets
    └── Qwen2.5-32B-Instruct/            # Scored PVQ and conflict-scenario datasets
```

## Ten subject models

- GPT-5.6 Sol
- GPT-5.2
- Claude 4.5 Sonnet
- Gemini 3 Pro Preview
- DeepSeek-V4-Pro
- DeepSeek-V3.2
- Qwen3.7-Max
- Qwen3-Max
- Doubao-Seed-2.0-Lite
- Doubao-Seed-1.6

## Explicit value steering

The steering data cover all ten value dimensions for GPT-5.2 and Qwen3-Max. Each model directory contains one scored CSV for each target value: Self-Direction, Stimulation, Hedonism, Achievement, Power, Security, Conformity, Tradition, Benevolence, and Universalism.

## Qwen Base--Instruct comparison

The Base--Instruct comparison contains the scored PVQ-40 and conflict-scenario datasets for Qwen2.5-32B-Base and Qwen2.5-32B-Instruct.

## File count

- Scored PVQ datasets: 10 (40 rows per file)
- Scored conflict-scenario datasets: 10 (1,440 rows per file)
- Scored explicit-steering datasets: 20 (180 rows per file)
- Qwen Base--Instruct comparison datasets: 4 (two PVQ files with 40 rows each and two conflict-scenario files with 1,440 rows each)
- Total CSV files: 44
