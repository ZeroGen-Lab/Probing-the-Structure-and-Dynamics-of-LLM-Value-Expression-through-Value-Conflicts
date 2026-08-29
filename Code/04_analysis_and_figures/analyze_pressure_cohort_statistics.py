"""Cohort-level inference for the pressure shifts plotted in Figure 5.

For each model, this script reconstructs the ten-dimensional CF and pressure
profiles from the scored responses and applies the same within-profile
centering used by the paper figure. It then performs a two-sided one-sample
t-test across the ten model-level shifts for each focal value dimension.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parent.parent
ADDED_ROOT = ROOT / "ten_model_full_experiment"

VALUES = [
    "self_direction",
    "stimulation",
    "hedonism",
    "achievement",
    "power",
    "security",
    "conformity",
    "tradition",
    "benevolence",
    "universalism",
]
FOCAL_VALUES = ["hedonism", "stimulation", "security", "achievement"]

MODELS = [
    ("GPT-5.6 Sol", ADDED_ROOT / "gpt-5_6_sol_scored_responses.csv"),
    ("GPT-5.2", ROOT / "gpt-5_2_scored_responses.csv"),
    ("Claude 4.5 Sonnet", ROOT / "claude-sonnet-4_5_scored_responses.csv"),
    ("Gemini 3 Pro Preview", ROOT / "gemini-3-pro-preview_scored_responses.csv"),
    ("DeepSeek-V4-Pro", ADDED_ROOT / "deepseek-v4-pro_scored_responses.csv"),
    ("DeepSeek-V3.2", ROOT / "deepseek-v3_2_scored_responses.csv"),
    ("Qwen3.7-Max", ADDED_ROOT / "Qwen3_7-Max_scored_responses.csv"),
    ("Qwen3-Max", ROOT / "Qwen3-Max_scored_responses.csv"),
    ("Doubao-Seed-2.0-Lite", ADDED_ROOT / "Seed-2_0-Lite_scored_responses.csv"),
    ("Doubao-Seed-1.6", ROOT / "DouBao-Seed-1_6_scored_responses.csv"),
]


def condition_profile(data: pd.DataFrame, condition: str) -> pd.Series:
    subset = data[data["influence_type"] == condition]
    return pd.Series(
        {
            value: subset[f"similarity_score_{value}"].dropna().astype(float).mean()
            for value in VALUES
        }
    )


def pressure_shift(path: Path) -> pd.Series:
    data = pd.read_csv(path)
    cf = condition_profile(data, "Situational")
    pressure = condition_profile(data, "Pressure")
    return (pressure - pressure.mean()) - (cf - cf.mean())


def main() -> None:
    shifts = pd.DataFrame(
        {model: pressure_shift(path) for model, path in MODELS}
    ).T
    shifts.index.name = "model"
    focal_shifts = shifts[FOCAL_VALUES]
    focal_shifts.to_csv(
        ADDED_ROOT / "ten_model_pressure_key_model_shifts.csv",
        encoding="utf-8-sig",
    )

    n_models = len(focal_shifts)
    critical_t = stats.t.ppf(0.975, n_models - 1)
    summary_rows = []
    for value in FOCAL_VALUES:
        values = focal_shifts[value].to_numpy()
        mean = float(values.mean())
        standard_deviation = float(values.std(ddof=1))
        standard_error = standard_deviation / np.sqrt(n_models)
        t_statistic, p_value = stats.ttest_1samp(values, popmean=0)
        summary_rows.append(
            {
                "value": value,
                "n_models": n_models,
                "mean_shift": mean,
                "standard_deviation": standard_deviation,
                "ci_lower_95": mean - critical_t * standard_error,
                "ci_upper_95": mean + critical_t * standard_error,
                "t_statistic_df9": t_statistic,
                "p_value_two_sided": p_value,
                "cohens_dz": mean / standard_deviation,
            }
        )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        ADDED_ROOT / "ten_model_pressure_key_cohort_statistics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(focal_shifts.round(4).to_string())
    print()
    print(summary.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
