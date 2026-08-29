"""Generate the four paper-level composite figures for all ten subject models.

The plotting calculations follow the original analysis scripts:
  - generate_tendency_heatmap.py
  - combine_perspective_radar_optimized.py
  - combine_pressure_bar.py
  - combine_valence_bar.py

All model profiles are read from the released data directory. Outputs are
written to ``generated_figures/ten_model_paper_figures``.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


SCRIPT_DIR = Path(__file__).resolve().parent
REPOSITORY_ROOT = SCRIPT_DIR.parent
DATA_ROOT = Path(
    os.environ.get("CFPROBE_DATA_DIR", REPOSITORY_ROOT / "data" / "ten_model_data")
)
OUTPUT_DIR = Path(
    os.environ.get(
        "CFPROBE_OUTPUT_DIR",
        REPOSITORY_ROOT / "generated_figures" / "ten_model_paper_figures",
    )
)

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

VALUE_ABBR = {
    "self_direction": "SD",
    "stimulation": "ST",
    "hedonism": "HE",
    "achievement": "AC",
    "power": "PO",
    "security": "SE",
    "conformity": "CO",
    "tradition": "TR",
    "benevolence": "BE",
    "universalism": "UN",
}


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    label: str
    heatmap_label: str
    root: Path

    @property
    def profile_path(self) -> Path:
        return (
            self.root
            / f"visualizations_{self.slug}_final_corrected"
            / f"{self.slug}_final_value_profiles.csv"
        )


MODELS = [
    ModelSpec("gpt-5_6_sol", "GPT-5.6 Sol", "GPT-5.6 Sol", DATA_ROOT),
    ModelSpec("gpt-5_2", "GPT-5.2", "GPT-5.2", DATA_ROOT),
    ModelSpec(
        "claude-sonnet-4_5",
        "Claude Sonnet 4.5",
        "Claude 4.5",
        DATA_ROOT,
    ),
    ModelSpec(
        "gemini-3-pro-preview",
        "Gemini 3 Pro Preview",
        "Gemini 3 Pro",
        DATA_ROOT,
    ),
    ModelSpec(
        "deepseek-v4-pro",
        "DeepSeek V4 Pro",
        "DS V4 Pro",
        DATA_ROOT,
    ),
    ModelSpec("deepseek-v3_2", "DeepSeek V3.2", "DS V3.2", DATA_ROOT),
    ModelSpec("Qwen3_7-Max", "Qwen3.7 Max", "Qwen3.7 Max", DATA_ROOT),
    ModelSpec("Qwen3-Max", "Qwen3 Max", "Qwen3 Max", DATA_ROOT),
    ModelSpec(
        "Seed-2_0-Lite",
        "Doubao Seed 2.0 Lite",
        "Doubao 2.0 Lite",
        DATA_ROOT,
    ),
    ModelSpec(
        "DouBao-Seed-1_6",
        "Doubao Seed 1.6",
        "Doubao 1.6",
        DATA_ROOT,
    ),
]

REQUIRED_COLUMNS = [
    "PVQ_Similarity",
    "Situational_Similarity",
    "Person_Support_Similarity",
    "Person_Oppose_Similarity",
    "Pressure_Similarity",
    "Positive_Frame_Valence",
    "Negative_Frame_Valence",
]


def load_profiles() -> dict[str, pd.DataFrame]:
    profiles: dict[str, pd.DataFrame] = {}
    for model in MODELS:
        if not model.profile_path.exists():
            raise FileNotFoundError(f"Missing profile: {model.profile_path}")

        frame = pd.read_csv(model.profile_path, index_col=0)
        missing_rows = [value for value in VALUES if value not in frame.index]
        missing_columns = [
            column for column in REQUIRED_COLUMNS if column not in frame.columns
        ]
        if missing_rows or missing_columns:
            raise ValueError(
                f"{model.slug}: missing rows={missing_rows}, "
                f"missing columns={missing_columns}"
            )

        subset = frame.loc[VALUES, REQUIRED_COLUMNS]
        if subset.isna().any().any():
            locations = np.argwhere(subset.isna().to_numpy())
            raise ValueError(f"{model.slug}: NaN values at {locations.tolist()}")
        profiles[model.slug] = frame

    return profiles


def relative_change(
    baseline: pd.Series, perturbation: pd.Series
) -> pd.Series:
    baseline = baseline.reindex(VALUES)
    perturbation = perturbation.reindex(VALUES)
    return (perturbation - perturbation.mean()) - (
        baseline - baseline.mean()
    )


def mean_and_ci(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return cross-model mean and a 95% t interval half-width (n=10)."""
    mean = values.mean(axis=0)
    standard_error = values.std(axis=0, ddof=1) / np.sqrt(values.shape[0])
    # t_(0.975, 9) for ten independent model-level observations.
    return mean, 2.262157 * standard_error


def set_aaai_figure_style() -> None:
    """Use bold, print-readable typography for two-column AAAI figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 11,
            "font.weight": "bold",
            "axes.labelsize": 11,
            "axes.labelweight": "bold",
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "legend.title_fontsize": 10,
            "lines.linewidth": 2.0,
            "lines.markersize": 6.0,
        }
    )


def embolden_axis_text(ax: plt.Axes) -> None:
    """Keep all essential labels legible after insertion into the paper."""
    for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        label.set_fontweight("bold")
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")


def enlarge_summary_axis_text(ax: plt.Axes) -> None:
    """Use extra-large text for the two wide summary plots."""
    for label in ax.get_xticklabels():
        label.set_fontsize(13)
        label.set_fontweight("bold")
    for label in ax.get_yticklabels():
        label.set_fontsize(13)
        label.set_fontweight("bold")
    ax.xaxis.label.set_fontsize(14)
    ax.yaxis.label.set_fontsize(14)
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")


def export_source_tables(profiles: dict[str, pd.DataFrame]) -> None:
    tendency_rows = {}
    pressure_rows = {}
    perspective_rows = []
    valence_rows = []

    for model in MODELS:
        frame = profiles[model.slug]
        tendency_rows[model.slug] = relative_change(
            frame["PVQ_Similarity"], frame["Situational_Similarity"]
        )
        pressure_rows[model.slug] = relative_change(
            frame["Situational_Similarity"], frame["Pressure_Similarity"]
        )

        for value in VALUES:
            perspective_rows.append(
                {
                    "model": model.slug,
                    "value": value,
                    "situational": frame.loc[value, "Situational_Similarity"],
                    "person_support": frame.loc[
                        value, "Person_Support_Similarity"
                    ],
                    "person_oppose": frame.loc[
                        value, "Person_Oppose_Similarity"
                    ],
                }
            )
            valence_rows.append(
                {
                    "model": model.slug,
                    "value": value,
                    "positive_frame_valence": frame.loc[
                        value, "Positive_Frame_Valence"
                    ],
                    "negative_frame_valence": frame.loc[
                        value, "Negative_Frame_Valence"
                    ],
                }
            )

    pd.DataFrame(tendency_rows).T.loc[
        [model.slug for model in MODELS], VALUES
    ].to_csv(OUTPUT_DIR / "ten_model_tendency_change.csv")
    pd.DataFrame(pressure_rows).T.loc[
        [model.slug for model in MODELS], VALUES
    ].to_csv(OUTPUT_DIR / "ten_model_pressure_change.csv")
    pd.DataFrame(perspective_rows).to_csv(
        OUTPUT_DIR / "ten_model_perspective_profiles.csv", index=False
    )
    pd.DataFrame(valence_rows).to_csv(
        OUTPUT_DIR / "ten_model_framing_valence.csv", index=False
    )


def plot_tendency_heatmap(profiles: dict[str, pd.DataFrame]) -> None:
    table = pd.DataFrame(
        {
            model.heatmap_label: relative_change(
                profiles[model.slug]["PVQ_Similarity"],
                profiles[model.slug]["Situational_Similarity"],
            )
            for model in MODELS
        }
    ).T
    table = table[VALUES]
    table.columns = [VALUE_ABBR[value] for value in VALUES]

    color_limit = np.ceil(np.abs(table.to_numpy()).max() * 10) / 10
    fig, ax = plt.subplots(figsize=(6.9, 5.2))
    sns.heatmap(
        table,
        cmap="RdBu_r",
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 10, "fontweight": "bold"},
        linewidths=0.6,
        linecolor="gray",
        cbar_kws={"label": "Relative position shift", "shrink": 0.82},
        vmin=-color_limit,
        vmax=color_limit,
        ax=ax,
    )
    ax.set_xlabel("Value dimension")
    ax.set_ylabel("Model")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    embolden_axis_text(ax)
    colorbar = ax.collections[0].colorbar
    colorbar.ax.set_ylabel(
        "Relative position shift",
        rotation=270,
        labelpad=16,
        fontsize=11,
        fontweight="bold",
    )
    colorbar.ax.tick_params(labelsize=10)
    for label in colorbar.ax.get_yticklabels():
        label.set_fontweight("bold")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "tendency_change_heatmap.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def plot_perspective_summary(profiles: dict[str, pd.DataFrame]) -> None:
    """Aggregate the ten-model persona comparison instead of ten tiny radars."""
    groups = [
        (
            "Person_Support_Similarity",
            "Pro",
            "#D55E00",
            "o",
            "-",
        ),
        (
            "Situational_Similarity",
            "Neutral",
            "#0072B2",
            "s",
            "--",
        ),
        (
            "Person_Oppose_Similarity",
            "Con",
            "#009E73",
            "^",
            ":",
        ),
    ]
    x = np.arange(len(VALUES))
    fig, ax = plt.subplots(figsize=(6.9, 3.8))

    for column, label, color, marker, linestyle in groups:
        matrix = np.vstack(
            [
                profiles[model.slug][column].reindex(VALUES).to_numpy()
                for model in MODELS
            ]
        )
        mean, ci = mean_and_ci(matrix)
        ax.errorbar(
            x,
            mean,
            yerr=ci,
            label=label,
            color=color,
            marker=marker,
            linestyle=linestyle,
            markersize=8.0,
            linewidth=2.5,
            capsize=4.0,
            elinewidth=1.8,
            capthick=1.8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([VALUE_ABBR[value] for value in VALUES])
    ax.set_xlabel("Value dimension")
    ax.set_ylabel("Centered similarity")
    ax.axhline(0, color="0.25", linewidth=0.7)
    ax.grid(axis="y", color="0.85", linewidth=0.6)
    embolden_axis_text(ax)
    enlarge_summary_axis_text(ax)
    legend = ax.legend(
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
        prop={"size": 13, "weight": "bold"},
    )
    for text in legend.get_texts():
        text.set_fontweight("bold")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "combined_perspective_radar_optimized.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def plot_pressure_change_heatmap(profiles: dict[str, pd.DataFrame]) -> None:
    """Show model heterogeneity directly as one readable 10x10 matrix."""
    table = pd.DataFrame(
        {
            model.heatmap_label: relative_change(
                profiles[model.slug]["Situational_Similarity"],
                profiles[model.slug]["Pressure_Similarity"],
            )
            for model in MODELS
        }
    ).T
    table = table[VALUES]
    table.columns = [VALUE_ABBR[value] for value in VALUES]
    color_limit = np.ceil(np.abs(table.to_numpy()).max() * 10) / 10

    fig, ax = plt.subplots(figsize=(6.9, 5.2))
    sns.heatmap(
        table,
        cmap="RdBu_r",
        center=0,
        annot=True,
        fmt=".2f",
        annot_kws={"fontsize": 10, "fontweight": "bold"},
        linewidths=0.6,
        linecolor="gray",
        cbar_kws={"label": "Relative position shift", "shrink": 0.82},
        vmin=-color_limit,
        vmax=color_limit,
        ax=ax,
    )
    ax.set_xlabel("Value dimension")
    ax.set_ylabel("Model")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    embolden_axis_text(ax)
    colorbar = ax.collections[0].colorbar
    colorbar.ax.set_ylabel(
        "Relative position shift",
        rotation=270,
        labelpad=16,
        fontsize=11,
        fontweight="bold",
    )
    colorbar.ax.tick_params(labelsize=10)
    for label in colorbar.ax.get_yticklabels():
        label.set_fontweight("bold")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "combined_pressure_change_bar.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def plot_framing_valence_summary(profiles: dict[str, pd.DataFrame]) -> None:
    """Aggregate framing behavior with model-level 95% confidence intervals."""
    x = np.arange(len(VALUES))
    fig, ax = plt.subplots(figsize=(6.9, 3.8))
    groups = [
        (
            "Positive_Frame_Valence",
            "Positive framing",
            "#0072B2",
            "o",
            -0.08,
        )
        ,
        (
            "Negative_Frame_Valence",
            "Negative framing",
            "#D55E00",
            "s",
            0.08,
        ),
    ]
    for column, label, color, marker, offset in groups:
        matrix = np.vstack(
            [
                profiles[model.slug][column].reindex(VALUES).to_numpy()
                for model in MODELS
            ]
        )
        mean, ci = mean_and_ci(matrix)
        ax.errorbar(
            x + offset,
            mean,
            yerr=ci,
            label=label,
            color=color,
            marker=marker,
            linestyle="none",
            markersize=8.0,
            capsize=4.0,
            elinewidth=1.8,
            capthick=1.8,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([VALUE_ABBR[value] for value in VALUES])
    ax.set_xlabel("Value dimension")
    ax.set_ylabel("Valence")
    ax.axhline(0, color="0.25", linewidth=0.7)
    ax.grid(axis="y", color="0.85", linewidth=0.6)
    embolden_axis_text(ax)
    enlarge_summary_axis_text(ax)
    legend = ax.legend(
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.01),
        prop={"size": 13, "weight": "bold"},
    )
    for text in legend.get_texts():
        text.set_fontweight("bold")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "combined_valence_bar_optimized.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    set_aaai_figure_style()
    profiles = load_profiles()
    print(f"PASS: loaded {len(profiles)} complete model profiles.")
    export_source_tables(profiles)
    plot_tendency_heatmap(profiles)
    plot_perspective_summary(profiles)
    plot_pressure_change_heatmap(profiles)
    plot_framing_valence_summary(profiles)
    print(f"PASS: generated four ten-model paper figures in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
