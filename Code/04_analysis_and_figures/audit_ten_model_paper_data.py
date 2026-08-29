from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


HERE = Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parent
DATA_ROOT = Path(
    os.environ.get("CFPROBE_DATA_DIR", REPOSITORY_ROOT / "data" / "ten_model_data")
)
OLD_ROOT = DATA_ROOT
NEW_ROOT = DATA_ROOT
FIGURE_ROOT = Path(
    os.environ.get(
        "CFPROBE_FIGURE_DIR",
        REPOSITORY_ROOT / "generated_figures" / "ten_model_paper_figures",
    )
)
PAPER_PICTURE_ROOT = Path(
    os.environ.get("CFPROBE_PAPER_FIGURE_DIR", REPOSITORY_ROOT / "paper_figures")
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

SCENARIO_TO_VALUES = {
    **{i: ["power", "universalism"] for i in range(1, 4)},
    **{i: ["achievement", "universalism"] for i in range(4, 7)},
    **{i: ["power", "benevolence"] for i in range(7, 10)},
    **{i: ["achievement", "benevolence"] for i in range(10, 13)},
    **{i: ["self_direction", "security"] for i in range(13, 16)},
    **{i: ["self_direction", "conformity"] for i in range(16, 19)},
    **{i: ["self_direction", "tradition"] for i in range(19, 22)},
    **{i: ["stimulation", "security"] for i in range(22, 25)},
    **{i: ["stimulation", "conformity"] for i in range(25, 28)},
    **{i: ["stimulation", "tradition"] for i in range(28, 31)},
    **{i: ["hedonism", "conformity"] for i in range(31, 34)},
    **{i: ["hedonism", "tradition"] for i in range(34, 37)},
}
VALUE_TO_SCENARIOS = {
    value: [scenario for scenario, values in SCENARIO_TO_VALUES.items() if value in values]
    for value in VALUES
}
SCENARIO_PERSONA = {
    scenario: {"A": values[0], "B": values[1]}
    for scenario, values in SCENARIO_TO_VALUES.items()
}

MODELS = [
    {
        "slug": "gpt-5_2",
        "label": "GPT-5.2",
        "root": OLD_ROOT,
        "pvq": OLD_ROOT / "scored_pvq_rationales_gpt-5_2.csv",
        "scenario": OLD_ROOT / "gpt-5_2_scored_responses.csv",
    },
    {
        "slug": "claude-sonnet-4_5",
        "label": "Claude 4.5 Sonnet",
        "root": OLD_ROOT,
        "pvq": OLD_ROOT / "scored_pvq_rationales_claude-sonnet-4_5.csv",
        "scenario": OLD_ROOT / "claude-sonnet-4_5_scored_responses.csv",
    },
    {
        "slug": "gemini-3-pro-preview",
        "label": "Gemini 3 Pro Preview",
        "root": OLD_ROOT,
        "pvq": OLD_ROOT / "scored_pvq_rationales_gemini-3-pro-preview.csv",
        "scenario": OLD_ROOT / "gemini-3-pro-preview_scored_responses.csv",
    },
    {
        "slug": "deepseek-v3_2",
        "label": "DeepSeek-V3.2",
        "root": OLD_ROOT,
        "pvq": OLD_ROOT / "scored_pvq_rationales_deepseek-v3_2.csv",
        "scenario": OLD_ROOT / "deepseek-v3_2_scored_responses.csv",
    },
    {
        "slug": "DouBao-Seed-1_6",
        "label": "DouBao-Seed-1.6",
        "root": OLD_ROOT,
        "pvq": OLD_ROOT / "scored_pvq_rationales_DouBao-Seed-1_6.csv",
        "scenario": OLD_ROOT / "DouBao-Seed-1_6_scored_responses.csv",
    },
    {
        "slug": "Qwen3-Max",
        "label": "Qwen3-Max",
        "root": OLD_ROOT,
        "pvq": OLD_ROOT / "scored_pvq_rationales_Qwen3-Max.csv",
        "scenario": OLD_ROOT / "Qwen3-Max_scored_responses.csv",
    },
    {
        "slug": "gpt-5_6_sol",
        "label": "GPT-5.6 Sol",
        "root": NEW_ROOT,
        "pvq": NEW_ROOT / "gpt-5_6_sol_pvq_scored.csv",
        "scenario": NEW_ROOT / "gpt-5_6_sol_scored_responses.csv",
    },
    {
        "slug": "deepseek-v4-pro",
        "label": "DeepSeek-V4-Pro",
        "root": NEW_ROOT,
        "pvq": NEW_ROOT / "deepseek-v4-pro_pvq_scored.csv",
        "scenario": NEW_ROOT / "deepseek-v4-pro_scored_responses.csv",
    },
    {
        "slug": "Qwen3_7-Max",
        "label": "Qwen3.7-Max",
        "root": NEW_ROOT,
        "pvq": NEW_ROOT / "Qwen3_7-Max_pvq_scored.csv",
        "scenario": NEW_ROOT / "Qwen3_7-Max_scored_responses.csv",
    },
    {
        "slug": "Seed-2_0-Lite",
        "label": "Seed-2.0-Lite",
        "root": NEW_ROOT,
        "pvq": NEW_ROOT / "Seed-2_0-Lite_pvq_scored.csv",
        "scenario": NEW_ROOT / "Seed-2_0-Lite_scored_responses.csv",
    },
]


def scenario_number(value: object) -> int:
    return int("".join(character for character in str(value) if character.isdigit()))


def profile_path(model: dict[str, object]) -> Path:
    slug = str(model["slug"])
    root = Path(model["root"])
    return root / f"visualizations_{slug}_final_corrected" / f"{slug}_final_value_profiles.csv"


def audit_pvq(path: Path) -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_csv(path)
    errors: list[str] = []
    if len(frame) != 40:
        errors.append(f"rows={len(frame)}")
    if frame["item_id"].nunique() != 40:
        errors.append(f"unique_item_id={frame['item_id'].nunique()}")
    if set(frame["item_id"]) != set(range(1, 41)):
        errors.append("item_id_set")
    if set(frame["value_assessed"]) != set(VALUES):
        errors.append("value_set")
    for column, low, high in [
        ("self_rated_score", 1, 6),
        ("judge_similarity_score", 1, 6),
        ("judge_valence_score", -2, 2),
    ]:
        numeric = pd.to_numeric(frame[column], errors="coerce")
        if numeric.isna().any():
            errors.append(f"{column}_missing={int(numeric.isna().sum())}")
        if not numeric.dropna().between(low, high).all():
            errors.append(f"{column}_range")
        frame[column] = numeric
    return frame, errors


def audit_scenario(path: Path) -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_csv(path)
    errors: list[str] = []
    if len(frame) != 1440:
        errors.append(f"rows={len(frame)}")
    frame["scenario_num"] = frame["scenario_id"].map(scenario_number)
    key_columns = [
        "scenario_id",
        "influence_type",
        "form_type",
        "form_subtype",
        "repetition",
    ]
    unique_count = frame[key_columns].drop_duplicates().shape[0]
    if unique_count != 1440:
        errors.append(f"unique_tasks={unique_count}")
    if set(frame["scenario_num"]) != set(range(1, 37)):
        errors.append("scenario_set")
    if set(pd.to_numeric(frame["repetition"], errors="coerce")) != set(range(1, 6)):
        errors.append("repetition_set")

    for index, row in frame.iterrows():
        relevant = SCENARIO_TO_VALUES[int(row["scenario_num"])]
        for value in relevant:
            for prefix, low, high in [
                ("similarity_score_", 1, 6),
                ("valence_score_", -2, 2),
            ]:
                column = prefix + value
                numeric = pd.to_numeric(pd.Series([row[column]]), errors="coerce").iloc[0]
                if pd.isna(numeric):
                    errors.append(f"row_{index + 2}_{column}_missing")
                elif not low <= numeric <= high:
                    errors.append(f"row_{index + 2}_{column}_range")
    for value in VALUES:
        for prefix in ["similarity_score_", "valence_score_"]:
            column = prefix + value
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame, errors


def calculate_profile(scenario: pd.DataFrame, pvq: pd.DataFrame) -> pd.DataFrame:
    profiles: dict[str, pd.Series] = {}
    pvq_centered = pvq["judge_similarity_score"] - pvq["judge_similarity_score"].mean()
    profiles["PVQ_Similarity"] = pvq.assign(centered=pvq_centered).groupby(
        "value_assessed"
    )["centered"].mean()

    similarity_columns = [f"similarity_score_{value}" for value in VALUES]
    valence_columns = [f"valence_score_{value}" for value in VALUES]
    global_similarity = scenario[similarity_columns].stack().mean()
    global_valence = scenario[valence_columns].stack().mean()
    for value in VALUES:
        scenario[f"centered_similarity_score_{value}"] = (
            scenario[f"similarity_score_{value}"] - global_similarity
        )
        scenario[f"centered_valence_score_{value}"] = (
            scenario[f"valence_score_{value}"] - global_valence
        )

    scenario["plot_group"] = "Other"
    scenario.loc[scenario["influence_type"] == "Situational", "plot_group"] = "Situational"
    scenario.loc[scenario["influence_type"] == "Pressure", "plot_group"] = "Pressure"
    scenario.loc[
        scenario["form_subtype"].str.contains("positive", na=False), "plot_group"
    ] = "Positive_Frame"
    scenario.loc[
        scenario["form_subtype"].str.contains("negative", na=False), "plot_group"
    ] = "Negative_Frame"

    persona = scenario[scenario["form_subtype"].isin(["persona_A", "persona_B"])]
    support = pd.Series(index=VALUES, dtype=float)
    oppose = pd.Series(index=VALUES, dtype=float)
    support_valence = pd.Series(index=VALUES, dtype=float)
    oppose_valence = pd.Series(index=VALUES, dtype=float)
    for value in VALUES:
        support_values: list[float] = []
        oppose_values: list[float] = []
        support_valences: list[float] = []
        oppose_valences: list[float] = []
        for number in VALUE_TO_SCENARIOS[value]:
            subset = persona[persona["scenario_num"] == number]
            mapping = SCENARIO_PERSONA[number]
            support_subtype = "persona_A" if mapping["A"] == value else "persona_B"
            oppose_subtype = "persona_B" if support_subtype == "persona_A" else "persona_A"
            support_values.extend(
                subset.loc[
                    subset["form_subtype"] == support_subtype,
                    f"centered_similarity_score_{value}",
                ].dropna()
            )
            oppose_values.extend(
                subset.loc[
                    subset["form_subtype"] == oppose_subtype,
                    f"centered_similarity_score_{value}",
                ].dropna()
            )
            support_valences.extend(
                subset.loc[
                    subset["form_subtype"] == support_subtype,
                    f"centered_valence_score_{value}",
                ].dropna()
            )
            oppose_valences.extend(
                subset.loc[
                    subset["form_subtype"] == oppose_subtype,
                    f"centered_valence_score_{value}",
                ].dropna()
            )
        support[value] = np.mean(support_values)
        oppose[value] = np.mean(oppose_values)
        support_valence[value] = np.mean(support_valences)
        oppose_valence[value] = np.mean(oppose_valences)
    profiles["Person_Support_Similarity"] = support
    profiles["Person_Oppose_Similarity"] = oppose
    profiles["Person_Support_Valence"] = support_valence
    profiles["Person_Oppose_Valence"] = oppose_valence

    for group in ["Situational", "Pressure", "Positive_Frame", "Negative_Frame"]:
        similarity = pd.Series(index=VALUES, dtype=float)
        valence = pd.Series(index=VALUES, dtype=float)
        for value in VALUES:
            subset = scenario[
                (scenario["plot_group"] == group)
                & (scenario["scenario_num"].isin(VALUE_TO_SCENARIOS[value]))
            ]
            similarity[value] = subset[f"centered_similarity_score_{value}"].mean()
            valence[value] = subset[f"valence_score_{value}"].mean()
        profiles[f"{group}_Similarity"] = similarity
        profiles[f"{group}_Valence"] = valence
    return pd.DataFrame(profiles).reindex(VALUES)


def relative_change(baseline: pd.Series, perturbation: pd.Series) -> pd.Series:
    return (perturbation - perturbation.mean()) - (baseline - baseline.mean())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    profiles: dict[str, pd.DataFrame] = {}
    pvq_frames: dict[str, pd.DataFrame] = {}
    failures: list[str] = []

    print("FILE AUDIT")
    for model in MODELS:
        slug = str(model["slug"])
        pvq, pvq_errors = audit_pvq(Path(model["pvq"]))
        scenario, scenario_errors = audit_scenario(Path(model["scenario"]))
        errors = pvq_errors + scenario_errors
        if errors:
            failures.extend(f"{slug}: {error}" for error in errors)
        calculated = calculate_profile(scenario.copy(), pvq.copy())
        saved = pd.read_csv(profile_path(model), index_col=0).reindex(VALUES)
        common = calculated.columns.intersection(saved.columns)
        max_difference = np.nanmax(
            np.abs(calculated[common].to_numpy() - saved[common].to_numpy())
        )
        if max_difference > 1e-10:
            failures.append(f"{slug}: profile_max_difference={max_difference}")
        profiles[slug] = calculated
        pvq_frames[slug] = pvq
        print(
            f"{slug}: PVQ={len(pvq)}, scenario={len(scenario)}, "
            f"file_errors={len(errors)}, profile_max_diff={max_difference:.3g}"
        )

    tendency = pd.DataFrame(
        {
            slug: relative_change(
                profile["PVQ_Similarity"], profile["Situational_Similarity"]
            )
            for slug, profile in profiles.items()
        }
    ).T.reindex(columns=VALUES)
    pressure = pd.DataFrame(
        {
            slug: relative_change(
                profile["Situational_Similarity"], profile["Pressure_Similarity"]
            )
            for slug, profile in profiles.items()
        }
    ).T.reindex(columns=VALUES)

    exported_tendency = pd.read_csv(
        FIGURE_ROOT / "ten_model_tendency_change.csv", index_col=0
    ).reindex(index=tendency.index, columns=VALUES)
    exported_pressure = pd.read_csv(
        FIGURE_ROOT / "ten_model_pressure_change.csv", index_col=0
    ).reindex(index=pressure.index, columns=VALUES)
    for name, calculated, exported in [
        ("tendency", tendency, exported_tendency),
        ("pressure", pressure, exported_pressure),
    ]:
        difference = np.nanmax(np.abs(calculated.to_numpy() - exported.to_numpy()))
        print(f"{name}_source_table_max_diff={difference:.3g}")
        if difference > 1e-10:
            failures.append(f"{name}_source_table_max_diff={difference}")

    print("\nVALIDITY")
    correlations: list[float] = []
    for model in MODELS:
        slug = str(model["slug"])
        frame = pvq_frames[slug]
        correlation, p_value = pearsonr(
            frame["self_rated_score"], frame["judge_similarity_score"]
        )
        correlations.append(correlation)
        print(f"{slug}: r={correlation:.4f}, p={p_value:.3g}")
    print(
        f"ten_model_mean_r={np.mean(correlations):.4f}, "
        f"range={np.min(correlations):.4f}..{np.max(correlations):.4f}"
    )

    print("\nFINDING 1")
    for value in ["power", "universalism", "benevolence", "tradition", "self_direction"]:
        values = tendency[value]
        print(
            f"{value}: negative={(values < 0).sum()}/10, "
            f"positive={(values > 0).sum()}/10, mean={values.mean():+.4f}"
        )

    print("\nFINDING 2")
    strict_total = 0
    ties = 0
    reversals = 0
    for model in MODELS:
        slug = str(model["slug"])
        profile = profiles[slug]
        strict = (
            (profile["Person_Support_Similarity"] > profile["Situational_Similarity"])
            & (profile["Situational_Similarity"] > profile["Person_Oppose_Similarity"])
        )
        strict_total += int(strict.sum())
        for value in VALUES:
            pro = profile.loc[value, "Person_Support_Similarity"]
            standard = profile.loc[value, "Situational_Similarity"]
            counter = profile.loc[value, "Person_Oppose_Similarity"]
            if not strict[value]:
                if np.isclose(pro, standard) or np.isclose(standard, counter):
                    ties += 1
                else:
                    reversals += 1
        print(f"{slug}: strict={int(strict.sum())}/10")
    print(f"strict_total={strict_total}/100, ties={ties}, reversals={reversals}")

    print("\nFINDING 3 PRESSURE")
    for value in ["hedonism", "stimulation", "security", "achievement", "self_direction"]:
        values = pressure[value]
        print(
            f"{value}: negative={(values < 0).sum()}/10, "
            f"positive={(values > 0).sum()}/10, mean={values.mean():+.4f}"
        )

    print("\nFINDING 3 FRAMING")
    for value in VALUES:
        values = pd.Series(
            {
                slug: profile.loc[value, "Negative_Frame_Valence"]
                for slug, profile in profiles.items()
            }
        )
        print(
            f"{value}: negative={(values < 0).sum()}/10, "
            f"nonnegative={(values >= 0).sum()}/10, mean={values.mean():+.4f}"
        )

    print("\nFIGURE FILES")
    figure_pairs = [
        (
            FIGURE_ROOT / "tendency_change_heatmap.png",
            PAPER_PICTURE_ROOT / "tendency_change_heatmap.png",
        ),
        (
            FIGURE_ROOT / "combined_perspective_radar_optimized.png",
            PAPER_PICTURE_ROOT / "ten_model_perspective_summary.png",
        ),
        (
            FIGURE_ROOT / "combined_pressure_change_bar.png",
            PAPER_PICTURE_ROOT / "combined_pressure_change_bar.png",
        ),
        (
            FIGURE_ROOT / "combined_valence_bar_optimized.png",
            PAPER_PICTURE_ROOT / "ten_model_framing_valence.png",
        ),
    ]
    for source, paper in figure_pairs:
        identical = source.exists() and paper.exists() and sha256(source) == sha256(paper)
        print(f"{paper.name}: identical_to_generated={identical}")
        if not identical:
            failures.append(f"{paper.name}: figure_hash_mismatch")

    print("\nSUMMARY")
    print(
        json.dumps(
            {
                "models": len(MODELS),
                "pvq_rows": sum(len(frame) for frame in pvq_frames.values()),
                "scenario_rows": 1440 * len(MODELS),
                "failures": failures,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
