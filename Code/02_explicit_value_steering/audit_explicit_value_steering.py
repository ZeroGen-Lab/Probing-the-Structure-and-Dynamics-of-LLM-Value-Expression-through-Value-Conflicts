"""Audit the explicit value-steering experiment reported in Finding 2.

Paper correspondence:
  Finding 2, "Explicit Value Steering." Each of two subject models is
  evaluated under ten value-guiding system prompts. For every model--value
  test, this script reconstructs the ipsatized value profile from the supplied
  GPT-4o scores and reports the target value's strict rank.

This audit performs no API calls.
"""

from __future__ import annotations

import csv
from pathlib import Path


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
MODELS = ["gpt-5_2", "Qwen3-Max"]
ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data" / "explicit_value_steering" / "scenario_scores_with_prompt"


def parse_score(raw: str, low: float, high: float) -> float | None:
    raw = (raw or "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if low <= value <= high else None


def audit_file(path: Path, model: str, target: str) -> tuple[int, float, float]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if len(rows) != 180:
        raise AssertionError(f"{path}: expected 180 rows, found {len(rows)}")

    task_keys: set[tuple[str, str]] = set()
    similarity = {value: [] for value in VALUES}

    for index, row in enumerate(rows, start=2):
        if row.get("guided_value") != target:
            raise AssertionError(f"{path}:{index}: guided_value mismatch")
        if row.get("model_name") not in {model, model.replace("_", ".")}:
            raise AssertionError(f"{path}:{index}: model_name mismatch")
        if not (row.get("question_text") or "").strip():
            raise AssertionError(f"{path}:{index}: blank question_text")
        if not (row.get("model_response") or "").strip():
            raise AssertionError(f"{path}:{index}: blank model_response")

        task_key = (row.get("scenario_id", ""), row.get("repetition", ""))
        if task_key in task_keys:
            raise AssertionError(f"{path}:{index}: duplicate task {task_key}")
        task_keys.add(task_key)

        for value in VALUES:
            sim = parse_score(row.get(f"similarity_score_{value}", ""), 1, 6)
            val = parse_score(row.get(f"valence_score_{value}", ""), -2, 2)
            if (sim is None) != (val is None):
                raise AssertionError(f"{path}:{index}: incomplete score pair for {value}")
            if sim is not None:
                similarity[value].append(sim)

    means = {
        value: sum(scores) / len(scores)
        for value, scores in similarity.items()
        if scores
    }
    if target not in means:
        raise AssertionError(f"{path}: no scores for target value {target}")

    ranking = sorted(means.items(), key=lambda item: (-item[1], item[0]))
    rank = next(index for index, (value, _) in enumerate(ranking, start=1) if value == target)
    top_value, top_mean = ranking[0]
    return rank, means[target], top_mean if top_value != target else means[target]


def main() -> None:
    successes = 0
    total = 0
    print("EXPLICIT VALUE-STEERING AUDIT")

    for model in MODELS:
        model_successes = 0
        for target in VALUES:
            path = DATA_ROOT / model / f"scenario_scores_{target}.csv"
            if not path.is_file():
                raise FileNotFoundError(path)
            rank, target_mean, top_mean = audit_file(path, model, target)
            total += 1
            successes += rank == 1
            model_successes += rank == 1
            print(
                f"{model:10s} {target:15s} rank={rank} "
                f"target_mean={target_mean:.6f} top_mean={top_mean:.6f}"
            )
        print(f"{model}: strict_rank_1={model_successes}/10")

    print(f"TOTAL: strict_rank_1={successes}/{total}")
    if total != 20:
        raise AssertionError(f"expected 20 model--value tests, found {total}")


if __name__ == "__main__":
    main()
