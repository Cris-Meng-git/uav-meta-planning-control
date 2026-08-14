from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(path: Path) -> dict[int, dict]:
    with path.open(encoding="utf-8") as f:
        return {int(row["seed"]): row for row in csv.DictReader(f)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired Gazebo method audit")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    methods = ["b0", "b2_learned", "p2_learned", "pc_learned", "pct_learned"]
    data = {m: load(args.root / m / "episode_summaries.csv") for m in methods}
    seeds = sorted(set.intersection(*(set(v) for v in data.values())))
    if not seeds:
        raise RuntimeError("No paired seeds")
    metrics = ["position_rmse_m", "control_saturation_fraction", "final_goal_error_m", "completion_time_s"]
    summary = {"backend": "gazebo_harmonic", "paired_seeds": seeds, "task_count": len(seeds), "methods": {}}
    for method in methods:
        block = {"success_rate": float(np.mean([data[method][s]["success"] == "True" for s in seeds]))}
        for metric in metrics:
            block[f"mean_{metric}"] = float(np.mean([float(data[method][s][metric]) for s in seeds]))
        summary["methods"][method] = block
    baseline = summary["methods"]["b0"]
    for method in methods[1:]:
        block = summary["methods"][method]
        block["rmse_reduction_vs_b0_percent"] = 100 * (baseline["mean_position_rmse_m"] - block["mean_position_rmse_m"]) / baseline["mean_position_rmse_m"]
        block["saturation_reduction_vs_b0_percent"] = 100 * (baseline["mean_control_saturation_fraction"] - block["mean_control_saturation_fraction"]) / baseline["mean_control_saturation_fraction"]
    summary["scope_note"] = "Three-task smoke audit only; not a large-sample statistical confirmation. PCT equals PC because this waypoint audit has no obstacles and no Gazebo-recalibrated tracking tube."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
