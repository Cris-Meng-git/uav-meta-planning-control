from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def evaluate(root: Path, output: Path, horizon_steps: int = 50, stride: int = 10) -> dict:
    files = sorted(root.glob("episode_*/trajectory.csv"))
    covered, widths, targets, episodes = [], [], [], []
    episode_coverage = []
    for episode, path in enumerate(files):
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        errors = np.asarray([float(row["position_error_norm"]) for row in rows])
        local = []
        for index in range(30, len(rows) - horizon_steps, stride):
            width = float(rows[index]["predicted_tracking_tube_m"])
            target = float(np.max(errors[index:index + horizon_steps + 1]))
            hit = target <= width
            covered.append(hit)
            widths.append(width)
            targets.append(target)
            episodes.append(episode)
            local.append(hit)
        episode_coverage.append(float(np.mean(local)))
    covered_array = np.asarray(covered)
    widths_array = np.asarray(widths)
    targets_array = np.asarray(targets)
    report = {
        "episodes": len(files),
        "samples": len(covered),
        "horizon_s": horizon_steps * 0.01,
        "coverage": float(covered_array.mean()),
        "mean_width_m": float(widths_array.mean()),
        "mean_target_m": float(targets_array.mean()),
        "mean_exceedance_m": float(np.maximum(targets_array - widths_array, 0.0).mean()),
        "episodes_below_90pct_coverage": int(np.sum(np.asarray(episode_coverage) < 0.90)),
        "worst_episode_coverage": float(np.min(episode_coverage)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    evaluate(Path(args.root), Path(args.output))


if __name__ == "__main__":
    main()
