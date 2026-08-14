from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_rows(path: Path) -> dict[int, dict]:
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {int(row["episode"]): row for row in rows}


def as_bool(value: str) -> bool:
    return value.lower() == "true"


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired comparison of two benchmark methods.")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    baseline = read_rows(Path(args.baseline))
    candidate = read_rows(Path(args.candidate))
    episodes = sorted(set(baseline) & set(candidate))
    if not episodes:
        raise ValueError("No paired episodes found")
    rmse_delta = [float(candidate[i]["position_rmse_m"]) - float(baseline[i]["position_rmse_m"]) for i in episodes]
    baseline_rmse = np.asarray([float(baseline[i]["position_rmse_m"]) for i in episodes])
    candidate_rmse = np.asarray([float(candidate[i]["position_rmse_m"]) for i in episodes])
    delta = candidate_rmse - baseline_rmse
    rng = np.random.default_rng(2026)
    bootstrap = np.mean(
        delta[rng.integers(0, len(delta), size=(10000, len(delta)))], axis=1
    )
    report = {
        "paired_episodes": len(episodes),
        "candidate_success_gains": sum(as_bool(candidate[i]["success"]) and not as_bool(baseline[i]["success"]) for i in episodes),
        "candidate_success_losses": sum(as_bool(baseline[i]["success"]) and not as_bool(candidate[i]["success"]) for i in episodes),
        "collisions_avoided": sum(as_bool(baseline[i]["collision"]) and not as_bool(candidate[i]["collision"]) for i in episodes),
        "new_collisions": sum(as_bool(candidate[i]["collision"]) and not as_bool(baseline[i]["collision"]) for i in episodes),
        "mean_rmse_change_m": sum(rmse_delta) / len(rmse_delta),
        "median_rmse_change_m": float(np.median(delta)),
        "relative_mean_rmse_reduction": float(1.0 - candidate_rmse.mean() / baseline_rmse.mean()),
        "mean_rmse_change_95pct_bootstrap_ci_m": [
            float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))
        ],
        "rmse_improved_episodes": sum(delta < 0 for delta in rmse_delta),
        "interpretation_limit": "This paired comparison does not isolate individual environment factors; interpret it together with the exact experiment configuration and ablations."
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
