from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def _read(path: Path) -> dict[int, dict]:
    with path.open(encoding="utf-8") as handle:
        return {int(row["episode"]): row for row in csv.DictReader(handle)}


def _bool(value: str) -> bool:
    return value.lower() == "true"


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    proportion = successes / total
    denominator = 1.0 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    radius = z * math.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2)) / denominator
    return [center - radius, center + radius]


def exact_mcnemar_p(avoided: int, introduced: int) -> float:
    discordant = avoided + introduced
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(0, min(avoided, introduced) + 1)) / 2**discordant
    return min(1.0, 2.0 * tail)


def compare(baseline_path: Path, candidate_path: Path, output: Path) -> dict:
    baseline, candidate = _read(baseline_path), _read(candidate_path)
    episodes = sorted(set(baseline) & set(candidate))
    b_collision = np.asarray([_bool(baseline[i]["collision"]) for i in episodes])
    c_collision = np.asarray([_bool(candidate[i]["collision"]) for i in episodes])
    avoided = int(np.sum(b_collision & ~c_collision))
    introduced = int(np.sum(~b_collision & c_collision))
    b_clearance = np.asarray([float(baseline[i]["minimum_obstacle_clearance_m"]) for i in episodes])
    c_clearance = np.asarray([float(candidate[i]["minimum_obstacle_clearance_m"]) for i in episodes])
    delta = c_clearance - b_clearance
    rng = np.random.default_rng(2026)
    bootstrap = np.mean(delta[rng.integers(0, len(delta), size=(20000, len(delta)))], axis=1)
    report = {
        "paired_episodes": len(episodes),
        "baseline_collisions": int(b_collision.sum()),
        "candidate_collisions": int(c_collision.sum()),
        "baseline_collision_rate": float(b_collision.mean()),
        "candidate_collision_rate": float(c_collision.mean()),
        "baseline_collision_rate_wilson_95": wilson(int(b_collision.sum()), len(episodes)),
        "candidate_collision_rate_wilson_95": wilson(int(c_collision.sum()), len(episodes)),
        "collisions_avoided": avoided,
        "collisions_introduced": introduced,
        "mcnemar_exact_two_sided_p": exact_mcnemar_p(avoided, introduced),
        "mean_clearance_change_m": float(delta.mean()),
        "mean_clearance_change_bootstrap_95_m": [
            float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))
        ],
        "clearance_improved_episodes": int(np.sum(delta > 0)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    compare(Path(args.baseline), Path(args.candidate), Path(args.output))


if __name__ == "__main__":
    main()
