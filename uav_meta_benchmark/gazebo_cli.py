from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .config import load_config
from .gazebo_simulator import METHODS, run_gazebo_episode


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless Gazebo Harmonic validation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--method", choices=sorted(METHODS), default="b0")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--no-logs", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    summaries = [run_gazebo_episode(cfg, i, args.method, not args.no_logs) for i in range(args.episodes)]
    compact = {"backend": "gazebo_harmonic", "method": args.method, "episodes": len(summaries),
        "success_rate": sum(s["success"] for s in summaries) / len(summaries),
        "mean_position_rmse_m": sum(s["position_rmse_m"] for s in summaries) / len(summaries),
        "mean_saturation_fraction": sum(s["control_saturation_fraction"] for s in summaries) / len(summaries)}
    if not args.no_logs:
        output = Path(cfg.output_dir) / "gazebo" / cfg.name / args.method
        output.mkdir(parents=True, exist_ok=True)
        fields = ["episode", "seed", "success", "collision", "position_rmse_m", "final_goal_error_m",
            "minimum_obstacle_clearance_m", "control_saturation_fraction", "mean_planner_rate",
            "final_planner_progress", "completion_time_s", "path_length_m", "thrust_squared_integral_n2s",
            "final_clearance_scale", "mean_predicted_tracking_tube_m", "final_estimated_effective_mass"]
        with (output / "episode_summaries.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for summary in summaries:
                writer.writerow({key: summary[key] for key in fields})
        (output / "aggregate.json").write_text(json.dumps(compact, indent=2), encoding="utf-8")
    print(json.dumps(compact, indent=2))


if __name__ == "__main__":
    main()
