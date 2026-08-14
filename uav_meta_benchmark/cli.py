from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .config import load_config
from .simulator import run_episode


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the B0 UAV planning-control baseline.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--start-episode", type=int, default=0)
    parser.add_argument("--method", choices=["b0", "b2_rls", "b2_context", "b2_learned", "p2_learned", "pc_learned", "pct_learned", "b2_prob", "pc_prob", "pct_prob", "b2_prob_single", "b2_prob_uncal", "b2_prob_nogate"], default="b0")
    parser.add_argument("--context-model", help="Override context model path for learned-control audits.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.context_model:
        cfg.context_model_path = args.context_model
    summaries = [
        run_episode(cfg, episode=i, write_logs=True, method=args.method)
        for i in range(args.start_episode, args.start_episode + args.episodes)
    ]
    aggregate = {
        "experiment": cfg.name,
        "method": args.method,
        "episodes": args.episodes,
        "success_rate": sum(s["success"] for s in summaries) / len(summaries),
        "collision_rate": sum(s["collision"] for s in summaries) / len(summaries),
        "mean_position_rmse_m": sum(s["position_rmse_m"] for s in summaries) / len(summaries),
        "mean_final_goal_error_m": sum(s["final_goal_error_m"] for s in summaries) / len(summaries),
        "mean_minimum_obstacle_clearance_m": sum(s["minimum_obstacle_clearance_m"] for s in summaries) / len(summaries),
        "mean_control_saturation_fraction": sum(s["control_saturation_fraction"] for s in summaries) / len(summaries),
        "mean_planner_rate": sum(s["mean_planner_rate"] for s in summaries) / len(summaries),
        "mean_final_planner_progress": sum(s["final_planner_progress"] for s in summaries) / len(summaries),
        "mean_completion_time_s": sum(s["completion_time_s"] for s in summaries) / len(summaries),
        "mean_path_length_m": sum(s["path_length_m"] for s in summaries) / len(summaries),
        "mean_thrust_squared_integral_n2s": sum(s["thrust_squared_integral_n2s"] for s in summaries) / len(summaries),
        "mean_final_clearance_scale": sum(s["final_clearance_scale"] for s in summaries) / len(summaries),
        "mean_predicted_tracking_tube_m": sum(s["mean_predicted_tracking_tube_m"] for s in summaries) / len(summaries),
    }
    output = Path(cfg.output_dir) / cfg.name / args.method
    output.mkdir(parents=True, exist_ok=True)
    (output / "aggregate.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    with (output / "episode_summaries.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "episode", "seed", "success", "collision", "position_rmse_m",
            "final_goal_error_m", "minimum_obstacle_clearance_m",
            "control_saturation_fraction", "mass_scale", "wind_speed_mps",
            "motor_efficiency",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(
                {
                    "episode": summary["episode"],
                    "seed": summary["seed"],
                    "success": summary["success"],
                    "collision": summary["collision"],
                    "position_rmse_m": summary["position_rmse_m"],
                    "final_goal_error_m": summary["final_goal_error_m"],
                    "minimum_obstacle_clearance_m": summary["minimum_obstacle_clearance_m"],
                    "control_saturation_fraction": summary["control_saturation_fraction"],
                    "mass_scale": summary["task"]["mass_scale"],
                    "wind_speed_mps": sum(x * x for x in summary["task"]["wind"]) ** 0.5,
                    "motor_efficiency": summary["task"]["motor_efficiency"],
                }
            )
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
