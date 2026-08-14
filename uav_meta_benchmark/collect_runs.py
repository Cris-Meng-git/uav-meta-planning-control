from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def collect(root: Path) -> dict:
    files = sorted(root.glob("episode_*/summary.json"))
    if not files:
        raise FileNotFoundError(f"No episode summaries below {root}")
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    expected = list(range(len(summaries)))
    actual = [int(summary["episode"]) for summary in summaries]
    if actual != expected:
        raise ValueError(f"Episodes are incomplete or non-contiguous: {actual[:3]}...{actual[-3:]}")
    means = {
        "mean_position_rmse_m": "position_rmse_m",
        "mean_final_goal_error_m": "final_goal_error_m",
        "mean_minimum_obstacle_clearance_m": "minimum_obstacle_clearance_m",
        "mean_control_saturation_fraction": "control_saturation_fraction",
        "mean_planner_rate": "mean_planner_rate",
        "mean_final_planner_progress": "final_planner_progress",
        "mean_completion_time_s": "completion_time_s",
        "mean_path_length_m": "path_length_m",
        "mean_thrust_squared_integral_n2s": "thrust_squared_integral_n2s",
        "mean_final_clearance_scale": "final_clearance_scale",
        "mean_predicted_tracking_tube_m": "mean_predicted_tracking_tube_m",
    }
    aggregate = {
        "experiment": summaries[0]["experiment"],
        "method": summaries[0]["method"],
        "episodes": len(summaries),
        "success_rate": sum(s["success"] for s in summaries) / len(summaries),
        "collision_rate": sum(s["collision"] for s in summaries) / len(summaries),
    }
    aggregate.update({name: sum(s[key] for s in summaries) / len(summaries) for name, key in means.items()})
    (root / "aggregate.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    fields = [
        "episode", "seed", "success", "collision", "position_rmse_m",
        "final_goal_error_m", "minimum_obstacle_clearance_m",
        "control_saturation_fraction", "mass_scale", "wind_speed_mps", "motor_efficiency",
    ]
    with (root / "episode_summaries.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            task = summary["task"]
            writer.writerow({
                "episode": summary["episode"], "seed": summary["seed"],
                "success": summary["success"], "collision": summary["collision"],
                "position_rmse_m": summary["position_rmse_m"],
                "final_goal_error_m": summary["final_goal_error_m"],
                "minimum_obstacle_clearance_m": summary["minimum_obstacle_clearance_m"],
                "control_saturation_fraction": summary["control_saturation_fraction"],
                "mass_scale": task["mass_scale"],
                "wind_speed_mps": sum(x*x for x in task["wind"])**0.5,
                "motor_efficiency": task["motor_efficiency"],
            })
    print(json.dumps(aggregate, indent=2))
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    collect(Path(args.root))


if __name__ == "__main__":
    main()
