# Reproducibility guide

Run all commands from the repository root after installing the package as
described in `README.md`.

## Evaluation map

| Evaluation | Configuration | Methods | Frozen artifact |
|---|---|---|---|
| Held-out waypoint tasks | `configs/collaboration_waypoints.json` | `b2_prob`, `b2_prob_nogate`, `b2_prob_single`, `pc_prob` | `models/probabilistic_lofo_without_waypoints_v1.npz` |
| Paired random-obstacle tasks | `configs/probabilistic_safety_confirmation_id.json` | `b2_prob`, `pc_prob`, `pct_prob` | `models/probabilistic_lofo_without_point_to_point_v1.npz`, `models/probabilistic_tracking_tube_v2.npz` |
| Trajectory-family holdout | `configs/trajectory_train_*.json`, `configs/trajectory_test_figure_eight.json` | probabilistic adaptor evaluation | `data/lofo_without_*.npz` |
| Parameter-range shift diagnostic | released audit utility | probabilistic adaptor evaluation | `data/probabilistic_ood_windows.npz` |

## Output structure

Each simulated episode writes a configuration snapshot, a trajectory CSV, and
an episode summary below `runs/<experiment>/<method>/`. Each multi-episode call
also writes `aggregate.json` and `episode_summaries.csv`.

## Integrity checklist

1. Record the Git commit, Python version, and NumPy version.
2. Do not retrain or recalibrate the supplied models before final evaluation.
3. Use identical episode ranges when comparing methods.
4. Treat complete tasks, rather than controller timesteps, as statistical units.
5. Keep generated `runs/` directories separate when changing code or settings.

