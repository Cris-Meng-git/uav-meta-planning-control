# Meta-Learned Dynamics Adaptation for Coordinated UAV Planning and Control

This repository contains the reference implementation and frozen artifacts for
meta-learned dynamics adaptation in coordinated unmanned aerial vehicle (UAV)
trajectory planning and control.

The method infers effective mass, equivalent acceleration disturbance, and
predictive uncertainty from a causal control-response history. The controller
uses the reliability-qualified estimate for feedforward compensation, while the
planner uses the same information, tracking error, and actuator saturation to
retime the trajectory. A calibrated short-horizon tracking-error tube adjusts
obstacle clearance.

## Repository contents

- `uav_meta_benchmark/`: six-degree-of-freedom simulator, planner, controller,
  dynamics adaptor, calibration, evaluation, and logging code.
- `configs/`: configurations for the waypoint, trajectory-family, and random
  obstacle evaluations.
- `models/`: frozen probabilistic adaptors and tracking-error tube parameters.
- `data/`: task-disjoint datasets used by the released evaluation utilities.
- `audit/`: frozen aggregate results corresponding to the reported experiments.
- `tests/`: deterministic unit and integration tests.
- `figures/`: representative waypoint and three-dimensional obstacle examples.

Generated experiment logs are written to `runs/` and are not tracked by Git.

## Installation

Python 3.10 or later is required. Only NumPy is needed for the main simulator.

```bash
python -m venv .venv
```

Linux or macOS:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m unittest discover -s tests -v
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Quick example

Run one nominal flight:

```bash
python -m uav_meta_benchmark.cli --config configs/b0_nominal.json --method b0
```

## Held-out waypoint comparison

The following commands evaluate control-only probabilistic adaptation, the
reliability-gating ablation, the single-member ablation, and coordinated
planning-control adaptation on the same 20 task seeds:

```bash
python -m uav_meta_benchmark.cli --config configs/collaboration_waypoints.json --episodes 20 --method b2_prob --context-model models/probabilistic_lofo_without_waypoints_v1.npz
python -m uav_meta_benchmark.cli --config configs/collaboration_waypoints.json --episodes 20 --method b2_prob_nogate --context-model models/probabilistic_lofo_without_waypoints_v1.npz
python -m uav_meta_benchmark.cli --config configs/collaboration_waypoints.json --episodes 20 --method b2_prob_single --context-model models/probabilistic_lofo_without_waypoints_v1.npz
python -m uav_meta_benchmark.cli --config configs/collaboration_waypoints.json --episodes 20 --method pc_prob --context-model models/probabilistic_lofo_without_waypoints_v1.npz
```

## Paired three-dimensional obstacle evaluation

Run the three methods on the same 200 frozen task seeds:

```bash
python -m uav_meta_benchmark.cli --config configs/probabilistic_safety_confirmation_id.json --episodes 200 --method b2_prob
python -m uav_meta_benchmark.cli --config configs/probabilistic_safety_confirmation_id.json --episodes 200 --method pc_prob
python -m uav_meta_benchmark.cli --config configs/probabilistic_safety_confirmation_id.json --episodes 200 --method pct_prob
```

Compare paired collision outcomes:

```bash
python -m uav_meta_benchmark.safety_compare \
  --baseline runs/probabilistic_safety_confirmation/id_random_obstacles/b2_prob/episode_summaries.csv \
  --candidate runs/probabilistic_safety_confirmation/id_random_obstacles/pct_prob/episode_summaries.csv \
  --output audit/reproduced_b2_vs_pct.json
```

## Reproducibility notes

- Data are split by complete flight task rather than by individual timesteps.
- Compared methods use paired seeds and identical disturbance realizations.
- Model weights, calibration parameters, planner gains, and controller gains are
  frozen before final evaluation.
- The released results characterize the stated simulation distributions and do
  not constitute a formal safety guarantee for a physical aircraft.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the experiment-to-artifact map.

## Citation

Meng, Q., Yang, H., Jiang, B., Tang, Q., & Zhang, X. (2026).
Embodied Fault-Tolerant Planning and Control for UAVs with Unknown Faults:
A Meta-Learning Approach. *Low-Altitude Vehicle Dynamics and Control*.
https://doi.org/10.47852/bonviewLVDC620212096

