from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .context_dataset import CONTROL_COLUMNS, STATE_COLUMNS
from .context_features import window_features
from .math3d import quat_to_rot


def build_dynamics_dataset(
    root: Path,
    output: Path,
    window: int = 30,
    horizon: int = 10,
    stride: int = 5,
    dt: float = 0.01,
    mass: float = 1.0,
    gravity: float = 9.81,
    linear_drag: float = 0.10,
) -> None:
    features, targets, episode_ids, local_task_ids, phases = [], [], [], [], []
    files = sorted(root.glob("episode_*/trajectory.csv"))
    if not files:
        raise FileNotFoundError(f"No trajectories under {root}")
    for episode, path in enumerate(files):
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        states = np.asarray([[float(row[c]) for c in STATE_COLUMNS] for row in rows])
        controls = np.asarray([[float(row[c]) for c in CONTROL_COLUMNS] for row in rows])
        transition = np.asarray([int(float(row["environment_transitioned"])) for row in rows])
        for phase in [0, 1]:
            phase_index = np.flatnonzero(transition == phase)
            if not len(phase_index):
                continue
            start, stop = int(phase_index[0]), int(phase_index[-1])
            for end in range(start + window, stop - horizon, stride):
                if transition[end] != phase or transition[end + horizon] != phase:
                    continue
                feature = window_features(states[end-window:end+1], controls[end-window:end], dt)
                measured_acceleration = (states[end + horizon, 3:6] - states[end, 3:6]) / (horizon * dt)
                thrust_vectors = [
                    controls[k, 0] * quat_to_rot(states[k, 6:10])[:, 2]
                    for k in range(end, end + horizon)
                ]
                mean_velocity = np.mean(states[end:end+horizon, 3:6], axis=0)
                nominal_acceleration = (
                    np.array([0.0, 0.0, -gravity])
                    + np.mean(thrust_vectors, axis=0) / mass
                    - linear_drag * mean_velocity / mass
                )
                residual = measured_acceleration - nominal_acceleration
                features.append(feature)
                targets.append(residual)
                episode_ids.append(episode)
                local_task_ids.append(2 * episode + phase)
                phases.append(phase)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        features=np.asarray(features), targets=np.asarray(targets),
        episode_ids=np.asarray(episode_ids), task_ids=np.asarray(local_task_ids), phases=np.asarray(phases),
        source_files=np.asarray([str(path) for path in files]), window=np.asarray(window),
        horizon=np.asarray(horizon), stride=np.asarray(stride), dt=np.asarray(dt),
    )
    print({
        "episodes": len(files), "local_tasks": len(np.unique(local_task_ids)),
        "samples": len(features), "features": len(features[0]), "output": str(output),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--stride", type=int, default=5)
    args = parser.parse_args()
    build_dynamics_dataset(Path(args.root), Path(args.output), args.window, args.horizon, args.stride)


if __name__ == "__main__":
    main()
