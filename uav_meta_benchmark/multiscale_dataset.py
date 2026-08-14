from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .context_dataset import CONTROL_COLUMNS, STATE_COLUMNS
from .context_features import window_features
from .math3d import quat_to_rot


def build(
    root: Path, output: Path, short_window: int = 20, long_window: int = 100,
    horizon: int = 10, stride: int = 5, dt: float = 0.01,
) -> None:
    features, targets, episodes, tasks, phases = [], [], [], [], []
    files = sorted(root.glob("episode_*/trajectory.csv"))
    if not files:
        raise FileNotFoundError(root)
    for episode, path in enumerate(files):
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        states = np.asarray([[float(row[c]) for c in STATE_COLUMNS] for row in rows])
        controls = np.asarray([[float(row[c]) for c in CONTROL_COLUMNS] for row in rows])
        transitioned = np.asarray([int(float(row["environment_transitioned"])) for row in rows])
        for phase in [0, 1]:
            index = np.flatnonzero(transitioned == phase)
            if not len(index):
                continue
            start, stop = int(index[0]), int(index[-1])
            for end in range(start + long_window, stop - horizon, stride):
                if transitioned[end] != phase or transitioned[end + horizon] != phase:
                    continue
                short = window_features(states[end-short_window:end+1], controls[end-short_window:end], dt)
                long = window_features(states[end-long_window:end+1], controls[end-long_window:end], dt)
                feature = np.concatenate([short, long, short - long])
                measured = (states[end+horizon, 3:6] - states[end, 3:6]) / (horizon * dt)
                thrust_vectors = [controls[k, 0] * quat_to_rot(states[k, 6:10])[:, 2] for k in range(end, end+horizon)]
                mean_velocity = np.mean(states[end:end+horizon, 3:6], axis=0)
                nominal = np.array([0.0, 0.0, -9.81]) + np.mean(thrust_vectors, axis=0) - 0.10 * mean_velocity
                features.append(feature)
                targets.append(measured - nominal)
                episodes.append(episode)
                tasks.append(2 * episode + phase)
                phases.append(phase)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output, features=np.asarray(features), targets=np.asarray(targets),
        episode_ids=np.asarray(episodes), task_ids=np.asarray(tasks), phases=np.asarray(phases),
        short_window=np.asarray(short_window), long_window=np.asarray(long_window),
        horizon=np.asarray(horizon), stride=np.asarray(stride), dt=np.asarray(dt),
        source_files=np.asarray([str(path) for path in files]),
    )
    print({"episodes": len(files), "tasks": len(np.unique(tasks)), "samples": len(features), "feature_dim": len(features[0]), "output": str(output)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--short", type=int, default=20)
    parser.add_argument("--long", type=int, default=100)
    args = parser.parse_args()
    build(Path(args.root), Path(args.output), args.short, args.long)


if __name__ == "__main__":
    main()
