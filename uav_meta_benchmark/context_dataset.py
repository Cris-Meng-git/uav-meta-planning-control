from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .context_features import window_features


STATE_COLUMNS = [
    "obs_px", "obs_py", "obs_pz", "obs_vx", "obs_vy", "obs_vz",
    "obs_qw", "obs_qx", "obs_qy", "obs_qz", "obs_wx", "obs_wy", "obs_wz",
]
CONTROL_COLUMNS = ["thrust", "tau_x", "tau_y", "tau_z"]
LABEL_COLUMNS = ["true_effective_mass", "true_bias_x", "true_bias_y", "true_bias_z"]


def load_episode(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_dataset(root: Path | list[Path], output: Path, window: int = 30, stride: int = 10, dt: float = 0.01) -> None:
    features, labels, episode_ids, family_ids = [], [], [], []
    roots = [root] if isinstance(root, Path) else root
    files = sorted({path for item in roots for path in item.glob("**/episode_*/trajectory.csv")})
    if not files:
        raise FileNotFoundError(f"No episode trajectories found under {root}")
    for episode_index, path in enumerate(files):
        family = path.parents[2].name
        rows = load_episode(path)
        states = np.asarray([[float(row[c]) for c in STATE_COLUMNS] for row in rows])
        controls = np.asarray([[float(row[c]) for c in CONTROL_COLUMNS] for row in rows])
        targets = np.asarray([[float(row[c]) for c in LABEL_COLUMNS] for row in rows])
        for end in range(window, len(rows), stride):
            features.append(window_features(states[end-window:end+1], controls[end-window:end], dt))
            labels.append(targets[end])
            episode_ids.append(episode_index)
            family_ids.append(family)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        features=np.asarray(features),
        labels=np.asarray(labels),
        episode_ids=np.asarray(episode_ids),
        family_ids=np.asarray(family_ids),
        source_files=np.asarray([str(p) for p in files]),
        source_families=np.asarray([p.parents[2].name for p in files]),
        window=np.asarray(window),
        stride=np.asarray(stride),
        dt=np.asarray(dt),
    )
    print({"episodes": len(files), "samples": len(features), "features": len(features[0]), "output": str(output)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, action="append")
    parser.add_argument("--output", required=True)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--dt", type=float, default=0.01)
    args = parser.parse_args()
    build_dataset([Path(root) for root in args.root], Path(args.output), args.window, args.stride, args.dt)


if __name__ == "__main__":
    main()
