from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


FEATURES = [
    "position_error_norm",
    "estimator_covariance_trace",
    "estimated_effective_mass",
    "estimated_bias_norm",
    "control_saturated",
]


def _finite(value: str, fallback: float = 0.0) -> float:
    number = float(value)
    return number if np.isfinite(number) else fallback


def build_examples(root: Path, horizon_steps: int = 50, stride: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, episodes = [], [], []
    files = sorted(root.glob("episode_*/trajectory.csv"))
    if not files:
        raise FileNotFoundError(f"No trajectories below {root}")
    for episode, path in enumerate(files):
        with path.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        errors = np.asarray([float(row["position_error_norm"]) for row in rows])
        for index in range(30, len(rows) - horizon_steps, stride):
            row = rows[index]
            uncertainty = _finite(row["estimator_covariance_trace"], 25.0)
            x.append([
                float(row["position_error_norm"]),
                np.sqrt(max(uncertainty, 0.0)),
                abs(float(row["estimated_effective_mass"]) - 1.0),
                float(row["estimated_bias_norm"]),
                float(row["control_saturated"]),
            ])
            y.append(float(np.max(errors[index:index + horizon_steps + 1])))
            episodes.append(episode)
    return np.asarray(x), np.asarray(y), np.asarray(episodes)


def fit(root: Path, output: Path, quantile: float = 0.90) -> dict:
    x, y, episodes = build_examples(root)
    unique = np.unique(episodes)
    train_episodes = set(unique[: int(0.7 * len(unique))].tolist())
    calibration_episodes = set(unique[int(0.7 * len(unique)): int(0.85 * len(unique))].tolist())
    train = np.asarray([episode in train_episodes for episode in episodes])
    calibration = np.asarray([episode in calibration_episodes for episode in episodes])
    test = ~(train | calibration)
    mean, std = x[train].mean(axis=0), x[train].std(axis=0) + 1e-6
    xn = (x - mean) / std
    design = np.column_stack([np.ones(len(xn)), xn])
    weights = np.zeros(design.shape[1])
    weights[0] = np.quantile(y[train], quantile)
    for step in range(5000):
        prediction = design[train] @ weights
        residual = y[train] - prediction
        gradient = -(design[train].T @ (quantile - (residual < 0))) / train.sum()
        weights -= 0.03 / np.sqrt(1.0 + step / 200.0) * gradient
    raw_calibration = design[calibration] @ weights
    conformity = y[calibration] - raw_calibration
    correction = float(np.quantile(conformity, min(1.0, np.ceil((len(conformity) + 1) * 0.95) / len(conformity))))
    prediction = np.maximum(design @ weights + correction, 0.0)
    report = {
        "horizon_s": 0.5,
        "nominal_coverage": 0.95,
        "train_episodes": len(train_episodes),
        "calibration_episodes": len(calibration_episodes),
        "test_episodes": int(len(unique) - len(train_episodes) - len(calibration_episodes)),
        "test_coverage": float(np.mean(y[test] <= prediction[test])),
        "test_mean_width_m": float(np.mean(prediction[test])),
        "test_target_mean_m": float(np.mean(y[test])),
        "test_exceedance_mean_m": float(np.mean(np.maximum(y[test] - prediction[test], 0.0))),
        "samples": int(len(y)),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, weights=weights, x_mean=mean, x_std=std, correction=correction)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def load_predictor(model_path: str | Path) -> dict[str, np.ndarray]:
    with np.load(model_path) as model:
        return {key: model[key].copy() for key in model.files}


def predict_loaded(model: dict[str, np.ndarray], features: np.ndarray) -> float:
    normalized = (np.asarray(features) - model["x_mean"]) / model["x_std"]
    design = np.concatenate([[1.0], normalized])
    return float(max(design @ model["weights"] + model["correction"], 0.0))


def predict(model_path: str | Path, features: np.ndarray) -> float:
    return predict_loaded(load_predictor(model_path), features)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    fit(Path(args.root), Path(args.output))


if __name__ == "__main__":
    main()
