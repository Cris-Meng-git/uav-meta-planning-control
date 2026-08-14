from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .context_maml import forward, gradients
from .context_model import NumpyContextMLP


FEATURE_SETS = {
    "full_history": list(range(35)),
    "position_only": [0, 1, 2],
    "current_kinematics_proxy": [0, 1, 2, 6, 7, 8, 15, 16, 17],
    "history_without_control": list(range(0, 21)) + [32, 33, 34],
    "control_response_without_absolute_position": list(range(3, 35)),
    "control_only": list(range(21, 32)),
}


def train_and_evaluate(
    raw_x: np.ndarray, raw_y: np.ndarray, train_mask: np.ndarray,
    validation_mask: np.ndarray, columns: list[int], seed: int,
) -> dict:
    selected = raw_x[:, columns]
    x_mean, x_std = selected[train_mask].mean(axis=0), selected[train_mask].std(axis=0) + 1e-6
    y_mean, y_std = raw_y[train_mask].mean(axis=0), raw_y[train_mask].std(axis=0) + 1e-6
    x = np.clip((selected - x_mean) / x_std, -8.0, 8.0)
    y = (raw_y - y_mean) / y_std
    rng = np.random.default_rng(seed)
    model = NumpyContextMLP(len(columns), 32, raw_y.shape[1], rng)
    params = model.parameters()
    first, second = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    beta1, beta2, eps, step = 0.9, 0.999, 1e-8, 0
    index = np.flatnonzero(train_mask)
    for _ in range(160):
        rng.shuffle(index)
        for start in range(0, len(index), 256):
            batch = index[start:start+256]
            grads, _ = gradients(params, x[batch], y[batch])
            step += 1
            for i, (parameter, grad) in enumerate(zip(params, grads)):
                first[i] = beta1 * first[i] + (1-beta1)*grad
                second[i] = beta2 * second[i] + (1-beta2)*grad**2
                parameter -= 0.002 * (first[i]/(1-beta1**step)) / (np.sqrt(second[i]/(1-beta2**step))+eps)
    prediction, _ = forward(params, x[validation_mask])
    error = (prediction - y[validation_mask]) * y_std
    rmse = np.sqrt(np.mean(error**2, axis=0))
    return {
        "feature_count": len(columns),
        "validation_rmse": {
            "effective_mass": float(rmse[0]), "bias_x": float(rmse[1]),
            "bias_y": float(rmse[2]), "bias_z": float(rmse[3]),
        },
        "normalized_mse": float(np.mean((prediction - y[validation_mask])**2)),
    }


def run(dataset: Path, output: Path) -> dict:
    data = np.load(dataset)
    episodes = np.unique(data["episode_ids"])
    split = int(round(0.8 * len(episodes)))
    train_mask = np.isin(data["episode_ids"], episodes[:split])
    validation_mask = ~train_mask
    results = {
        name: train_and_evaluate(data["features"], data["labels"], train_mask, validation_mask, columns, 101 + i)
        for i, (name, columns) in enumerate(FEATURE_SETS.items())
    }
    full = results["full_history"]["normalized_mse"]
    for value in results.values():
        value["relative_mse_vs_full"] = value["normalized_mse"] / full
    report = {
        "train_episodes": int(split), "validation_episodes": int(len(episodes)-split),
        "feature_definition": FEATURE_SETS, "results": results,
        "interpretation": "A shortcut is concerning if it approaches full-history performance despite omitting causal history or control-response information.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(Path(args.dataset), Path(args.output))


if __name__ == "__main__":
    main()
