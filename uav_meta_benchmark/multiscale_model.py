from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .context_maml import forward, gradients
from .context_model import NumpyContextMLP


def fit_pooled(x: np.ndarray, y: np.ndarray, train_mask: np.ndarray, hidden: int, seed: int = 43) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    model = NumpyContextMLP(x.shape[1], hidden, y.shape[1], rng)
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
    return params


def physical_rmse(params: list[np.ndarray], x: np.ndarray, y: np.ndarray, y_std: np.ndarray) -> dict:
    prediction, _ = forward(params, x)
    error = (prediction - y) * y_std
    axis = np.sqrt(np.mean(error**2, axis=0))
    return {"x": float(axis[0]), "y": float(axis[1]), "z": float(axis[2]), "norm": float(np.linalg.norm(axis))}


def run(train_path: Path, ood_path: Path, output_path: Path) -> dict:
    train, ood = np.load(train_path), np.load(ood_path)
    episodes = np.unique(train["episode_ids"])
    split = int(round(0.8 * len(episodes)))
    train_mask = np.isin(train["episode_ids"], episodes[:split])
    validation_mask = ~train_mask
    x_mean = train["features"][train_mask].mean(axis=0)
    x_std = train["features"][train_mask].std(axis=0) + 1e-6
    y_mean = train["targets"][train_mask].mean(axis=0)
    y_std = train["targets"][train_mask].std(axis=0) + 1e-6
    x = np.clip((train["features"] - x_mean) / x_std, -8.0, 8.0)
    y = (train["targets"] - y_mean) / y_std
    ood_x = np.clip((ood["features"] - x_mean) / x_std, -8.0, 8.0)
    ood_y = (ood["targets"] - y_mean) / y_std
    params = fit_pooled(x, y, train_mask, hidden=64)
    report = {
        "model": "dual_timescale_pooled_supervised",
        "feature_dimension": int(x.shape[1]),
        "train_episodes": int(split), "validation_episodes": int(len(episodes)-split),
        "in_distribution_validation_rmse": physical_rmse(params, x[validation_mask], y[validation_mask], y_std),
        "ood_rmse": physical_rmse(params, ood_x, ood_y, y_std),
        "single_scale_ood_reference_norm": 3.0057679371677364,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path, w1=params[0], b1=params[1], w2=params[2], b2=params[3],
        x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std,
        short_window=train["short_window"], long_window=train["long_window"], horizon=train["horizon"],
    )
    output_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dataset", required=True)
    parser.add_argument("--ood-dataset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(Path(args.train_dataset), Path(args.ood_dataset), Path(args.output))


if __name__ == "__main__":
    main()
