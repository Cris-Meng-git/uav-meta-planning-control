from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


class NumpyContextMLP:
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, rng: np.random.Generator):
        self.w1 = rng.normal(0.0, np.sqrt(2.0 / input_dim), size=(input_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.w2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, output_dim))
        self.b2 = np.zeros(output_dim)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = np.tanh(x @ self.w1 + self.b1)
        return hidden @ self.w2 + self.b2, hidden

    def parameters(self) -> list[np.ndarray]:
        return [self.w1, self.b1, self.w2, self.b2]


def train(dataset: Path, output: Path, epochs: int = 160, hidden_dim: int = 32, seed: int = 11) -> dict:
    data = np.load(dataset)
    x = data["features"].astype(np.float64)
    y = data["labels"].astype(np.float64)
    episodes = data["episode_ids"]
    unique_episodes = np.unique(episodes)
    rng = np.random.default_rng(seed)
    if "family_ids" in data:
        episode_families = {
            int(episode): str(data["family_ids"][np.flatnonzero(episodes == episode)[0]])
            for episode in unique_episodes
        }
        train_episodes: set[int] = set()
        split_by_family = {}
        for family in sorted(set(episode_families.values())):
            members = np.asarray([e for e in unique_episodes if episode_families[int(e)] == family])
            rng.shuffle(members)
            count = int(round(0.8 * len(members)))
            train_episodes.update(members[:count].tolist())
            split_by_family[family] = {"train": count, "validation": len(members) - count}
    else:
        shuffled = unique_episodes.copy()
        rng.shuffle(shuffled)
        count = int(round(0.8 * len(shuffled)))
        train_episodes = set(shuffled[:count].tolist())
        split_by_family = {"unknown": {"train": count, "validation": len(shuffled) - count}}
    train_mask = np.asarray([episode in train_episodes for episode in episodes])
    validation_mask = ~train_mask
    x_mean, x_std = x[train_mask].mean(axis=0), x[train_mask].std(axis=0) + 1e-6
    y_mean, y_std = y[train_mask].mean(axis=0), y[train_mask].std(axis=0) + 1e-6
    xn = np.clip((x - x_mean) / x_std, -8.0, 8.0)
    yn = (y - y_mean) / y_std
    model = NumpyContextMLP(x.shape[1], hidden_dim, y.shape[1], rng)
    params = model.parameters()
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    beta1, beta2, lr, eps = 0.9, 0.999, 2e-3, 1e-8
    batch_size = 256
    step = 0
    best = None
    best_validation = float("inf")
    patience = 25
    stale = 0
    train_indices = np.flatnonzero(train_mask)

    for epoch in range(epochs):
        rng.shuffle(train_indices)
        for start in range(0, len(train_indices), batch_size):
            index = train_indices[start:start + batch_size]
            xb, yb = xn[index], yn[index]
            prediction, hidden = model.forward(xb)
            grad_prediction = 2.0 * (prediction - yb) / max(len(index), 1)
            grad_w2 = hidden.T @ grad_prediction
            grad_b2 = grad_prediction.sum(axis=0)
            grad_hidden = (grad_prediction @ model.w2.T) * (1.0 - hidden**2)
            grad_w1 = xb.T @ grad_hidden
            grad_b1 = grad_hidden.sum(axis=0)
            gradients = [grad_w1, grad_b1, grad_w2, grad_b2]
            step += 1
            for i, (parameter, gradient) in enumerate(zip(params, gradients)):
                first[i] = beta1 * first[i] + (1.0 - beta1) * gradient
                second[i] = beta2 * second[i] + (1.0 - beta2) * gradient**2
                m_hat = first[i] / (1.0 - beta1**step)
                v_hat = second[i] / (1.0 - beta2**step)
                parameter -= lr * m_hat / (np.sqrt(v_hat) + eps)
        validation_prediction, _ = model.forward(xn[validation_mask])
        validation_loss = float(np.mean((validation_prediction - yn[validation_mask]) ** 2))
        if validation_loss < best_validation - 1e-5:
            best_validation = validation_loss
            best = [p.copy() for p in params]
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    for parameter, saved in zip(params, best):
        parameter[...] = saved
    prediction_normalized, _ = model.forward(xn)
    prediction = prediction_normalized * y_std + y_mean
    residual = prediction[validation_mask] - y[validation_mask]
    residual_variance = np.mean(residual**2, axis=0)
    validation_rmse = np.sqrt(residual_variance)
    report = {
        "train_episodes": int(len(train_episodes)),
        "validation_episodes": int(len(unique_episodes) - len(train_episodes)),
        "split_by_family": split_by_family,
        "train_samples": int(train_mask.sum()),
        "validation_samples": int(validation_mask.sum()),
        "epochs_completed": epoch + 1,
        "validation_normalized_mse": best_validation,
        "validation_rmse": {
            "effective_mass": float(validation_rmse[0]),
            "bias_x": float(validation_rmse[1]),
            "bias_y": float(validation_rmse[2]),
            "bias_z": float(validation_rmse[3]),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        w1=model.w1, b1=model.b1, w2=model.w2, b2=model.b2,
        x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std,
        residual_variance=residual_variance,
        feature_dimension=np.asarray(x.shape[1]),
        window=data["window"], dt=data["dt"],
    )
    output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def load_predictor(model_path: str | Path) -> dict[str, np.ndarray]:
    with np.load(model_path) as model:
        return {key: model[key].copy() for key in model.files}


def predict_loaded(model: dict[str, np.ndarray], features: np.ndarray) -> tuple[np.ndarray, float]:
    normalized = np.clip((features - model["x_mean"]) / model["x_std"], -8.0, 8.0)
    hidden = np.tanh(normalized @ model["w1"] + model["b1"])
    output = (hidden @ model["w2"] + model["b2"]) * model["y_std"] + model["y_mean"]
    out_of_distribution = float(np.mean(np.maximum(np.abs(normalized) - 3.0, 0.0) ** 2))
    uncertainty = float(np.mean(model["residual_variance"]) + out_of_distribution)
    return output, uncertainty


def predict(model_path: Path, features: np.ndarray) -> tuple[np.ndarray, float]:
    return predict_loaded(load_predictor(model_path), features)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--hidden", type=int, default=32)
    args = parser.parse_args()
    train(Path(args.dataset), Path(args.output), args.epochs, args.hidden)


if __name__ == "__main__":
    main()
