from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .context_model import NumpyContextMLP
from .context_maml import forward, gradients


def adapt_head(
    params: list[np.ndarray], x: np.ndarray, y: np.ndarray, steps: int, learning_rate: float
) -> list[np.ndarray]:
    adapted = [p.copy() for p in params]
    for _ in range(steps):
        grads, _ = gradients(adapted, x, y)
        adapted[2] -= learning_rate * np.clip(grads[2], -5.0, 5.0)
        adapted[3] -= learning_rate * np.clip(grads[3], -5.0, 5.0)
    return adapted


def evaluate(
    params: list[np.ndarray], x: np.ndarray, y: np.ndarray, task_ids: np.ndarray,
    evaluation_tasks: np.ndarray, shots: int, inner_steps: int, inner_lr: float, y_std: np.ndarray,
) -> dict:
    errors, normalized = [], []
    for task in evaluation_tasks:
        index = np.flatnonzero(task_ids == task)
        support_count = min(shots, len(index) // 2)
        adapted = adapt_head(params, x[index[:support_count]], y[index[:support_count]], inner_steps, inner_lr) if support_count else [p.copy() for p in params]
        query = index[support_count:]
        prediction, _ = forward(adapted, x[query])
        error = prediction - y[query]
        normalized.append(np.mean(error**2))
        errors.append((error * y_std) ** 2)
    physical_rmse = np.sqrt(np.mean(np.concatenate(errors, axis=0), axis=0))
    return {
        "shots": shots,
        "normalized_mse": float(np.mean(normalized)),
        "residual_acceleration_rmse": {
            "x": float(physical_rmse[0]), "y": float(physical_rmse[1]), "z": float(physical_rmse[2]),
            "norm": float(np.linalg.norm(physical_rmse)),
        },
    }


def train(
    dataset_path: Path, output_path: Path, iterations: int = 3000, hidden_dim: int = 32,
    shots: int = 10, inner_steps: int = 3, inner_lr: float = 0.02, meta_lr: float = 8e-4,
    seed: int = 29,
) -> dict:
    data = np.load(dataset_path)
    raw_x, raw_y = data["features"].astype(float), data["targets"].astype(float)
    episode_ids, task_ids = data["episode_ids"], data["task_ids"]
    episodes = np.unique(episode_ids)
    split = int(round(0.8 * len(episodes)))
    train_episodes, validation_episodes = episodes[:split], episodes[split:]
    train_tasks = np.unique(task_ids[np.isin(episode_ids, train_episodes)])
    validation_tasks = np.unique(task_ids[np.isin(episode_ids, validation_episodes)])
    train_mask = np.isin(episode_ids, train_episodes)
    x_mean, x_std = raw_x[train_mask].mean(axis=0), raw_x[train_mask].std(axis=0) + 1e-6
    y_mean, y_std = raw_y[train_mask].mean(axis=0), raw_y[train_mask].std(axis=0) + 1e-6
    x = np.clip((raw_x - x_mean) / x_std, -8.0, 8.0)
    y = (raw_y - y_mean) / y_std
    rng = np.random.default_rng(seed)
    model = NumpyContextMLP(x.shape[1], hidden_dim, y.shape[1], rng)
    params = model.parameters()
    first, second = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    best, best_loss, history = None, float("inf"), []

    for iteration in range(1, iterations + 1):
        task = int(rng.choice(train_tasks))
        index = np.flatnonzero(task_ids == task)
        support_pool = index[: max(len(index) // 2, shots)]
        support = rng.choice(support_pool, size=min(shots, len(support_pool)), replace=False)
        query_pool = index[len(index) // 2 :]
        query = rng.choice(query_pool, size=min(32, len(query_pool)), replace=False)
        adapted = adapt_head(params, x[support], y[support], inner_steps, inner_lr)
        meta_grads, _ = gradients(adapted, x[query], y[query])
        for i, (parameter, grad) in enumerate(zip(params, meta_grads)):
            grad = np.clip(grad, -5.0, 5.0)
            first[i] = beta1 * first[i] + (1.0 - beta1) * grad
            second[i] = beta2 * second[i] + (1.0 - beta2) * grad**2
            m_hat = first[i] / (1.0 - beta1**iteration)
            v_hat = second[i] / (1.0 - beta2**iteration)
            parameter -= meta_lr * m_hat / (np.sqrt(v_hat) + eps)
        if iteration % 100 == 0 or iteration == iterations:
            result = evaluate(params, x, y, task_ids, validation_tasks, shots, inner_steps, inner_lr, y_std)
            history.append({"iteration": iteration, "mse": result["normalized_mse"]})
            if result["normalized_mse"] < best_loss:
                best_loss, best = result["normalized_mse"], [p.copy() for p in params]
    for parameter, value in zip(params, best):
        parameter[...] = value
    curve = [evaluate(params, x, y, task_ids, validation_tasks, k, inner_steps, inner_lr, y_std) for k in [0, 1, 5, 10]]

    # Strong non-meta baseline: train the identical network on pooled train samples.
    pooled = NumpyContextMLP(x.shape[1], hidden_dim, y.shape[1], np.random.default_rng(seed))
    pooled_params = pooled.parameters()
    pooled_first, pooled_second = [np.zeros_like(p) for p in pooled_params], [np.zeros_like(p) for p in pooled_params]
    train_index = np.flatnonzero(train_mask)
    step = 0
    for _ in range(120):
        rng.shuffle(train_index)
        for start in range(0, len(train_index), 256):
            batch = train_index[start:start+256]
            grads, _ = gradients(pooled_params, x[batch], y[batch])
            step += 1
            for i, (parameter, grad) in enumerate(zip(pooled_params, grads)):
                pooled_first[i] = beta1 * pooled_first[i] + (1-beta1)*grad
                pooled_second[i] = beta2 * pooled_second[i] + (1-beta2)*grad**2
                parameter -= 0.002 * (pooled_first[i]/(1-beta1**step)) / (np.sqrt(pooled_second[i]/(1-beta2**step))+eps)
    pooled_curve = [evaluate(pooled_params, x, y, task_ids, validation_tasks, k, inner_steps, inner_lr, y_std) for k in [0, 1, 5, 10]]
    report = {
        "algorithm": "ANIL_first_order_self_supervised_dynamics",
        "train_episodes": int(len(train_episodes)), "validation_episodes": int(len(validation_episodes)),
        "train_local_tasks": int(len(train_tasks)), "validation_local_tasks": int(len(validation_tasks)),
        "iterations": iterations, "inner_steps": inner_steps, "inner_lr": inner_lr,
        "anil_curve": curve, "pooled_supervised_curve": pooled_curve, "history": history,
        "deployment_note": "The target is computed from future observed state transitions and nominal dynamics; no mass, wind, or motor-efficiency labels are used.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path, w1=params[0], b1=params[1], w2=params[2], b2=params[3],
        pooled_w1=pooled_params[0], pooled_b1=pooled_params[1],
        pooled_w2=pooled_params[2], pooled_b2=pooled_params[3],
        x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std,
        residual_variance=np.asarray([best_loss] * 3), window=data["window"], horizon=data["horizon"],
        inner_steps=np.asarray(inner_steps), inner_lr=np.asarray(inner_lr),
    )
    output_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "history"}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--iterations", type=int, default=3000)
    args = parser.parse_args()
    train(Path(args.dataset), Path(args.output), iterations=args.iterations)


if __name__ == "__main__":
    main()
