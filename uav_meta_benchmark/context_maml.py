from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .context_model import NumpyContextMLP


def forward(params: list[np.ndarray], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w1, b1, w2, b2 = params
    hidden = np.tanh(x @ w1 + b1)
    return hidden @ w2 + b2, hidden


def gradients(params: list[np.ndarray], x: np.ndarray, y: np.ndarray) -> tuple[list[np.ndarray], float]:
    prediction, hidden = forward(params, x)
    error = prediction - y
    grad_prediction = 2.0 * error / max(len(x), 1)
    w1, _, w2, _ = params
    grad_w2 = hidden.T @ grad_prediction
    grad_b2 = grad_prediction.sum(axis=0)
    grad_hidden = (grad_prediction @ w2.T) * (1.0 - hidden**2)
    grad_w1 = x.T @ grad_hidden
    grad_b1 = grad_hidden.sum(axis=0)
    return [grad_w1, grad_b1, grad_w2, grad_b2], float(np.mean(error**2))


def adapted_parameters(
    initialization: list[np.ndarray],
    support_x: np.ndarray,
    support_y: np.ndarray,
    steps: int,
    learning_rate: float,
) -> list[np.ndarray]:
    params = [p.copy() for p in initialization]
    for _ in range(steps):
        grads, _ = gradients(params, support_x, support_y)
        for parameter, grad in zip(params, grads):
            parameter -= learning_rate * np.clip(grad, -5.0, 5.0)
    return params


def evaluate(
    initialization: list[np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    episodes: np.ndarray,
    task_ids: np.ndarray,
    shots: int,
    inner_steps: int,
    inner_lr: float,
    y_std: np.ndarray,
) -> dict:
    squared_physical_errors = []
    normalized_losses = []
    for task in task_ids:
        index = np.flatnonzero(episodes == task)
        support_count = min(shots, max(0, len(index) // 2))
        if support_count:
            params = adapted_parameters(initialization, x[index[:support_count]], y[index[:support_count]], inner_steps, inner_lr)
            query = index[support_count:]
        else:
            params = [p.copy() for p in initialization]
            query = index
        prediction, _ = forward(params, x[query])
        error = prediction - y[query]
        normalized_losses.append(np.mean(error**2))
        squared_physical_errors.append((error * y_std) ** 2)
    physical = np.concatenate(squared_physical_errors, axis=0)
    rmse = np.sqrt(np.mean(physical, axis=0))
    return {
        "shots": shots,
        "normalized_mse": float(np.mean(normalized_losses)),
        "rmse": {
            "effective_mass": float(rmse[0]),
            "bias_x": float(rmse[1]),
            "bias_y": float(rmse[2]),
            "bias_z": float(rmse[3]),
        },
    }


def train_maml(
    dataset_path: Path,
    output_path: Path,
    meta_iterations: int = 1800,
    hidden_dim: int = 32,
    support_shots: int = 10,
    inner_steps: int = 3,
    inner_lr: float = 0.03,
    meta_lr: float = 8e-4,
    seed: int = 17,
) -> dict:
    data = np.load(dataset_path)
    raw_x = data["features"].astype(np.float64)
    raw_y = data["labels"].astype(np.float64)
    episodes = data["episode_ids"]
    task_ids = np.unique(episodes)
    split = int(round(0.8 * len(task_ids)))
    train_tasks, validation_tasks = task_ids[:split], task_ids[split:]
    train_mask = np.isin(episodes, train_tasks)
    x_mean, x_std = raw_x[train_mask].mean(axis=0), raw_x[train_mask].std(axis=0) + 1e-6
    y_mean, y_std = raw_y[train_mask].mean(axis=0), raw_y[train_mask].std(axis=0) + 1e-6
    x = np.clip((raw_x - x_mean) / x_std, -8.0, 8.0)
    y = (raw_y - y_mean) / y_std
    rng = np.random.default_rng(seed)
    model = NumpyContextMLP(x.shape[1], hidden_dim, y.shape[1], rng)
    params = model.parameters()
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    best = None
    best_loss = float("inf")
    history = []

    for iteration in range(1, meta_iterations + 1):
        task = int(rng.choice(train_tasks))
        index = np.flatnonzero(episodes == task)
        support = rng.choice(index[: max(len(index) // 2, support_shots)], size=support_shots, replace=False)
        query_pool = index[len(index) // 2 :]
        query = rng.choice(query_pool, size=min(32, len(query_pool)), replace=False)
        adapted = adapted_parameters(params, x[support], y[support], inner_steps, inner_lr)
        meta_grads, _ = gradients(adapted, x[query], y[query])
        for i, (parameter, grad) in enumerate(zip(params, meta_grads)):
            grad = np.clip(grad, -5.0, 5.0)
            first[i] = beta1 * first[i] + (1.0 - beta1) * grad
            second[i] = beta2 * second[i] + (1.0 - beta2) * grad**2
            m_hat = first[i] / (1.0 - beta1**iteration)
            v_hat = second[i] / (1.0 - beta2**iteration)
            parameter -= meta_lr * m_hat / (np.sqrt(v_hat) + eps)
        if iteration % 50 == 0 or iteration == meta_iterations:
            validation = evaluate(params, x, y, episodes, validation_tasks, support_shots, inner_steps, inner_lr, y_std)
            history.append({"iteration": iteration, "validation_normalized_mse": validation["normalized_mse"]})
            if validation["normalized_mse"] < best_loss:
                best_loss = validation["normalized_mse"]
                best = [p.copy() for p in params]
    for parameter, saved in zip(params, best):
        parameter[...] = saved
    adaptation_curve = [
        evaluate(params, x, y, episodes, validation_tasks, shots, inner_steps, inner_lr, y_std)
        for shots in [0, 1, 5, 10]
    ]
    report = {
        "algorithm": "first_order_maml",
        "train_tasks": int(len(train_tasks)),
        "validation_tasks": int(len(validation_tasks)),
        "meta_iterations": meta_iterations,
        "support_shots_during_training": support_shots,
        "inner_steps": inner_steps,
        "inner_learning_rate": inner_lr,
        "best_validation_normalized_mse": best_loss,
        "adaptation_curve": adaptation_curve,
        "history": history,
        "deployment_warning": "Evaluation adaptation uses simulator context labels. Closed-loop deployment requires replacing this inner loss with an online self-supervised dynamics-prediction loss.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    residual_variance = np.ones(4) * best_loss
    np.savez_compressed(
        output_path,
        w1=params[0], b1=params[1], w2=params[2], b2=params[3],
        x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std,
        residual_variance=residual_variance,
        feature_dimension=np.asarray(x.shape[1]), window=data["window"], dt=data["dt"],
        inner_steps=np.asarray(inner_steps), inner_lr=np.asarray(inner_lr),
    )
    output_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))
    return report


def evaluate_supervised_finetuning(
    dataset_path: Path,
    supervised_path: Path,
    output_path: Path,
    inner_steps: int,
    inner_lr: float,
) -> dict:
    data = np.load(dataset_path)
    model = np.load(supervised_path)
    episodes = data["episode_ids"]
    tasks = np.unique(episodes)
    split = int(round(0.8 * len(tasks)))
    validation_tasks = tasks[split:]
    x = np.clip((data["features"] - model["x_mean"]) / model["x_std"], -8.0, 8.0)
    y = (data["labels"] - model["y_mean"]) / model["y_std"]
    params = [model["w1"].copy(), model["b1"].copy(), model["w2"].copy(), model["b2"].copy()]
    curve = [evaluate(params, x, y, episodes, validation_tasks, shots, inner_steps, inner_lr, model["y_std"]) for shots in [0, 1, 5, 10]]
    report = {"algorithm": "supervised_initialization_plus_gradient_finetuning", "adaptation_curve": curve}
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--supervised-model")
    parser.add_argument("--iterations", type=int, default=1800)
    parser.add_argument("--inner-lr", type=float, default=0.03)
    parser.add_argument("--inner-steps", type=int, default=3)
    parser.add_argument("--support-shots", type=int, default=10)
    args = parser.parse_args()
    output = Path(args.output)
    train_maml(
        Path(args.dataset), output, meta_iterations=args.iterations,
        support_shots=args.support_shots, inner_steps=args.inner_steps, inner_lr=args.inner_lr,
    )
    if args.supervised_model:
        evaluate_supervised_finetuning(
            Path(args.dataset), Path(args.supervised_model), output.with_name(output.stem + "_supervised_comparison.json"),
            args.inner_steps, args.inner_lr,
        )


if __name__ == "__main__":
    main()
