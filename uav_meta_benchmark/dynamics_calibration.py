from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def encode(w1: np.ndarray, b1: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.tanh(x @ w1 + b1)


def head_gradients(head: list[np.ndarray], hidden: np.ndarray, target: np.ndarray) -> tuple[list[np.ndarray], float]:
    w, b = head
    prediction = hidden @ w + b
    error = prediction - target
    grad = 2.0 * error / max(len(hidden), 1)
    return [hidden.T @ grad, grad.sum(axis=0)], float(np.mean(error**2))


def adapt_head(
    head: list[np.ndarray], hidden: np.ndarray, target: np.ndarray, steps: int, learning_rate: float
) -> list[np.ndarray]:
    adapted = [p.copy() for p in head]
    for _ in range(steps):
        grads, _ = head_gradients(adapted, hidden, target)
        for parameter, grad in zip(adapted, grads):
            parameter -= learning_rate * np.clip(grad, -5.0, 5.0)
    return adapted


def evaluate_curve(
    encoder: tuple[np.ndarray, np.ndarray], head: list[np.ndarray], x: np.ndarray, y: np.ndarray,
    task_ids: np.ndarray, y_std: np.ndarray, inner_steps: int, inner_lr: float,
) -> list[dict]:
    hidden = encode(*encoder, x)
    tasks = np.unique(task_ids)
    curve = []
    for shots in [0, 1, 5, 10, 20]:
        squared, normalized = [], []
        for task in tasks:
            index = np.flatnonzero(task_ids == task)
            support_count = min(shots, len(index) // 2)
            adapted = adapt_head(head, hidden[index[:support_count]], y[index[:support_count]], inner_steps, inner_lr) if support_count else [p.copy() for p in head]
            query = index[support_count:]
            error = hidden[query] @ adapted[0] + adapted[1] - y[query]
            normalized.append(np.mean(error**2))
            squared.append((error * y_std) ** 2)
        rmse = np.sqrt(np.mean(np.concatenate(squared, axis=0), axis=0))
        curve.append({
            "shots": shots, "normalized_mse": float(np.mean(normalized)),
            "rmse": {"x": float(rmse[0]), "y": float(rmse[1]), "z": float(rmse[2]), "norm": float(np.linalg.norm(rmse))},
        })
    return curve


def run(
    train_dataset: Path, ood_dataset: Path, pretrained_path: Path, output_path: Path,
    iterations: int = 2500, shots: int = 10, inner_steps: int = 3,
    inner_lr: float = 0.005, meta_lr: float = 5e-4, seed: int = 37,
) -> dict:
    train = np.load(train_dataset)
    ood = np.load(ood_dataset)
    pretrained = np.load(pretrained_path)
    x_mean, x_std = pretrained["x_mean"], pretrained["x_std"]
    y_mean, y_std = pretrained["y_mean"], pretrained["y_std"]
    train_x = np.clip((train["features"] - x_mean) / x_std, -8.0, 8.0)
    train_y = (train["targets"] - y_mean) / y_std
    ood_x = np.clip((ood["features"] - x_mean) / x_std, -8.0, 8.0)
    ood_y = (ood["targets"] - y_mean) / y_std
    encoder = (pretrained["pooled_w1"].copy(), pretrained["pooled_b1"].copy())
    pooled_head = [pretrained["pooled_w2"].copy(), pretrained["pooled_b2"].copy()]
    meta_head = [p.copy() for p in pooled_head]
    hidden = encode(*encoder, train_x)
    episode_ids, task_ids = train["episode_ids"], train["task_ids"]
    episodes = np.unique(episode_ids)
    split = int(round(0.8 * len(episodes)))
    meta_tasks = np.unique(task_ids[np.isin(episode_ids, episodes[:split])])
    validation_tasks = np.unique(task_ids[np.isin(episode_ids, episodes[split:])])
    rng = np.random.default_rng(seed)
    first, second = [np.zeros_like(p) for p in meta_head], [np.zeros_like(p) for p in meta_head]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    best, best_loss, history = None, float("inf"), []
    for iteration in range(1, iterations + 1):
        task = int(rng.choice(meta_tasks))
        index = np.flatnonzero(task_ids == task)
        support_pool = index[: max(len(index) // 2, shots)]
        support = rng.choice(support_pool, size=min(shots, len(support_pool)), replace=False)
        query_pool = index[len(index) // 2 :]
        query = rng.choice(query_pool, size=min(32, len(query_pool)), replace=False)
        adapted = adapt_head(meta_head, hidden[support], train_y[support], inner_steps, inner_lr)
        grads, _ = head_gradients(adapted, hidden[query], train_y[query])
        for i, (parameter, grad) in enumerate(zip(meta_head, grads)):
            grad = np.clip(grad, -5.0, 5.0)
            first[i] = beta1 * first[i] + (1.0-beta1)*grad
            second[i] = beta2 * second[i] + (1.0-beta2)*grad**2
            parameter -= meta_lr * (first[i]/(1-beta1**iteration)) / (np.sqrt(second[i]/(1-beta2**iteration))+eps)
        if iteration % 100 == 0:
            validation_mask = np.isin(task_ids, validation_tasks)
            validation_curve = evaluate_curve(
                encoder, meta_head, train_x[validation_mask], train_y[validation_mask],
                task_ids[validation_mask], y_std, inner_steps, inner_lr,
            )
            validation_loss = next(row["normalized_mse"] for row in validation_curve if row["shots"] == shots)
            history.append({"iteration": iteration, "validation_mse": validation_loss})
            if validation_loss < best_loss:
                best_loss, best = validation_loss, [p.copy() for p in meta_head]
    meta_head = best
    ood_tasks = ood["task_ids"]
    report = {
        "algorithm": "supervised_encoder_plus_meta_calibration_head",
        "meta_train_local_tasks": int(len(meta_tasks)),
        "meta_validation_local_tasks": int(len(validation_tasks)),
        "ood_local_tasks": int(len(np.unique(ood_tasks))),
        "inner_steps": inner_steps, "inner_lr": inner_lr, "iterations": iterations,
        "ood_pooled_head_curve": evaluate_curve(encoder, pooled_head, ood_x, ood_y, ood_tasks, y_std, inner_steps, inner_lr),
        "ood_meta_calibration_curve": evaluate_curve(encoder, meta_head, ood_x, ood_y, ood_tasks, y_std, inner_steps, inner_lr),
        "best_in_distribution_validation_mse": best_loss,
        "history": history,
        "deployment_note": "Support targets use future observed transitions and nominal dynamics only; adaptation is causal after the prediction horizon elapses.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path, encoder_w=encoder[0], encoder_b=encoder[1],
        head_w=meta_head[0], head_b=meta_head[1], pooled_head_w=pooled_head[0], pooled_head_b=pooled_head[1],
        x_mean=x_mean, x_std=x_std, y_mean=y_mean, y_std=y_std,
        inner_steps=np.asarray(inner_steps), inner_lr=np.asarray(inner_lr),
    )
    output_path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k != "history"}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dataset", required=True)
    parser.add_argument("--ood-dataset", required=True)
    parser.add_argument("--pretrained", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--iterations", type=int, default=2500)
    parser.add_argument("--inner-lr", type=float, default=0.005)
    args = parser.parse_args()
    run(
        Path(args.train_dataset), Path(args.ood_dataset), Path(args.pretrained), Path(args.output),
        iterations=args.iterations, inner_lr=args.inner_lr,
    )


if __name__ == "__main__":
    main()
