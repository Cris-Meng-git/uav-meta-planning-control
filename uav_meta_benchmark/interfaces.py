from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class ContextProvider:
    """Extension point for B1-B6 shared context estimators."""

    def infer(self, history: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(0), np.zeros((0, 0))


class ResidualModel:
    """Extension point for meta-learned residual dynamics."""

    def predict(self, state: np.ndarray, control: np.ndarray, context: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros_like(state), np.zeros((state.size, state.size))


@dataclass
class PlannerFeedback:
    tracking_error: float
    control_margin: float
    model_uncertainty: float
    feasible: bool
