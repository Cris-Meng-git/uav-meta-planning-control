from __future__ import annotations

from dataclasses import dataclass
from collections import deque

import numpy as np

from .config import VehicleConfig
from .dynamics import unpack_state
from .math3d import quat_to_rot
from .context_features import window_features
from .context_model import load_predictor, predict_loaded
from .probabilistic_context import load as load_probabilistic, predict_components


@dataclass
class Estimate:
    effective_mass: float
    acceleration_bias: np.ndarray
    covariance_trace: float
    aleatoric_trace: float = float("nan")
    epistemic_trace: float = float("nan")


class RecursiveDynamicsEstimator:
    """RLS estimator for effective inverse mass and a constant acceleration bias.

    The measured translational acceleration is modeled as

        a - g = (efficiency / mass) * thrust * R e3 + bias.

    It deliberately uses only onboard-style state and control histories and never
    accesses the simulator's randomized ground-truth parameters.
    """

    def __init__(
        self,
        vehicle: VehicleConfig,
        forgetting_factor: float = 0.995,
        initial_covariance: float = 20.0,
        minimum_speed_for_update: float = 0.0,
        acceleration_smoothing: float = 0.90,
    ):
        self.vehicle = vehicle
        self.forgetting_factor = forgetting_factor
        self.minimum_speed_for_update = minimum_speed_for_update
        self.acceleration_smoothing = acceleration_smoothing
        self.theta = np.array([1.0 / vehicle.mass, 0.0, 0.0, 0.0])
        self.covariance = initial_covariance * np.eye(4)
        self.previous_velocity: np.ndarray | None = None
        self.previous_thrust_axis: np.ndarray | None = None
        self.previous_thrust: float | None = None
        self.filtered_acceleration: np.ndarray | None = None

    def update(self, previous_state: np.ndarray, previous_control: np.ndarray, state: np.ndarray, dt: float) -> Estimate:
        _, previous_velocity, previous_quat, _ = unpack_state(previous_state)
        _, velocity, _, _ = unpack_state(state)
        measured_acceleration = (velocity - previous_velocity) / dt
        if self.filtered_acceleration is None:
            self.filtered_acceleration = measured_acceleration
        else:
            beta = self.acceleration_smoothing
            self.filtered_acceleration = beta * self.filtered_acceleration + (1.0 - beta) * measured_acceleration
        measured_acceleration = self.filtered_acceleration
        thrust_axis = quat_to_rot(previous_quat)[:, 2]
        regressor = np.column_stack([previous_control[0] * thrust_axis, np.eye(3)])
        target = measured_acceleration - np.array([0.0, 0.0, -self.vehicle.gravity])
        if np.linalg.norm(previous_control[0] * thrust_axis) >= self.minimum_speed_for_update:
            p = self.covariance
            lam = self.forgetting_factor
            innovation_covariance = lam * np.eye(3) + regressor @ p @ regressor.T
            gain = p @ regressor.T @ np.linalg.inv(innovation_covariance)
            innovation = target - regressor @ self.theta
            self.theta = self.theta + gain @ innovation
            self.covariance = (p - gain @ regressor @ p) / lam
            self.theta[0] = np.clip(self.theta[0], 1.0 / (2.0 * self.vehicle.mass), 1.0 / (0.4 * self.vehicle.mass))
            self.theta[1:4] = np.clip(self.theta[1:4], -8.0, 8.0)
        return self.estimate()

    def estimate(self) -> Estimate:
        effective_mass = 1.0 / max(float(self.theta[0]), 1e-6)
        return Estimate(
            effective_mass=effective_mass,
            acceleration_bias=self.theta[1:4].copy(),
            covariance_trace=float(np.trace(self.covariance)),
        )


class WindowedContextEstimator:
    """Robust finite-window context estimator with uncertainty gating.

    It fits the same compact physical context as RLS, but uses multi-step
    velocity changes and averaged control directions across a history window.
    This suppresses noise amplification and exposes a residual-based confidence
    signal for safe blending with the nominal controller.
    """

    def __init__(
        self,
        vehicle: VehicleConfig,
        window_steps: int = 30,
        interval_steps: int = 5,
        ridge: float = 0.5,
        smoothing: float = 0.90,
        uncertainty_scale: float = 0.8,
    ):
        self.vehicle = vehicle
        self.window_steps = window_steps
        self.interval_steps = interval_steps
        self.ridge = ridge
        self.smoothing = smoothing
        self.uncertainty_scale = uncertainty_scale
        self.states: deque[np.ndarray] = deque(maxlen=window_steps + 1)
        self.controls: deque[np.ndarray] = deque(maxlen=window_steps)
        self.theta_prior = np.array([1.0 / vehicle.mass, 0.0, 0.0, 0.0])
        self.theta = self.theta_prior.copy()
        self.uncertainty = float("inf")

    def update(self, previous_state: np.ndarray, previous_control: np.ndarray, state: np.ndarray, dt: float) -> Estimate:
        if not self.states:
            self.states.append(previous_state.copy())
        self.controls.append(previous_control.copy())
        self.states.append(state.copy())
        if len(self.states) < self.interval_steps + 2:
            return self.estimate()
        states = list(self.states)
        controls = list(self.controls)
        regressors = []
        targets = []
        stride = self.interval_steps
        for start in range(0, len(states) - stride):
            stop = start + stride
            velocity_delta = states[stop][3:6] - states[start][3:6]
            measured_acceleration = velocity_delta / (stride * dt)
            thrust_vectors = []
            for k in range(start, stop):
                thrust_vectors.append(controls[k][0] * quat_to_rot(states[k][6:10])[:, 2])
            mean_thrust_vector = np.mean(thrust_vectors, axis=0)
            regressors.append(np.column_stack([mean_thrust_vector, np.eye(3)]))
            targets.append(measured_acceleration - np.array([0.0, 0.0, -self.vehicle.gravity]))
        design = np.vstack(regressors)
        target = np.concatenate(targets)
        regularizer = self.ridge * np.eye(4)
        theta_raw = np.linalg.solve(
            design.T @ design + regularizer,
            design.T @ target + regularizer @ self.theta_prior,
        )
        theta_raw[0] = np.clip(theta_raw[0], 1.0 / (1.7 * self.vehicle.mass), 1.0 / (0.55 * self.vehicle.mass))
        theta_raw[1:4] = np.clip(theta_raw[1:4], -4.0, 4.0)
        residual = target - design @ theta_raw
        residual_variance = float(np.mean(residual**2))
        information = design.T @ design + regularizer
        parameter_variance = residual_variance * float(np.trace(np.linalg.inv(information)))
        self.uncertainty = residual_variance + parameter_variance
        confidence = float(np.exp(-self.uncertainty / self.uncertainty_scale))
        alpha = (1.0 - self.smoothing) * confidence
        self.theta = (1.0 - alpha) * self.theta + alpha * theta_raw
        return self.estimate()

    def estimate(self) -> Estimate:
        if not np.isfinite(self.uncertainty):
            return Estimate(self.vehicle.mass, np.zeros(3), float("inf"))
        confidence = float(np.exp(-self.uncertainty / self.uncertainty_scale))
        effective_mass = 1.0 / max(float(self.theta[0]), 1e-6)
        mass_blended = self.vehicle.mass + confidence * (effective_mass - self.vehicle.mass)
        bias = confidence * self.theta[1:4]
        bias_norm = np.linalg.norm(bias)
        if bias_norm > 2.5:
            bias *= 2.5 / bias_norm
        return Estimate(mass_blended, bias, self.uncertainty)


class LearnedContextEstimator:
    """Offline-trained window encoder with uncertainty-aware safe blending."""

    def __init__(
        self,
        vehicle: VehicleConfig,
        model_path: str,
        window_steps: int = 30,
        smoothing: float = 0.92,
        uncertainty_scale: float = 0.20,
    ):
        self.vehicle = vehicle
        self.model_path = model_path
        self.model = load_predictor(model_path)
        self.window_steps = window_steps
        self.smoothing = smoothing
        self.uncertainty_scale = uncertainty_scale
        self.states: deque[np.ndarray] = deque(maxlen=window_steps + 1)
        self.controls: deque[np.ndarray] = deque(maxlen=window_steps)
        self.mass = vehicle.mass
        self.bias = np.zeros(3)
        self.uncertainty = float("inf")

    def update(self, previous_state: np.ndarray, previous_control: np.ndarray, state: np.ndarray, dt: float) -> Estimate:
        if not self.states:
            self.states.append(previous_state.copy())
        self.controls.append(previous_control.copy())
        self.states.append(state.copy())
        if len(self.states) < self.window_steps + 1:
            return self.estimate()
        features = window_features(np.asarray(self.states), np.asarray(self.controls), dt)
        prediction, self.uncertainty = predict_loaded(self.model, features)
        predicted_mass = float(np.clip(prediction[0], 0.55 * self.vehicle.mass, 1.8 * self.vehicle.mass))
        predicted_bias = np.clip(prediction[1:4], -3.0, 3.0)
        confidence = float(np.exp(-self.uncertainty / self.uncertainty_scale))
        alpha = (1.0 - self.smoothing) * confidence
        self.mass = (1.0 - alpha) * self.mass + alpha * predicted_mass
        self.bias = (1.0 - alpha) * self.bias + alpha * predicted_bias
        return self.estimate()

    def estimate(self) -> Estimate:
        if not np.isfinite(self.uncertainty):
            return Estimate(self.vehicle.mass, np.zeros(3), float("inf"))
        confidence = float(np.exp(-self.uncertainty / self.uncertainty_scale))
        mass = self.vehicle.mass + confidence * (self.mass - self.vehicle.mass)
        bias = confidence * self.bias
        norm = np.linalg.norm(bias)
        if norm > 2.5:
            bias *= 2.5 / norm
        return Estimate(mass, bias, self.uncertainty)


class ProbabilisticLearnedContextEstimator:
    """Calibrated ensemble estimator with uncertainty-gated nominal fallback."""

    def __init__(self, vehicle: VehicleConfig, model_path: str, window_steps: int = 30,
                 smoothing: float = 0.92, uncertainty_scale: float = 1.0,
                 calibrated: bool = True, single_member: bool = False, gated: bool = True):
        self.vehicle = vehicle
        self.model = load_probabilistic(model_path)
        self.window_steps = window_steps
        self.smoothing = smoothing
        self.uncertainty_scale = uncertainty_scale
        self.calibrated = calibrated
        self.single_member = single_member
        self.gated = gated
        self.states: deque[np.ndarray] = deque(maxlen=window_steps + 1)
        self.controls: deque[np.ndarray] = deque(maxlen=window_steps)
        self.mass = vehicle.mass
        self.bias = np.zeros(3)
        self.uncertainty = float("inf")
        self.aleatoric = float("inf")
        self.epistemic = float("inf")

    def update(self, previous_state: np.ndarray, previous_control: np.ndarray, state: np.ndarray, dt: float) -> Estimate:
        if not self.states:
            self.states.append(previous_state.copy())
        self.controls.append(previous_control.copy())
        self.states.append(state.copy())
        if len(self.states) < self.window_steps + 1:
            return self.estimate()
        features = window_features(np.asarray(self.states), np.asarray(self.controls), dt)
        mean, aleatoric, epistemic, variance = predict_components(
            self.model, features, calibrated=self.calibrated, single_member=self.single_member
        )
        normalized = variance / (self.model["y_std"] ** 2 + 1e-9)
        reference = float(self.model.get("uncertainty_reference", 1.0))
        self.uncertainty = float(np.mean(normalized) / max(reference, 1e-9))
        self.aleatoric = float(np.mean(aleatoric / (self.model["y_std"] ** 2 + 1e-9)))
        self.epistemic = float(np.mean(epistemic / (self.model["y_std"] ** 2 + 1e-9)))
        confidence = float(np.exp(-self.uncertainty / self.uncertainty_scale)) if self.gated else 1.0
        alpha = (1.0 - self.smoothing) * confidence
        mass = float(np.clip(mean[0], 0.55 * self.vehicle.mass, 1.8 * self.vehicle.mass))
        bias = np.clip(mean[1:4], -3.0, 3.0)
        self.mass = (1.0 - alpha) * self.mass + alpha * mass
        self.bias = (1.0 - alpha) * self.bias + alpha * bias
        return self.estimate()

    def estimate(self) -> Estimate:
        if not np.isfinite(self.uncertainty):
            return Estimate(self.vehicle.mass, np.zeros(3), float("inf"), float("inf"), float("inf"))
        confidence = float(np.exp(-self.uncertainty / self.uncertainty_scale)) if self.gated else 1.0
        mass = self.vehicle.mass + confidence * (self.mass - self.vehicle.mass)
        bias = confidence * self.bias
        norm = np.linalg.norm(bias)
        if norm > 2.5:
            bias *= 2.5 / norm
        return Estimate(mass, bias, self.uncertainty, self.aleatoric, self.epistemic)
