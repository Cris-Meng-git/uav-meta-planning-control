from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import VehicleConfig
from .math3d import quat_derivative, quat_normalize, quat_to_rot


@dataclass
class QuadrotorDynamics:
    cfg: VehicleConfig
    task: dict

    def __post_init__(self) -> None:
        self.mass = self.cfg.mass * self.task["mass_scale"]
        self.inertia = np.diag(np.asarray(self.cfg.inertia) * self.task["inertia_scale"])
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.wind = np.asarray(self.task["wind"], dtype=float)
        self.efficiency = float(self.task["motor_efficiency"])

    def derivative(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        _, vel, quat, omega = unpack_state(state)
        rot = quat_to_rot(quat)
        thrust = np.clip(control[0], 0.0, self.cfg.max_thrust) * self.efficiency
        torque = np.clip(control[1:4], -np.asarray(self.cfg.max_torque), np.asarray(self.cfg.max_torque)) * self.efficiency
        gravity = np.array([0.0, 0.0, -self.cfg.gravity])
        drag_force = -self.cfg.linear_drag * (vel - self.wind)
        acceleration = gravity + rot @ np.array([0.0, 0.0, thrust]) / self.mass + drag_force / self.mass
        omega_dot = self.inertia_inv @ (torque - np.cross(omega, self.inertia @ omega))
        return np.concatenate([vel, acceleration, quat_derivative(quat, omega), omega_dot])

    def set_environment(self, wind: np.ndarray, motor_efficiency: float) -> None:
        self.wind = np.asarray(wind, dtype=float)
        self.efficiency = float(np.clip(motor_efficiency, 0.1, 1.0))

    def step(self, state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        k1 = self.derivative(state, control)
        k2 = self.derivative(state + 0.5 * dt * k1, control)
        k3 = self.derivative(state + 0.5 * dt * k2, control)
        k4 = self.derivative(state + dt * k3, control)
        nxt = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        nxt[6:10] = quat_normalize(nxt[6:10])
        return nxt


def initial_state(position: np.ndarray | None = None) -> np.ndarray:
    state = np.zeros(13)
    state[0:3] = np.zeros(3) if position is None else position
    state[6] = 1.0
    return state


def unpack_state(state: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return state[0:3], state[3:6], state[6:10], state[10:13]
