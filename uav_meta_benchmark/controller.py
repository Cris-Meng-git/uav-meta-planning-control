from __future__ import annotations

import numpy as np

from .config import ControllerConfig, VehicleConfig
from .dynamics import unpack_state
from .math3d import normalize, quat_to_rot, vee
from .planner import Reference


class GeometricController:
    def __init__(self, vehicle: VehicleConfig, cfg: ControllerConfig):
        self.vehicle = vehicle
        self.kp = np.asarray(cfg.kp, dtype=float)
        self.kv = np.asarray(cfg.kv, dtype=float)
        self.kr = np.asarray(cfg.kr, dtype=float)
        self.kw = np.asarray(cfg.kw, dtype=float)

    def compute(
        self,
        state: np.ndarray,
        ref: Reference,
        effective_mass: float | None = None,
        acceleration_bias: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict]:
        position, velocity, quat, omega = unpack_state(state)
        rot = quat_to_rot(quat)
        ep = position - ref.position
        ev = velocity - ref.velocity
        mass = self.vehicle.mass if effective_mass is None else float(effective_mass)
        bias = np.zeros(3) if acceleration_bias is None else np.asarray(acceleration_bias)
        desired_acceleration = -self.kp * ep - self.kv * ev + ref.acceleration - bias
        desired_force = mass * (desired_acceleration + np.array([0.0, 0.0, self.vehicle.gravity]))
        b3_des = normalize(desired_force)
        b1_heading = np.array([np.cos(ref.yaw), np.sin(ref.yaw), 0.0])
        b2_des = normalize(np.cross(b3_des, b1_heading))
        if np.linalg.norm(b2_des) < 1e-8:
            b2_des = np.array([0.0, 1.0, 0.0])
        b1_des = normalize(np.cross(b2_des, b3_des))
        rot_des = np.column_stack([b1_des, b2_des, b3_des])
        attitude_error = 0.5 * vee(rot_des.T @ rot - rot.T @ rot_des)
        thrust = float(desired_force @ rot[:, 2])
        torque = -self.kr * attitude_error - self.kw * omega
        unclipped = np.concatenate([[thrust], torque])
        clipped = np.concatenate(
            [
                [np.clip(thrust, 0.0, self.vehicle.max_thrust)],
                np.clip(torque, -np.asarray(self.vehicle.max_torque), np.asarray(self.vehicle.max_torque)),
            ]
        )
        saturation = float(np.linalg.norm(clipped - unclipped) > 1e-9)
        return clipped, {
            "position_error_norm": float(np.linalg.norm(ep)),
            "velocity_error_norm": float(np.linalg.norm(ev)),
            "attitude_error_norm": float(np.linalg.norm(attitude_error)),
            "saturated": saturation,
            "effective_mass": mass,
            "estimated_bias_norm": float(np.linalg.norm(bias)),
        }
