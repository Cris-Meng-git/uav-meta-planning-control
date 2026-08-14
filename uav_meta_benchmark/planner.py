from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import PlannerConfig


@dataclass
class Reference:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    yaw: float = 0.0


class SafeQuinticPlanner:
    """Smooth reference generator for several fixed trajectory families."""

    def __init__(self, cfg: PlannerConfig):
        self.cfg = cfg
        self.start = np.asarray(cfg.start, dtype=float)
        self.goal = np.asarray(cfg.goal, dtype=float)
        self.center = np.asarray(cfg.center, dtype=float)
        self.travel_time = float(cfg.travel_time)
        self.clearance_scale = 1.0

    @staticmethod
    def _blend(tau: float) -> tuple[float, float, float]:
        a = float(np.clip(tau, 0.0, 1.0))
        s = 10 * a**3 - 15 * a**4 + 6 * a**5
        ds = 30 * a**2 - 60 * a**3 + 30 * a**4
        dds = 60 * a - 180 * a**2 + 120 * a**3
        return s, ds, dds

    def _position_only(self, t: float) -> np.ndarray:
        s, _, _ = self._blend(t / self.travel_time)
        family = self.cfg.trajectory_family
        if family == "circle":
            phase = 2.0 * np.pi * s
            return self.center + self.cfg.radius * np.array(
                [np.cos(phase), np.sin(phase), 0.0]
            )
        if family == "figure_eight":
            phase = 2.0 * np.pi * s
            return self.center + self.cfg.radius * np.array(
                [np.sin(phase), 0.5 * np.sin(2.0 * phase), 0.0]
            )
        if family == "waypoints":
            points = np.asarray(self.cfg.waypoints or [self.start, self.goal], dtype=float)
            if len(points) < 2:
                raise ValueError("waypoints trajectory requires at least two points")
            u = min(s * (len(points) - 1), len(points) - 1.0)
            segment = min(int(np.floor(u)), len(points) - 2)
            local_s, _, _ = self._blend(u - segment)
            return points[segment] + local_s * (points[segment + 1] - points[segment])
        if family != "point_to_point":
            raise ValueError(f"unsupported trajectory family: {family}")
        p = self.start + s * (self.goal - self.start)
        line = self.goal - self.start
        denom = max(float(line @ line), 1e-9)
        for obstacle in self.cfg.obstacles:
            center = np.asarray(obstacle["center"], dtype=float)
            radius = float(obstacle["radius"]) + self.cfg.clearance * self.clearance_scale
            projection = float(np.clip((center - self.start) @ line / denom, 0.0, 1.0))
            closest = self.start + projection * line
            if np.linalg.norm(center - closest) < radius:
                sigma = 0.12
                endpoint_envelope = 4.0 * s * (1.0 - s)
                bump = radius * endpoint_envelope * np.exp(-0.5 * ((s - projection) / sigma) ** 2)
                p = p + np.array([0.0, 0.0, bump])
        return p

    def reference(self, t: float) -> Reference:
        h = min(0.01, self.travel_time / 500.0)
        p = self._position_only(t)
        p_minus = self._position_only(max(0.0, t - h))
        p_plus = self._position_only(min(self.travel_time, t + h))
        velocity = (p_plus - p_minus) / (2 * h)
        acceleration = (p_plus - 2 * p + p_minus) / (h * h)
        if self.cfg.trajectory_family == "point_to_point" and (
            t <= h or t >= self.travel_time - h
        ):
            _, ds, dds = self._blend(t / self.travel_time)
            velocity = ds * (self.goal - self.start) / self.travel_time
            acceleration = dds * (self.goal - self.start) / self.travel_time**2
        return Reference(p, velocity, acceleration, yaw=0.0)

    def minimum_clearance(self, position: np.ndarray) -> float:
        if not self.cfg.obstacles:
            return float("inf")
        return min(
            np.linalg.norm(position - np.asarray(o["center"])) - float(o["radius"])
            for o in self.cfg.obstacles
        )


class CapabilityAwarePlanner:
    """Online time-scaling wrapper driven only by estimated closed-loop capability."""

    def __init__(self, base: SafeQuinticPlanner, nominal_mass: float, tube_model_path: str | None = None):
        self.base = base
        self.nominal_mass = float(nominal_mass)
        self.virtual_time = 0.0
        self.rate = 1.0
        self.clearance_scale = 1.0
        self.tube_model_path = tube_model_path
        self.tube_model = None
        if tube_model_path:
            from .tracking_tube import load_predictor

            self.tube_model = load_predictor(tube_model_path)

    def reference(
        self,
        dt: float,
        effective_mass: float | None,
        acceleration_bias: np.ndarray | None,
        uncertainty: float,
        tracking_error: float,
        saturated: bool,
        elapsed_time: float | None = None,
        total_duration: float | None = None,
    ) -> tuple[Reference, dict]:
        mass_ratio = 1.0 if effective_mass is None else max(effective_mass / self.nominal_mass, 0.5)
        bias_norm = 0.0 if acceleration_bias is None else float(np.linalg.norm(acceleration_bias))
        target = 1.0 / (np.sqrt(mass_ratio) * (1.0 + 0.18 * bias_norm))
        excess_error = max(tracking_error - self.base.cfg.adaptive_error_threshold, 0.0)
        target /= 1.0 + 1.8 * excess_error
        if saturated:
            target *= 0.55
        if np.isfinite(uncertainty):
            target /= 1.0 + 0.08 * np.sqrt(max(uncertainty, 0.0))
        target = float(np.clip(target, self.base.cfg.adaptive_min_rate, 1.0))
        if elapsed_time is not None and total_duration is not None:
            available = max(
                total_duration - elapsed_time - self.base.cfg.adaptive_settle_time,
                dt,
            )
            deadline_rate = (self.base.travel_time - self.virtual_time) / available
            target = max(target, float(np.clip(deadline_rate, 0.0, 1.0)))
        clearance_target = 1.0 + 0.20 * bias_norm + 0.25 * max(mass_ratio - 1.0, 0.0)
        if np.isfinite(uncertainty):
            clearance_target += 0.08 * np.sqrt(max(uncertainty, 0.0))
        clearance_target = float(np.clip(
            clearance_target, 1.0, self.base.cfg.adaptive_max_clearance_scale
        ))
        predicted_tube = 0.0
        if self.tube_model is not None:
            from .tracking_tube import predict_loaded as predict_tube

            predicted_tube = predict_tube(
                self.tube_model,
                np.array([
                    tracking_error,
                    np.sqrt(max(uncertainty, 0.0)) if np.isfinite(uncertainty) else 5.0,
                    abs(mass_ratio - 1.0),
                    bias_norm,
                    float(saturated),
                ]),
            )
            clearance_target = max(
                clearance_target,
                1.0 + predicted_tube / max(self.base.cfg.clearance, 1e-6),
            )
            clearance_target = min(clearance_target, self.base.cfg.adaptive_max_clearance_scale)
        self.clearance_scale = 0.98 * self.clearance_scale + 0.02 * clearance_target
        self.base.clearance_scale = self.clearance_scale
        beta = self.base.cfg.adaptive_rate_smoothing
        self.rate = beta * self.rate + (1.0 - beta) * target
        geometric_ref = self.base.reference(self.virtual_time)
        ref = Reference(
            geometric_ref.position,
            geometric_ref.velocity * self.rate,
            geometric_ref.acceleration * self.rate**2,
            geometric_ref.yaw,
        )
        self.virtual_time = min(
            self.virtual_time + self.rate * dt,
            self.base.travel_time,
        )
        return ref, {
            "planner_rate": self.rate,
            "planner_target_rate": target,
            "planner_virtual_time_s": self.virtual_time,
            "planner_clearance_scale": self.clearance_scale,
            "predicted_tracking_tube_m": predicted_tube,
        }

    def minimum_clearance(self, position: np.ndarray) -> float:
        return self.base.minimum_clearance(position)
