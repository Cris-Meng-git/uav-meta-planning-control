from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class VehicleConfig:
    mass: float = 1.0
    inertia: list[float] = field(default_factory=lambda: [0.015, 0.015, 0.025])
    gravity: float = 9.81
    linear_drag: float = 0.10
    max_thrust: float = 22.0
    max_torque: list[float] = field(default_factory=lambda: [1.0, 1.0, 0.5])


@dataclass
class ControllerConfig:
    kp: list[float] = field(default_factory=lambda: [5.0, 5.0, 7.0])
    kv: list[float] = field(default_factory=lambda: [3.6, 3.6, 4.2])
    kr: list[float] = field(default_factory=lambda: [5.0, 5.0, 1.2])
    kw: list[float] = field(default_factory=lambda: [0.35, 0.35, 0.20])


@dataclass
class PlannerConfig:
    trajectory_family: str = "point_to_point"
    start: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    goal: list[float] = field(default_factory=lambda: [5.0, 0.0, 2.0])
    center: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.5])
    radius: float = 1.5
    waypoints: list[list[float]] = field(default_factory=list)
    adaptive_min_rate: float = 0.35
    adaptive_rate_smoothing: float = 0.96
    adaptive_error_threshold: float = 0.20
    adaptive_settle_time: float = 2.0
    adaptive_max_clearance_scale: float = 2.5
    travel_time: float = 8.0
    clearance: float = 0.35
    obstacles: list[dict] = field(
        default_factory=lambda: [{"center": [2.5, 0.0, 1.0], "radius": 0.45}]
    )


@dataclass
class RandomizationConfig:
    enabled: bool = False
    mass_scale: list[float] = field(default_factory=lambda: [0.7, 1.3])
    inertia_scale: list[float] = field(default_factory=lambda: [0.8, 1.2])
    wind_speed: list[float] = field(default_factory=lambda: [0.0, 6.0])
    motor_efficiency: list[float] = field(default_factory=lambda: [0.8, 1.0])
    gust_fraction: float = 0.0
    midflight_transition: bool = False
    transition_time_fraction: float | list[float] = 0.5
    wind_step_speed: list[float] = field(default_factory=lambda: [0.0, 0.0])
    motor_efficiency_drop: list[float] = field(default_factory=lambda: [0.0, 0.0])
    randomize_obstacles: bool = False
    obstacle_count: list[int] = field(default_factory=lambda: [1, 1])
    obstacle_radius: list[float] = field(default_factory=lambda: [0.25, 0.55])
    obstacle_lateral_offset: list[float] = field(default_factory=lambda: [-0.35, 0.35])


@dataclass
class ObservationConfig:
    position_std_m: float = 0.0
    velocity_std_mps: float = 0.0
    quaternion_std: float = 0.0
    body_rate_std_radps: float = 0.0
    observation_delay_steps: int = 0
    control_delay_steps: int = 0


@dataclass
class ExperimentConfig:
    name: str = "b0_nominal"
    seed: int = 7
    dt: float = 0.01
    duration: float = 10.0
    output_dir: str = "runs"
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    context_model_path: str | None = None
    tracking_tube_model_path: str | None = None


def load_config(path: str | Path) -> ExperimentConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig(
        name=raw.get("name", "experiment"),
        seed=int(raw.get("seed", 7)),
        dt=float(raw.get("dt", 0.01)),
        duration=float(raw.get("duration", 10.0)),
        output_dir=raw.get("output_dir", "runs"),
        vehicle=VehicleConfig(**raw.get("vehicle", {})),
        controller=ControllerConfig(**raw.get("controller", {})),
        planner=PlannerConfig(**raw.get("planner", {})),
        randomization=RandomizationConfig(**raw.get("randomization", {})),
        observation=ObservationConfig(**raw.get("observation", {})),
        context_model_path=raw.get("context_model_path"),
        tracking_tube_model_path=raw.get("tracking_tube_model_path"),
    )


def sample_task(cfg: ExperimentConfig, rng: np.random.Generator) -> dict:
    if not cfg.randomization.enabled:
        task = {
            "mass_scale": 1.0,
            "inertia_scale": np.ones(3),
            "wind": np.zeros(3),
            "motor_efficiency": 1.0,
        }
        if cfg.randomization.randomize_obstacles:
            task["obstacles"] = _sample_obstacles(cfg, rng)
        return task
    r = cfg.randomization
    speed = rng.uniform(*r.wind_speed)
    azimuth = rng.uniform(-np.pi, np.pi)
    task = {
        "mass_scale": float(rng.uniform(*r.mass_scale)),
        "inertia_scale": rng.uniform(*r.inertia_scale, size=3),
        "wind": speed * np.array([np.cos(azimuth), np.sin(azimuth), 0.0]),
        "motor_efficiency": float(rng.uniform(*r.motor_efficiency)),
        "gust_phase": float(rng.uniform(-np.pi, np.pi)),
        "wind_step": _sample_horizontal_vector(rng, r.wind_step_speed),
        "motor_efficiency_drop": float(rng.uniform(*r.motor_efficiency_drop)),
        "transition_time_fraction": (
            float(rng.uniform(*r.transition_time_fraction))
            if isinstance(r.transition_time_fraction, list)
            else float(r.transition_time_fraction)
        ),
    }
    if r.randomize_obstacles:
        task["obstacles"] = _sample_obstacles(cfg, rng)
    return task


def _sample_horizontal_vector(rng: np.random.Generator, speed_range: list[float]) -> np.ndarray:
    speed = rng.uniform(*speed_range)
    angle = rng.uniform(-np.pi, np.pi)
    return speed * np.array([np.cos(angle), np.sin(angle), 0.0])


def _sample_obstacles(cfg: ExperimentConfig, rng: np.random.Generator) -> list[dict]:
    r = cfg.randomization
    count = int(rng.integers(int(r.obstacle_count[0]), int(r.obstacle_count[1]) + 1))
    start = np.asarray(cfg.planner.start, dtype=float)
    goal = np.asarray(cfg.planner.goal, dtype=float)
    obstacles = []
    for _ in range(count):
        fraction = float(rng.uniform(0.22, 0.78))
        center = start + fraction * (goal - start)
        center[1] += float(rng.uniform(*r.obstacle_lateral_offset))
        obstacles.append({
            "center": center.tolist(),
            "radius": float(rng.uniform(*r.obstacle_radius)),
        })
    return obstacles
