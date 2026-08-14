from __future__ import annotations

import csv
import json
from collections import deque
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .adaptation import LearnedContextEstimator, ProbabilisticLearnedContextEstimator, RecursiveDynamicsEstimator, WindowedContextEstimator
from .config import ExperimentConfig, sample_task
from .controller import GeometricController
from .dynamics import QuadrotorDynamics, initial_state, unpack_state
from .planner import CapabilityAwarePlanner, SafeQuinticPlanner
from .math3d import quat_normalize


def noisy_observation(state: np.ndarray, cfg: ExperimentConfig, rng: np.random.Generator) -> np.ndarray:
    obs = state.copy()
    noise = cfg.observation
    obs[0:3] += rng.normal(0.0, noise.position_std_m, size=3)
    obs[3:6] += rng.normal(0.0, noise.velocity_std_mps, size=3)
    obs[6:10] = quat_normalize(obs[6:10] + rng.normal(0.0, noise.quaternion_std, size=4))
    obs[10:13] += rng.normal(0.0, noise.body_rate_std_radps, size=3)
    return obs


def environment_at_time(cfg: ExperimentConfig, task: dict, time_s: float) -> tuple[np.ndarray, float, bool]:
    base_wind = np.asarray(task["wind"], dtype=float)
    gust = cfg.randomization.gust_fraction * np.linalg.norm(base_wind) * np.sin(2 * np.pi * 0.35 * time_s + task.get("gust_phase", 0.0))
    wind = base_wind + gust * np.array([1.0, -0.35, 0.0])
    efficiency = float(task["motor_efficiency"])
    transitioned = False
    transition_fraction = float(task.get("transition_time_fraction", 0.5))
    if cfg.randomization.midflight_transition and time_s >= cfg.duration * transition_fraction:
        wind = wind + np.asarray(task.get("wind_step", np.zeros(3)))
        efficiency -= float(task.get("motor_efficiency_drop", 0.0))
        transitioned = True
    return wind, max(efficiency, 0.1), transitioned


def run_episode(
    cfg: ExperimentConfig,
    episode: int = 0,
    write_logs: bool = True,
    method: str = "b0",
) -> dict:
    if method not in {"b0", "b2_rls", "b2_context", "b2_learned", "p2_learned", "pc_learned", "pct_learned", "b2_prob", "pc_prob", "pct_prob", "b2_prob_single", "b2_prob_uncal", "b2_prob_nogate"}:
        raise ValueError(f"Unknown method: {method}")
    rng = np.random.default_rng(cfg.seed + episode)
    task = sample_task(cfg, rng)
    dynamics = QuadrotorDynamics(cfg.vehicle, task)
    controller = GeometricController(cfg.vehicle, cfg.controller)
    episode_planner_cfg = replace(
        cfg.planner,
        obstacles=task.get("obstacles", cfg.planner.obstacles),
    )
    base_planner = SafeQuinticPlanner(episode_planner_cfg)
    planner_adapts = method in {"p2_learned", "pc_learned", "pct_learned", "pc_prob", "pct_prob"}
    planner = CapabilityAwarePlanner(
        base_planner,
        cfg.vehicle.mass,
        cfg.tracking_tube_model_path if method in {"pct_learned", "pct_prob"} else None,
    ) if planner_adapts else base_planner
    if method == "b2_rls":
        estimator = RecursiveDynamicsEstimator(cfg.vehicle)
    elif method == "b2_context":
        estimator = WindowedContextEstimator(cfg.vehicle)
    elif method in {"b2_learned", "p2_learned", "pc_learned", "pct_learned"}:
        if not cfg.context_model_path:
            raise ValueError("context_model_path is required for b2_learned")
        estimator = LearnedContextEstimator(cfg.vehicle, cfg.context_model_path)
    elif method in {"b2_prob", "pc_prob", "pct_prob"}:
        if not cfg.context_model_path:
            raise ValueError("context_model_path is required for probabilistic adaptation")
        estimator = ProbabilisticLearnedContextEstimator(cfg.vehicle, cfg.context_model_path)
    elif method in {"b2_prob_single", "b2_prob_uncal", "b2_prob_nogate"}:
        if not cfg.context_model_path:
            raise ValueError("context_model_path is required for probabilistic adaptation")
        estimator = ProbabilisticLearnedContextEstimator(
            cfg.vehicle, cfg.context_model_path,
            single_member=method == "b2_prob_single",
            calibrated=method != "b2_prob_uncal",
            gated=method != "b2_prob_nogate",
        )
    else:
        estimator = None
    state = initial_state(np.asarray(cfg.planner.start, dtype=float))
    estimate = estimator.estimate() if estimator is not None else None
    previous_state = None
    previous_control = None
    observation_queue = deque(maxlen=max(1, cfg.observation.observation_delay_steps + 1))
    control_queue = deque(
        [np.zeros(4) for _ in range(cfg.observation.control_delay_steps)]
    )
    for _ in range(cfg.observation.observation_delay_steps + 1):
        observation_queue.append(noisy_observation(state, cfg, rng))
    rows: list[dict] = []
    squared_position_errors: list[float] = []
    min_clearance = float("inf")
    saturation_steps = 0
    planner_rates: list[float] = []
    predicted_tubes: list[float] = []
    previous_tracking_error = 0.0
    previous_saturated = False
    path_length = 0.0
    previous_true_position = state[0:3].copy()
    thrust_squared_integral = 0.0
    completion_time = cfg.duration
    steps = int(round(cfg.duration / cfg.dt)) + 1

    for index in range(steps):
        time_s = index * cfg.dt
        wind_now, efficiency_now, transitioned = environment_at_time(cfg, task, time_s)
        dynamics.set_environment(wind_now, efficiency_now)
        observation_queue.append(noisy_observation(state, cfg, rng))
        observed_state = observation_queue[0].copy()
        if estimator is not None and previous_state is not None and previous_control is not None:
            estimate = estimator.update(previous_state, previous_control, observed_state, cfg.dt)
        if planner_adapts:
            ref, planner_diagnostic = planner.reference(
                cfg.dt,
                None if estimate is None else estimate.effective_mass,
                None if estimate is None else estimate.acceleration_bias,
                float("inf") if estimate is None else estimate.covariance_trace,
                previous_tracking_error,
                previous_saturated,
                elapsed_time=time_s,
                total_duration=cfg.duration,
            )
        else:
            ref = planner.reference(time_s)
            planner_diagnostic = {
                "planner_rate": 1.0,
                "planner_target_rate": 1.0,
                "planner_virtual_time_s": min(time_s, base_planner.travel_time),
                "planner_clearance_scale": 1.0,
                "predicted_tracking_tube_m": 0.0,
            }
        controller_adapts = method in {"b2_rls", "b2_context", "b2_learned", "pc_learned", "pct_learned", "b2_prob", "pc_prob", "pct_prob", "b2_prob_single", "b2_prob_uncal", "b2_prob_nogate"}
        commanded_control, diagnostic = controller.compute(
            observed_state,
            ref,
            effective_mass=None if estimate is None or not controller_adapts else estimate.effective_mass,
            acceleration_bias=None if estimate is None or not controller_adapts else estimate.acceleration_bias,
        )
        previous_tracking_error = diagnostic["position_error_norm"]
        previous_saturated = bool(diagnostic["saturated"])
        planner_rates.append(planner_diagnostic["planner_rate"])
        predicted_tubes.append(planner_diagnostic["predicted_tracking_tube_m"])
        if cfg.observation.control_delay_steps > 0:
            control_queue.append(commanded_control)
            control = control_queue.popleft()
        else:
            control = commanded_control
        position, velocity, quat, omega = unpack_state(state)
        path_length += float(np.linalg.norm(position - previous_true_position))
        previous_true_position = position.copy()
        thrust_squared_integral += float(control[0] ** 2 * cfg.dt)
        if completion_time == cfg.duration and planner_diagnostic["planner_virtual_time_s"] >= base_planner.travel_time - 1e-6:
            completion_time = time_s
        observed_position, observed_velocity, observed_quat, observed_omega = unpack_state(observed_state)
        true_mass = cfg.vehicle.mass * task["mass_scale"]
        true_effective_mass = true_mass / efficiency_now
        true_bias = cfg.vehicle.linear_drag * (wind_now - velocity) / true_mass
        clearance = planner.minimum_clearance(position)
        min_clearance = min(min_clearance, clearance)
        squared_position_errors.append(diagnostic["position_error_norm"] ** 2)
        saturation_steps += int(diagnostic["saturated"])
        rows.append(
            {
                "time_s": time_s,
                "px": position[0], "py": position[1], "pz": position[2],
                "vx": velocity[0], "vy": velocity[1], "vz": velocity[2],
                "qw": quat[0], "qx": quat[1], "qy": quat[2], "qz": quat[3],
                "wx": omega[0], "wy": omega[1], "wz": omega[2],
                "ref_px": ref.position[0], "ref_py": ref.position[1], "ref_pz": ref.position[2],
                "thrust": control[0], "tau_x": control[1], "tau_y": control[2], "tau_z": control[3],
                "position_error_norm": diagnostic["position_error_norm"],
                "attitude_error_norm": diagnostic["attitude_error_norm"],
                "control_saturated": diagnostic["saturated"],
                "obstacle_clearance": clearance,
                "estimated_effective_mass": diagnostic["effective_mass"],
                "estimated_bias_norm": diagnostic["estimated_bias_norm"],
                "estimator_covariance_trace": float("nan") if estimate is None else estimate.covariance_trace,
                "estimator_aleatoric_trace": float("nan") if estimate is None else estimate.aleatoric_trace,
                "estimator_epistemic_trace": float("nan") if estimate is None else estimate.epistemic_trace,
                "planner_rate": planner_diagnostic["planner_rate"],
                "planner_target_rate": planner_diagnostic["planner_target_rate"],
                "planner_virtual_time_s": planner_diagnostic["planner_virtual_time_s"],
                "planner_clearance_scale": planner_diagnostic["planner_clearance_scale"],
                "predicted_tracking_tube_m": planner_diagnostic["predicted_tracking_tube_m"],
                "wind_x": wind_now[0], "wind_y": wind_now[1], "wind_z": wind_now[2],
                "motor_efficiency": efficiency_now,
                "environment_transitioned": float(transitioned),
                "transition_time_s": cfg.duration * float(task.get("transition_time_fraction", 0.5)),
                "obs_px": observed_position[0], "obs_py": observed_position[1], "obs_pz": observed_position[2],
                "obs_vx": observed_velocity[0], "obs_vy": observed_velocity[1], "obs_vz": observed_velocity[2],
                "obs_qw": observed_quat[0], "obs_qx": observed_quat[1], "obs_qy": observed_quat[2], "obs_qz": observed_quat[3],
                "obs_wx": observed_omega[0], "obs_wy": observed_omega[1], "obs_wz": observed_omega[2],
                "true_effective_mass": true_effective_mass,
                "true_bias_x": true_bias[0], "true_bias_y": true_bias[1], "true_bias_z": true_bias[2],
            }
        )
        if index < steps - 1:
            previous_state = observed_state.copy()
            previous_control = control.copy()
            state = dynamics.step(state, control, cfg.dt)

    final_position = state[0:3]
    goal = np.asarray(cfg.planner.goal, dtype=float)
    summary = {
        "experiment": cfg.name,
        "method": method,
        "episode": episode,
        "seed": cfg.seed + episode,
        "task": {
            "mass_scale": task["mass_scale"],
            "inertia_scale": np.asarray(task["inertia_scale"]).tolist(),
            "wind": np.asarray(task["wind"]).tolist(),
            "motor_efficiency": task["motor_efficiency"],
            "obstacles": task.get("obstacles", cfg.planner.obstacles),
        },
        "position_rmse_m": float(np.sqrt(np.mean(squared_position_errors))),
        "final_goal_error_m": float(np.linalg.norm(final_position - goal)),
        "minimum_obstacle_clearance_m": float(min_clearance),
        "collision": bool(min_clearance < 0.0),
        "control_saturation_fraction": float(saturation_steps / steps),
        "mean_planner_rate": float(np.mean(planner_rates)),
        "final_planner_progress": float(
            planner_diagnostic["planner_virtual_time_s"] / base_planner.travel_time
        ),
        "completion_time_s": float(completion_time),
        "path_length_m": float(path_length),
        "thrust_squared_integral_n2s": float(thrust_squared_integral),
        "final_clearance_scale": float(planner_diagnostic["planner_clearance_scale"]),
        "mean_predicted_tracking_tube_m": float(np.mean(predicted_tubes)),
        "success": bool(np.linalg.norm(final_position - goal) < 0.35 and min_clearance >= 0.0),
        "steps": steps,
        "dt": cfg.dt,
        "final_estimated_effective_mass": None if estimate is None else estimate.effective_mass,
        "final_estimated_bias": None if estimate is None else estimate.acceleration_bias.tolist(),
    }

    if write_logs:
        output = Path(cfg.output_dir) / cfg.name / method / f"episode_{episode:04d}"
        output.mkdir(parents=True, exist_ok=True)
        with (output / "trajectory.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (output / "config_snapshot.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    return summary
