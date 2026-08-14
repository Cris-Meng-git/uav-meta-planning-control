from __future__ import annotations

import csv
import json
import tempfile
from collections import deque
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .adaptation import LearnedContextEstimator
from .config import ExperimentConfig, sample_task
from .controller import GeometricController
from .dynamics import initial_state, unpack_state
from .math3d import quat_normalize, quat_to_rot
from .planner import CapabilityAwarePlanner, SafeQuinticPlanner
from .simulator import environment_at_time, noisy_observation

METHODS = {"b0", "b2_learned", "p2_learned", "pc_learned", "pct_learned"}


def _world_sdf(cfg: ExperimentConfig, task: dict) -> str:
    """Create a self-contained Gazebo world; no Fuel/network resource is used."""
    mass = cfg.vehicle.mass * float(task["mass_scale"])
    inertia = np.asarray(cfg.vehicle.inertia) * np.asarray(task["inertia_scale"])
    start = np.asarray(cfg.planner.start, dtype=float)
    obstacle_xml = []
    for i, obstacle in enumerate(task.get("obstacles", cfg.planner.obstacles)):
        center = np.asarray(obstacle["center"], dtype=float)
        radius = float(obstacle["radius"])
        obstacle_xml.append(f"""
    <model name="obstacle_{i}"><static>true</static><pose>{center[0]} {center[1]} {center[2]} 0 0 0</pose>
      <link name="link"><collision name="collision"><geometry><sphere><radius>{radius}</radius></sphere></geometry></collision>
      <visual name="visual"><geometry><sphere><radius>{radius}</radius></sphere></geometry>
        <material><ambient>0.8 0.15 0.1 1</ambient><diffuse>0.8 0.15 0.1 1</diffuse></material></visual></link>
    </model>""")
    return f"""<?xml version="1.0"?>
<sdf version="1.10"><world name="uav_meta">
  <physics name="1ms" type="ignored"><max_step_size>0.001</max_step_size><real_time_factor>0</real_time_factor></physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <gravity>0 0 -{cfg.vehicle.gravity}</gravity>
  <model name="ground"><static>true</static><link name="link">
    <collision name="collision"><geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry></collision>
    <visual name="visual"><geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry></visual>
  </link></model>
  <model name="uav"><pose>{start[0]} {start[1]} {start[2]} 0 0 0</pose><link name="base_link">
    <inertial><mass>{mass}</mass><inertia><ixx>{inertia[0]}</ixx><iyy>{inertia[1]}</iyy><izz>{inertia[2]}</izz></inertia></inertial>
    <collision name="body_collision"><geometry><sphere><radius>0.12</radius></sphere></geometry></collision>
    <visual name="body_visual"><geometry><box><size>0.35 0.35 0.10</size></box></geometry>
      <material><ambient>0.1 0.3 0.85 1</ambient><diffuse>0.1 0.3 0.85 1</diffuse></material></visual>
  </link></model>
  {''.join(obstacle_xml)}
</world></sdf>"""


def _state_from_link(link, ecm) -> np.ndarray | None:
    pose = link.world_pose(ecm)
    velocity = link.world_linear_velocity(ecm)
    omega_world = link.world_angular_velocity(ecm)
    if pose is None or velocity is None or omega_world is None:
        return None
    q = pose.rot()
    quat = np.array([q.w(), q.x(), q.y(), q.z()], dtype=float)
    rot = quat_to_rot(quat)
    omega_body = rot.T @ np.array([omega_world.x(), omega_world.y(), omega_world.z()])
    return np.array([
        pose.x(), pose.y(), pose.z(), velocity.x(), velocity.y(), velocity.z(),
        *quat, *omega_body,
    ], dtype=float)


def run_gazebo_episode(cfg: ExperimentConfig, episode: int = 0, method: str = "b0", write_logs: bool = True) -> dict:
    """Run one deterministic, headless Gazebo Harmonic episode.

    Gazebo integrates the rigid-body dynamics at 1 ms. The paper controller,
    adaptor, and planner execute at ``cfg.dt`` and only receive delayed noisy
    state-control history. Wrenches are held between controller updates.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown Gazebo method: {method}")
    try:
        from gz.math7 import Vector3d
        from gz.sim8 import Link, Model, TestFixture, World, world_entity
    except ImportError as exc:
        raise RuntimeError("Gazebo Harmonic Python bindings are required; run this command inside the configured WSL Ubuntu.") from exc

    rng = np.random.default_rng(cfg.seed + episode)
    task = sample_task(cfg, rng)
    planner_cfg = replace(cfg.planner, obstacles=task.get("obstacles", cfg.planner.obstacles))
    base_planner = SafeQuinticPlanner(planner_cfg)
    planner_adapts = method in {"p2_learned", "pc_learned", "pct_learned"}
    planner = CapabilityAwarePlanner(base_planner, cfg.vehicle.mass,
        cfg.tracking_tube_model_path if method == "pct_learned" else None) if planner_adapts else base_planner
    controller = GeometricController(cfg.vehicle, cfg.controller)
    estimator = None
    if method != "b0":
        if not cfg.context_model_path:
            raise ValueError("context_model_path is required for learned Gazebo methods")
        estimator = LearnedContextEstimator(cfg.vehicle, cfg.context_model_path)
    estimate = estimator.estimate() if estimator else None

    observation_queue = deque(maxlen=max(1, cfg.observation.observation_delay_steps + 1))
    control_queue = deque([np.zeros(4) for _ in range(cfg.observation.control_delay_steps)])
    current_state = initial_state(np.asarray(cfg.planner.start, dtype=float))
    for _ in range(cfg.observation.observation_delay_steps + 1):
        observation_queue.append(noisy_observation(current_state, cfg, rng))
    applied_control = np.zeros(4)
    previous_observed = None
    previous_control = None
    previous_tracking_error = 0.0
    previous_saturated = False
    last_control_iteration = -1
    latest_diag = {"position_error_norm": 0.0, "attitude_error_norm": 0.0, "saturated": 0.0, "effective_mass": cfg.vehicle.mass, "estimated_bias_norm": 0.0}
    latest_planner = {"planner_rate": 1.0, "planner_target_rate": 1.0, "planner_virtual_time_s": 0.0, "planner_clearance_scale": 1.0, "predicted_tracking_tube_m": 0.0}
    rows = []
    errors = []
    planner_rates = []
    predicted_tubes = []
    min_clearance = float("inf")
    saturation_steps = 0
    path_length = 0.0
    previous_position = current_state[:3].copy()
    thrust_integral = 0.0
    completion_time = cfg.duration
    physical_mass = cfg.vehicle.mass * float(task["mass_scale"])

    sdf_path = Path(tempfile.gettempdir()) / f"uav_meta_gz_{cfg.seed + episode}_{method}.sdf"
    sdf_path.write_text(_world_sdf(cfg, task), encoding="utf-8")
    fixture = TestFixture(str(sdf_path))
    handles = {"link": None}

    def resolve_link(ecm):
        if handles["link"] is None:
            world = World(world_entity(ecm))
            model_entity = world.model_by_name(ecm, "uav")
            if model_entity:
                handles["link"] = Link(Model(model_entity).link_by_name(ecm, "base_link"))
                handles["link"].enable_velocity_checks(ecm, True)
        return handles["link"]

    def pre_update(info, ecm):
        link = resolve_link(ecm)
        if link is None:
            return
        state = _state_from_link(link, ecm)
        if state is None:
            return
        rot = quat_to_rot(state[6:10])
        sim_t = float(info.sim_time.total_seconds())
        wind, efficiency, _ = environment_at_time(cfg, task, sim_t)
        drag = -cfg.vehicle.linear_drag * (state[3:6] - wind)
        thrust_world = rot @ np.array([0.0, 0.0, applied_control[0] * efficiency])
        torque_world = rot @ (applied_control[1:4] * efficiency)
        link.add_world_wrench(ecm, Vector3d(*(thrust_world + drag)), Vector3d(*torque_world))

    def post_update(info, ecm):
        nonlocal current_state, applied_control, previous_observed, previous_control
        nonlocal estimate, previous_tracking_error, previous_saturated, last_control_iteration
        nonlocal latest_diag, latest_planner, min_clearance, saturation_steps, path_length
        nonlocal previous_position, thrust_integral, completion_time
        link = resolve_link(ecm)
        if link is None:
            return
        state = _state_from_link(link, ecm)
        if state is None:
            return
        current_state = state
        control_stride = max(1, int(round(cfg.dt / 0.001)))
        iteration = int(info.iterations)
        if iteration % control_stride != 0 or iteration == last_control_iteration:
            return
        last_control_iteration = iteration
        time_s = min(iteration * 0.001, cfg.duration)
        observation_queue.append(noisy_observation(state, cfg, rng))
        observed = observation_queue[0].copy()
        if estimator and previous_observed is not None and previous_control is not None:
            estimate = estimator.update(previous_observed, previous_control, observed, cfg.dt)
        if planner_adapts:
            ref, latest_planner = planner.reference(cfg.dt,
                None if estimate is None else estimate.effective_mass,
                None if estimate is None else estimate.acceleration_bias,
                float("inf") if estimate is None else estimate.covariance_trace,
                previous_tracking_error, previous_saturated, time_s, cfg.duration)
        else:
            ref = base_planner.reference(time_s)
            latest_planner = {"planner_rate": 1.0, "planner_target_rate": 1.0,
                "planner_virtual_time_s": min(time_s, base_planner.travel_time), "planner_clearance_scale": 1.0,
                "predicted_tracking_tube_m": 0.0}
        controller_adapts = method in {"b2_learned", "pc_learned", "pct_learned"}
        command, latest_diag = controller.compute(observed, ref,
            None if not controller_adapts or estimate is None else estimate.effective_mass,
            None if not controller_adapts or estimate is None else estimate.acceleration_bias)
        previous_tracking_error = latest_diag["position_error_norm"]
        previous_saturated = bool(latest_diag["saturated"])
        if cfg.observation.control_delay_steps:
            control_queue.append(command)
            applied_control = control_queue.popleft()
        else:
            applied_control = command
        previous_observed = observed.copy()
        previous_control = applied_control.copy()

        position = state[:3]
        path_length += float(np.linalg.norm(position - previous_position))
        previous_position = position.copy()
        thrust_integral += float(applied_control[0] ** 2 * cfg.dt)
        clearance = base_planner.minimum_clearance(position) - 0.12
        min_clearance = min(min_clearance, clearance)
        errors.append(latest_diag["position_error_norm"] ** 2)
        saturation_steps += int(latest_diag["saturated"])
        planner_rates.append(latest_planner["planner_rate"])
        predicted_tubes.append(latest_planner["predicted_tracking_tube_m"])
        if completion_time == cfg.duration and latest_planner["planner_virtual_time_s"] >= base_planner.travel_time - 1e-6:
            completion_time = time_s
        wind, efficiency, transitioned = environment_at_time(cfg, task, time_s)
        rows.append({"time_s": time_s, "px": state[0], "py": state[1], "pz": state[2],
            "vx": state[3], "vy": state[4], "vz": state[5], "qw": state[6], "qx": state[7], "qy": state[8], "qz": state[9],
            "wx": state[10], "wy": state[11], "wz": state[12], "ref_px": ref.position[0], "ref_py": ref.position[1], "ref_pz": ref.position[2],
            "thrust": applied_control[0], "tau_x": applied_control[1], "tau_y": applied_control[2], "tau_z": applied_control[3],
            "position_error_norm": latest_diag["position_error_norm"], "attitude_error_norm": latest_diag["attitude_error_norm"],
            "control_saturated": latest_diag["saturated"], "obstacle_clearance": clearance,
            "estimated_effective_mass": latest_diag["effective_mass"], "estimated_bias_norm": latest_diag["estimated_bias_norm"],
            "estimator_covariance_trace": float("nan") if estimate is None else estimate.covariance_trace,
            **latest_planner, "wind_x": wind[0], "wind_y": wind[1], "wind_z": wind[2], "motor_efficiency": efficiency,
            "environment_transitioned": float(transitioned)})

    fixture.on_pre_update(pre_update)
    fixture.on_post_update(post_update)
    fixture.finalize()
    iterations = int(round(cfg.duration / 0.001)) + 1
    if not fixture.server().run(True, iterations, False):
        raise RuntimeError("Gazebo server failed")

    goal = np.asarray(cfg.planner.goal, dtype=float)
    summary = {"backend": "gazebo_harmonic", "experiment": cfg.name, "method": method, "episode": episode,
        "seed": cfg.seed + episode, "task": {"mass_scale": task["mass_scale"], "inertia_scale": np.asarray(task["inertia_scale"]).tolist(),
        "wind": np.asarray(task["wind"]).tolist(), "motor_efficiency": task["motor_efficiency"], "obstacles": task.get("obstacles", cfg.planner.obstacles)},
        "position_rmse_m": float(np.sqrt(np.mean(errors))), "final_goal_error_m": float(np.linalg.norm(current_state[:3] - goal)),
        "minimum_obstacle_clearance_m": float(min_clearance), "collision": bool(min_clearance < 0),
        "control_saturation_fraction": float(saturation_steps / max(len(rows), 1)), "mean_planner_rate": float(np.mean(planner_rates)),
        "final_planner_progress": float(latest_planner["planner_virtual_time_s"] / base_planner.travel_time),
        "completion_time_s": float(completion_time), "path_length_m": path_length, "thrust_squared_integral_n2s": thrust_integral,
        "final_clearance_scale": latest_planner["planner_clearance_scale"], "mean_predicted_tracking_tube_m": float(np.mean(predicted_tubes)),
        "success": bool(np.linalg.norm(current_state[:3] - goal) < 0.35 and min_clearance >= 0), "steps": len(rows), "dt": cfg.dt,
        "physics_dt": 0.001, "physical_mass": physical_mass,
        "final_estimated_effective_mass": None if estimate is None else estimate.effective_mass,
        "final_estimated_bias": None if estimate is None else estimate.acceleration_bias.tolist()}
    if write_logs:
        output = Path(cfg.output_dir) / "gazebo" / cfg.name / method / f"episode_{episode:04d}"
        output.mkdir(parents=True, exist_ok=True)
        with (output / "trajectory.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (output / "config_snapshot.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
        (output / "world.sdf").write_text(_world_sdf(cfg, task), encoding="utf-8")
    return summary
