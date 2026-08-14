import json
import unittest
from pathlib import Path

import numpy as np

from uav_meta_benchmark.config import ExperimentConfig, PlannerConfig, load_config
from uav_meta_benchmark.adaptation import ProbabilisticLearnedContextEstimator, RecursiveDynamicsEstimator, WindowedContextEstimator
from uav_meta_benchmark.dynamics import QuadrotorDynamics, initial_state
from uav_meta_benchmark.math3d import quat_to_rot
from uav_meta_benchmark.planner import CapabilityAwarePlanner, SafeQuinticPlanner
from uav_meta_benchmark.simulator import environment_at_time, run_episode
from uav_meta_benchmark.tracking_tube import predict as predict_tube


class BaselineTests(unittest.TestCase):
    def test_identity_quaternion(self):
        np.testing.assert_allclose(quat_to_rot(np.array([1.0, 0.0, 0.0, 0.0])), np.eye(3), atol=1e-12)

    def test_hover_acceleration_is_zero(self):
        cfg = ExperimentConfig()
        task = {"mass_scale": 1.0, "inertia_scale": np.ones(3), "wind": np.zeros(3), "motor_efficiency": 1.0}
        model = QuadrotorDynamics(cfg.vehicle, task)
        derivative = model.derivative(initial_state(), np.array([cfg.vehicle.mass * cfg.vehicle.gravity, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(derivative[3:6], np.zeros(3), atol=1e-10)

    def test_planner_endpoints_and_clearance(self):
        cfg = PlannerConfig()
        planner = SafeQuinticPlanner(cfg)
        np.testing.assert_allclose(planner.reference(0.0).position, cfg.start, atol=1e-12)
        np.testing.assert_allclose(planner.reference(cfg.travel_time).position, cfg.goal, atol=1e-12)
        samples = [planner.reference(t).position for t in np.linspace(0, cfg.travel_time, 200)]
        self.assertGreater(min(planner.minimum_clearance(p) for p in samples), 0.0)

    def test_closed_curve_trajectory_families(self):
        for family, start in [
            ("circle", [1.5, 0.0, 1.5]),
            ("figure_eight", [0.0, 0.0, 1.5]),
        ]:
            cfg = PlannerConfig(
                trajectory_family=family,
                start=start,
                goal=start,
                center=[0.0, 0.0, 1.5],
                radius=1.5,
            )
            planner = SafeQuinticPlanner(cfg)
            np.testing.assert_allclose(planner.reference(0.0).position, start, atol=1e-12)
            np.testing.assert_allclose(
                planner.reference(cfg.travel_time).position, start, atol=1e-10
            )
            references = [planner.reference(t) for t in np.linspace(0, cfg.travel_time, 51)]
            self.assertTrue(all(np.all(np.isfinite(r.position)) for r in references))
            self.assertTrue(all(np.all(np.isfinite(r.velocity)) for r in references))

    def test_waypoint_trajectory_visits_internal_points(self):
        points = [[0.0, 0.0, 1.0], [1.0, 1.0, 1.5], [2.0, 0.0, 2.0]]
        cfg = PlannerConfig(
            trajectory_family="waypoints",
            start=points[0],
            goal=points[-1],
            waypoints=points,
        )
        planner = SafeQuinticPlanner(cfg)
        np.testing.assert_allclose(
            planner.reference(cfg.travel_time / 2.0).position, points[1], atol=1e-12
        )

    def test_capability_aware_planner_slows_under_tracking_stress(self):
        base = SafeQuinticPlanner(PlannerConfig())
        planner = CapabilityAwarePlanner(base, nominal_mass=1.0)
        reference, diagnostic = planner.reference(
            dt=0.01,
            effective_mass=1.5,
            acceleration_bias=np.array([2.0, 0.0, 0.0]),
            uncertainty=1.0,
            tracking_error=0.8,
            saturated=True,
        )
        self.assertLess(diagnostic["planner_target_rate"], 0.5)
        self.assertLess(diagnostic["planner_rate"], 1.0)
        geometric = base.reference(0.0)
        np.testing.assert_allclose(
            reference.velocity, geometric.velocity * diagnostic["planner_rate"]
        )

    def test_nominal_episode_reaches_goal_without_collision(self):
        cfg_path = Path(__file__).parents[1] / "configs" / "b0_nominal.json"
        cfg = load_config(cfg_path)
        result = run_episode(cfg, write_logs=False)
        self.assertFalse(result["collision"])
        self.assertLess(result["final_goal_error_m"], 0.35)
        self.assertTrue(np.isfinite(result["position_rmse_m"]))

    def test_estimator_recovers_effective_mass_without_bias(self):
        cfg = ExperimentConfig()
        task = {"mass_scale": 1.25, "inertia_scale": np.ones(3), "wind": np.zeros(3), "motor_efficiency": 0.9}
        model = QuadrotorDynamics(cfg.vehicle, task)
        estimator = RecursiveDynamicsEstimator(cfg.vehicle)
        state = initial_state()
        control = np.array([12.0, 0.0, 0.0, 0.0])
        for _ in range(300):
            next_state = model.step(state, control, cfg.dt)
            estimate = estimator.update(state, control, next_state, cfg.dt)
            state = next_state
        true_effective_mass = cfg.vehicle.mass * task["mass_scale"] / task["motor_efficiency"]
        self.assertAlmostEqual(estimate.effective_mass, true_effective_mass, delta=0.08)

    def test_windowed_context_estimator_is_finite(self):
        cfg = ExperimentConfig()
        task = {"mass_scale": 1.2, "inertia_scale": np.ones(3), "wind": np.zeros(3), "motor_efficiency": 0.9}
        model = QuadrotorDynamics(cfg.vehicle, task)
        estimator = WindowedContextEstimator(cfg.vehicle)
        rng = np.random.default_rng(3)
        state = initial_state()
        control = np.array([11.0, 0.0, 0.0, 0.0])
        for _ in range(100):
            next_state = model.step(state, control, cfg.dt)
            observed = next_state.copy()
            observed[3:6] += rng.normal(0.0, 0.03, size=3)
            estimate = estimator.update(state, control, observed, cfg.dt)
            state = next_state
        self.assertTrue(np.isfinite(estimate.effective_mass))
        self.assertTrue(np.isfinite(estimate.covariance_trace))
        self.assertGreater(estimate.effective_mass, 0.5)
        self.assertLess(estimate.effective_mass, 1.8)

    def test_environment_transition_uses_task_specific_time(self):
        cfg = ExperimentConfig()
        cfg.randomization.midflight_transition = True
        task = {
            "wind": np.zeros(3), "motor_efficiency": 1.0,
            "wind_step": np.ones(3), "motor_efficiency_drop": 0.1,
            "gust_phase": 0.0, "transition_time_fraction": 0.7,
        }
        _, _, before = environment_at_time(cfg, task, 6.9)
        _, _, after = environment_at_time(cfg, task, 7.1)
        self.assertFalse(before)
        self.assertTrue(after)

    def test_probabilistic_model_prediction_is_finite(self):
        model_path = Path(__file__).parents[1] / "models" / "probabilistic_context_v0.npz"
        if not model_path.exists():
            self.skipTest("probabilistic context model not available")
        cfg = ExperimentConfig()
        estimator = ProbabilisticLearnedContextEstimator(cfg.vehicle, str(model_path))
        state = initial_state(); control = np.array([cfg.vehicle.mass * cfg.vehicle.gravity, 0., 0., 0.])
        for _ in range(35):
            estimate = estimator.update(state, control, state.copy(), cfg.dt)
        self.assertTrue(np.isfinite(estimate.effective_mass))
        self.assertTrue(np.isfinite(estimate.covariance_trace))

    def test_calibrated_tracking_tube_is_finite_and_nonnegative(self):
        model_path = Path(__file__).parents[1] / "models" / "tracking_tube_v0.npz"
        if not model_path.exists():
            self.skipTest("tracking tube model not available")
        radius = predict_tube(model_path, np.array([0.1, 0.2, 0.1, 0.2, 0.0]))
        self.assertTrue(np.isfinite(radius))
        self.assertGreaterEqual(radius, 0.0)


if __name__ == "__main__":
    unittest.main()
