from __future__ import annotations

import numpy as np

from .math3d import quat_to_rot


def window_features(states: np.ndarray, controls: np.ndarray, dt: float) -> np.ndarray:
    """Extract fixed-size causal features from an observation/control window."""
    if states.ndim != 2 or states.shape[1] != 13:
        raise ValueError("states must have shape [time, 13]")
    if controls.ndim != 2 or controls.shape[1] != 4:
        raise ValueError("controls must have shape [time-1, 4]")
    if len(states) != len(controls) + 1:
        raise ValueError("states must contain one more sample than controls")
    velocity = states[:, 3:6]
    omega = states[:, 10:13]
    duration = max((len(states) - 1) * dt, dt)
    mean_thrust_vector = np.mean(
        [controls[k, 0] * quat_to_rot(states[k, 6:10])[:, 2] for k in range(len(controls))], axis=0
    )
    coarse_acceleration = (velocity[-1] - velocity[0]) / duration
    displacement = states[-1, 0:3] - states[0, 0:3]
    feature = np.concatenate(
        [
            states[-1, 0:3],
            displacement,
            velocity[-1],
            np.mean(velocity, axis=0),
            np.std(velocity, axis=0),
            np.mean(omega, axis=0),
            np.std(omega, axis=0),
            np.mean(controls, axis=0),
            np.std(controls, axis=0),
            mean_thrust_vector,
            coarse_acceleration,
        ]
    )
    return feature.astype(np.float64)
