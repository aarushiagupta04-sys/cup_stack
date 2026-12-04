#!/usr/bin/env python3
"""Standalone linear trajectory generator with trapezoidal velocity profile."""

import numpy as np


class LinearTrajectory:
    """Straight-line workspace trajectory with symmetric trapezoidal velocity profile."""

    def __init__(
        self,
        start_pos: np.ndarray,
        goal_pos: np.ndarray,
        total_time: float,
        quat_xyzw: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0),
    ):
        self.start_pos = np.asarray(start_pos, dtype=np.float64)
        self.goal_pos = np.asarray(goal_pos, dtype=np.float64)
        self.total_time = max(float(total_time), 1e-3)
        self.orientation = np.asarray(quat_xyzw, dtype=np.float64)

        delta = self.goal_pos - self.start_pos
        self.distance = float(np.linalg.norm(delta))
        self.direction = delta / self.distance if self.distance > 1e-9 else np.zeros(3)

        self.t_half = 0.5 * self.total_time
        self.v_max = 2.0 * self.distance / self.total_time
        self.accel = self.v_max / self.t_half

    def target_pose(self, t: float) -> np.ndarray:
        """Returns [x, y, z, qx, qy, qz, qw] at elapsed time t."""
        tc = float(np.clip(t, 0.0, self.total_time))
        if tc <= self.t_half:
            pos = self.start_pos + 0.5 * self.accel * (tc ** 2) * self.direction
        else:
            rem = self.total_time - tc
            pos = self.goal_pos - 0.5 * self.accel * (rem ** 2) * self.direction
        return np.concatenate([pos, self.orientation])

    def target_velocity(self, t: float) -> np.ndarray:
        """Returns 6D spatial twist [vx, vy, vz, wx, wy, wz] at elapsed time t."""
        tc = float(np.clip(t, 0.0, self.total_time))
        if tc <= self.t_half:
            speed = self.accel * tc
        else:
            speed = self.accel * (self.total_time - tc)
        return np.concatenate([speed * self.direction, np.zeros(3)])