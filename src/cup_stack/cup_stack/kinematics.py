#!/usr/bin/env python3
"""Standalone UR7e screw-theory kinematics and spatial Jacobian utilities."""

import numpy as np
from scipy.spatial.transform import Rotation

# UR7e spatial joint twists at home configuration (6 x 6)
UR7E_TWISTS = np.array(
    [
        [0.0, -0.1625, -0.1625, -0.1625, -0.1333, -0.0628],
        [0.0,  0.0,     0.0,     0.0,    0.8172,  0.0],
        [0.0,  0.0,     0.4250,  0.8172, 0.0,     0.8172],
        [0.0,  0.0,     0.0,     0.0,    0.0,     0.0],
        [0.0,  1.0,     1.0,     1.0,    0.0,     1.0],
        [1.0,  0.0,     0.0,     0.0,   -1.0,     0.0],
    ],
    dtype=np.float64,
)


def skew3(w: np.ndarray) -> np.ndarray:
    """Converts a 3-vector into a 3x3 skew-symmetric matrix."""
    return np.array(
        [
            [0.0, -w[2], w[1]],
            [w[2], 0.0, -w[0]],
            [-w[1], w[0], 0.0],
        ],
        dtype=np.float64,
    )


def twist_to_se3(xi: np.ndarray, theta: float) -> np.ndarray:
    """Maps a 6D spatial twist xi = [v; w] and displacement theta to SE(3)."""
    v = xi[:3]
    w = xi[3:]
    g = np.eye(4, dtype=np.float64)
    w_norm = float(np.linalg.norm(w))

    if w_norm < 1e-12:
        g[:3, 3] = v * theta
        return g

    w_hat = skew3(w)
    rot = Rotation.from_rotvec(w * theta).as_matrix()
    g[:3, :3] = rot
    g[:3, 3] = (
        (np.eye(3, dtype=np.float64) - rot) @ (w_hat @ v)
        + np.outer(w, w) @ v * theta
    ) / (w_norm ** 2)
    return g


def forward_kinematics(theta: np.ndarray, twists: np.ndarray = UR7E_TWISTS) -> np.ndarray:
    """Computes product-of-exponentials forward kinematics for joint vector theta."""
    g = np.eye(4, dtype=np.float64)
    for i, q_i in enumerate(theta):
        g = g @ twist_to_se3(twists[:, i], float(q_i))
    return g


def adjoint(g: np.ndarray) -> np.ndarray:
    """Computes the 6x6 adjoint matrix Ad_g for rigid transform g in SE(3)."""
    rot = g[:3, :3]
    p = g[:3, 3]
    ad = np.zeros((6, 6), dtype=np.float64)
    ad[:3, :3] = rot
    ad[3:, 3:] = rot
    ad[:3, 3:] = skew3(p) @ rot
    return ad


def spatial_jacobian(theta: np.ndarray, twists: np.ndarray = UR7E_TWISTS) -> np.ndarray:
    """Computes the 6xN spatial manipulator Jacobian at joint angles theta."""
    n = len(theta)
    jac = np.zeros((6, n), dtype=np.float64)
    g = np.eye(4, dtype=np.float64)
    for i in range(n):
        jac[:, i] = adjoint(g) @ twists[:, i]
        g = g @ twist_to_se3(twists[:, i], float(theta[i]))
    return jac