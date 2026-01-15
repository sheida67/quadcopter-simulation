"""Feedback controllers for local and leader-based tracking."""
from __future__ import annotations

from typing import Tuple

import numpy as np

from platoon_rl.config import PlatoonConfig


def compute_errors(
    positions: np.ndarray,
    velocities: np.ndarray,
    s0: float,
    headway: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute local and leader errors for followers."""

    num_vehicles = positions.shape[0]
    num_followers = num_vehicles - 1
    gap = positions[:-1] - positions[1:]
    v_lead = velocities[0]

    d_des_local = s0 + headway * velocities[1:]
    e_pos_local = gap - d_des_local
    e_vel_local = velocities[:-1] - velocities[1:]

    leader_gap = positions[0] - positions[1:]
    leader_des = (np.arange(1, num_vehicles) * s0) + headway * velocities[1:]
    e_pos_leader = leader_gap - leader_des
    e_vel_leader = v_lead - velocities[1:]

    return gap, e_pos_local, e_vel_local, e_pos_leader, e_vel_leader, leader_gap


def local_control(e_pos: np.ndarray, e_vel: np.ndarray, cfg: PlatoonConfig) -> np.ndarray:
    """Local predecessor feedback control."""

    return cfg.kp * e_pos + cfg.kv * e_vel


def leader_control(e_pos: np.ndarray, e_vel: np.ndarray, cfg: PlatoonConfig) -> np.ndarray:
    """Leader reference feedback control."""

    return cfg.kp * e_pos + cfg.kv * e_vel


def hybrid_control(
    u_local: np.ndarray,
    u_leader: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Blend local and leader control using alpha in [0, 1]."""

    return alpha * u_local + (1.0 - alpha) * u_leader
