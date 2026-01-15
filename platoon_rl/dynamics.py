"""Platoon dynamics for longitudinal vehicles."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from platoon_rl.config import DynamicsConfig


@dataclass
class PlatoonState:
    """State container for platoon positions and velocities."""

    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray


class PlatoonDynamics:
    """Discrete-time longitudinal dynamics with optional jerk limits."""

    def __init__(self, config: DynamicsConfig) -> None:
        self.config = config

    def step(self, state: PlatoonState, accelerations: np.ndarray) -> PlatoonState:
        """Advance the platoon dynamics by one time step."""

        cfg = self.config
        accel = np.clip(accelerations, cfg.a_min, cfg.a_max)
        if cfg.jerk_max > 0.0:
            max_delta = cfg.jerk_max * cfg.dt
            accel = np.clip(
                accel,
                state.accelerations - max_delta,
                state.accelerations + max_delta,
            )
        new_vel = np.clip(state.velocities + accel * cfg.dt, cfg.v_min, cfg.v_max)
        new_pos = state.positions + new_vel * cfg.dt
        return PlatoonState(new_pos, new_vel, accel)

    @staticmethod
    def initial_state(
        num_vehicles: int,
        s0: float,
        v0: float,
    ) -> PlatoonState:
        """Create an initial state with uniform spacing."""

        positions = np.array([-(i * s0) for i in range(num_vehicles)], dtype=float)
        velocities = np.full(num_vehicles, v0, dtype=float)
        accelerations = np.zeros(num_vehicles, dtype=float)
        return PlatoonState(positions, velocities, accelerations)
