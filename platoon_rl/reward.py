"""Reward computation and components."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from platoon_rl.config import RewardConfig


@dataclass
class RewardComponents:
    """Detailed reward components."""

    collision: np.ndarray
    ttc: np.ndarray
    tracking: np.ndarray
    comfort: np.ndarray
    string: np.ndarray
    alive: np.ndarray

    def total(self) -> np.ndarray:
        """Compute total reward from components."""

        return (
            self.collision
            + self.ttc
            + self.tracking
            + self.comfort
            + self.string
            + self.alive
        )


class RewardModel:
    """Reward model with curriculum phases."""

    def __init__(self, config: RewardConfig) -> None:
        self.config = config

    def compute(
        self,
        gap: np.ndarray,
        e_pos_local: np.ndarray,
        e_vel_local: np.ndarray,
        spacing_error: np.ndarray,
        speed_error: np.ndarray,
        accel: np.ndarray,
        jerk: np.ndarray,
        ttc: np.ndarray,
        upstream_spacing_peak: np.ndarray,
        upstream_speed_peak: np.ndarray,
    ) -> RewardComponents:
        """Compute reward components for each follower."""

        cfg = self.config
        collision = np.where(gap < cfg.collision_gap, cfg.w_collision, 0.0)
        ttc_penalty = np.where(ttc < cfg.ttc_threshold, cfg.w_ttc, 0.0)
        tracking = cfg.w_pos * np.abs(e_pos_local) + cfg.w_vel * np.abs(e_vel_local)
        comfort = cfg.w_accel * (accel**2) + cfg.w_jerk * (jerk**2)

        spacing_amp = np.where(
            upstream_spacing_peak > 1e-3,
            np.maximum(0.0, np.abs(spacing_error) - upstream_spacing_peak),
            0.0,
        )
        speed_amp = np.where(
            upstream_speed_peak > 1e-3,
            np.maximum(0.0, np.abs(speed_error) - upstream_speed_peak),
            0.0,
        )
        string = cfg.w_string * (spacing_amp + speed_amp)

        alive = np.where((gap >= cfg.collision_gap) & (ttc >= cfg.ttc_threshold), cfg.alive_reward, 0.0)

        if cfg.curriculum_phase == 1:
            comfort = np.zeros_like(comfort)
            string = np.zeros_like(string)
        elif cfg.curriculum_phase == 2:
            string = np.zeros_like(string)

        return RewardComponents(
            collision=collision,
            ttc=ttc_penalty,
            tracking=tracking,
            comfort=comfort,
            string=string,
            alive=alive,
        )


def compute_ttc(gap: np.ndarray, closing_speed: np.ndarray, large: float = 1e6) -> np.ndarray:
    """Compute time-to-collision values."""

    ttc = np.where(closing_speed > 1e-3, gap / closing_speed, large)
    return ttc
