"""Platoon simulation environment for RL."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from platoon_rl.config import DynamicsConfig, PlatoonConfig, RewardConfig
from platoon_rl.controllers import compute_errors, hybrid_control, leader_control, local_control
from platoon_rl.dynamics import PlatoonDynamics, PlatoonState
from platoon_rl.reward import RewardComponents, RewardModel, compute_ttc
from platoon_rl.scenarios import ScenarioParams, leader_accel


@dataclass
class StepResult:
    """Step results for environment."""

    obs: np.ndarray
    reward: np.ndarray
    done: bool
    info: Dict[str, np.ndarray]


class PlatoonEnv:
    """Microscopic platoon environment with hybrid feedback."""

    def __init__(
        self,
        dynamics_cfg: DynamicsConfig,
        platoon_cfg: PlatoonConfig,
        reward_cfg: RewardConfig,
    ) -> None:
        self.dynamics_cfg = dynamics_cfg
        self.platoon_cfg = platoon_cfg
        self.reward_cfg = reward_cfg
        self.dynamics = PlatoonDynamics(dynamics_cfg)
        self.reward_model = RewardModel(reward_cfg)

        self.state: PlatoonState | None = None
        self.params: ScenarioParams | None = None
        self.prev_accel: np.ndarray | None = None
        self.t = 0

    def reset(self, params: ScenarioParams, initial_speed: float = 20.0) -> np.ndarray:
        """Reset environment with scenario params."""

        num_vehicles = self.platoon_cfg.num_followers + 1
        self.params = params
        self.t = 0
        self.state = self.dynamics.initial_state(num_vehicles, self.platoon_cfg.s0, initial_speed)
        self.prev_accel = self.state.accelerations.copy()
        return self._get_obs()

    def _get_obs(self) -> np.ndarray:
        """Build observation for each follower."""

        assert self.state is not None
        assert self.params is not None
        scales = {
            "pos": 10.0,
            "pos_leader": 30.0,
            "vel": 10.0,
            "accel": 5.0,
        }
        gap, e_pos_local, e_vel_local, e_pos_leader, e_vel_leader, _ = compute_errors(
            self.state.positions,
            self.state.velocities,
            self.platoon_cfg.s0,
            self.params.headway,
        )
        obs = np.stack(
            [
                e_pos_local / scales["pos"],
                e_vel_local / scales["vel"],
                e_pos_leader / scales["pos_leader"],
                e_vel_leader / scales["vel"],
                self.state.velocities[1:] / self.dynamics_cfg.v_max,
                self.state.velocities[:-1] / self.dynamics_cfg.v_max,
                np.full_like(e_pos_local, self.state.velocities[0] / self.dynamics_cfg.v_max),
                np.full_like(e_pos_local, self.state.accelerations[0] / scales["accel"]),
                (np.arange(1, self.platoon_cfg.num_followers + 1) / self.platoon_cfg.num_followers),
            ],
            axis=-1,
        )
        return obs

    def step(self, alpha: np.ndarray) -> StepResult:
        """Advance the environment by one step using hybrid control."""

        assert self.state is not None
        assert self.params is not None
        cfg = self.platoon_cfg
        dyn_cfg = self.dynamics_cfg
        num_followers = cfg.num_followers

        gap, e_pos_local, e_vel_local, e_pos_leader, e_vel_leader, _ = compute_errors(
            self.state.positions,
            self.state.velocities,
            cfg.s0,
            self.params.headway,
        )

        u_local = local_control(e_pos_local, e_vel_local, cfg)
        u_leader = leader_control(e_pos_leader, e_vel_leader, cfg)
        u_hybrid = hybrid_control(u_local, u_leader, alpha)

        leader_a = leader_accel(self.t, dyn_cfg.dt, self.params)
        accel_cmd = np.concatenate([[leader_a], u_hybrid])

        accel_cmd[1:] *= self.params.hetero_scale
        next_state = self.dynamics.step(self.state, accel_cmd)

        jerk = (next_state.accelerations - self.prev_accel) / dyn_cfg.dt
        closing_speed = self.state.velocities[1:] - self.state.velocities[:-1]
        ttc = compute_ttc(gap, closing_speed)

        spacing_error = e_pos_local
        speed_error = self.state.velocities[1:] - self.state.velocities[:-1]
        upstream_spacing = np.concatenate([[np.abs(spacing_error[0])], np.abs(spacing_error[:-1])])
        upstream_speed = np.concatenate([[np.abs(speed_error[0])], np.abs(speed_error[:-1])])

        reward_components = self.reward_model.compute(
            gap=gap,
            e_pos_local=e_pos_local,
            e_vel_local=e_vel_local,
            spacing_error=spacing_error,
            speed_error=speed_error,
            accel=next_state.accelerations[1:],
            jerk=jerk[1:],
            ttc=ttc,
            upstream_spacing_peak=upstream_spacing,
            upstream_speed_peak=upstream_speed,
        )
        reward = reward_components.total()

        self.state = next_state
        self.prev_accel = next_state.accelerations.copy()
        self.t += 1
        done = False

        obs = self._get_obs()
        info = {
            "gap": gap,
            "e_pos_local": e_pos_local,
            "e_vel_local": e_vel_local,
            "e_pos_leader": e_pos_leader,
            "e_vel_leader": e_vel_leader,
            "ttc": ttc,
            "reward_total": reward,
            "reward_collision": reward_components.collision,
            "reward_ttc": reward_components.ttc,
            "reward_tracking": reward_components.tracking,
            "reward_comfort": reward_components.comfort,
            "reward_string": reward_components.string,
            "reward_alive": reward_components.alive,
            "accel": next_state.accelerations.copy(),
            "jerk": jerk.copy(),
            "positions": next_state.positions.copy(),
            "velocities": next_state.velocities.copy(),
        }
        return StepResult(obs=obs, reward=reward, done=done, info=info)
