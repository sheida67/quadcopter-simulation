"""Configuration dataclasses and defaults for platoon RL."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple


@dataclass
class DynamicsConfig:
    """Physical and simulation settings."""

    dt: float = 0.1
    v_min: float = 0.0
    v_max: float = 35.0
    a_min: float = -5.0
    a_max: float = 3.0
    jerk_max: float = 8.0


@dataclass
class PlatoonConfig:
    """Platoon geometry and controller gains."""

    num_followers: int = 5
    s0: float = 5.0
    headway: float = 1.2
    kp: float = 0.6
    kv: float = 0.9


@dataclass
class RewardConfig:
    """Reward weights and thresholds."""

    collision_gap: float = 0.5
    ttc_threshold: float = 2.0
    w_collision: float = -50.0
    w_ttc: float = -5.0
    w_pos: float = -0.5
    w_vel: float = -0.2
    w_accel: float = -0.05
    w_jerk: float = -0.02
    w_string: float = -0.3
    alive_reward: float = 0.2
    curriculum_phase: int = 3


@dataclass
class PPOConfig:
    """PPO hyperparameters."""

    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    policy_lr: float = 3e-4
    value_lr: float = 1e-3
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    batch_size: int = 512
    epochs: int = 8


@dataclass
class TrainingConfig:
    """Training loop settings."""

    episodes: int = 200
    steps_per_episode: int = 200
    eval_interval: int = 20
    eval_episodes: int = 5
    seed: int = 7
    scenario_mix: Sequence[str] = field(
        default_factory=lambda: [
            "NominalCruise",
            "BrakingPulse",
            "StopAndGo",
            "HardBrakingShortHeadway",
            "HeterogeneousPlatoon",
        ]
    )


@dataclass
class LoggingConfig:
    """Logging output settings."""

    log_dir: str = "logs"


@dataclass
class ProjectConfig:
    """Aggregate configuration."""

    dynamics: DynamicsConfig = field(default_factory=DynamicsConfig)
    platoon: PlatoonConfig = field(default_factory=PlatoonConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    action_set: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)

    def obs_scales(self) -> dict:
        """Return normalization scales for observations."""

        return {
            "pos": 10.0,
            "pos_leader": 30.0,
            "vel": 10.0,
            "accel": 5.0,
        }
