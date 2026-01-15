"""Scenario definitions for leader behavior and platoon parameters."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class ScenarioParams:
    """Container for scenario configuration sampled per episode."""

    headway: float
    leader_profile: str
    braking_intensity: float
    braking_window: Tuple[int, int]
    sinusoid_amp: float
    sinusoid_period: float
    hetero_scale: np.ndarray


class ScenarioLibrary:
    """Collection of scenario parameter samplers."""

    def __init__(self, num_followers: int, rng: np.random.Generator) -> None:
        self.num_followers = num_followers
        self.rng = rng

    def sample(self, name: str) -> ScenarioParams:
        """Sample scenario-specific parameters."""

        if name == "NominalCruise":
            return ScenarioParams(
                headway=1.2,
                leader_profile="cruise",
                braking_intensity=-2.5,
                braking_window=(30, 60),
                sinusoid_amp=0.0,
                sinusoid_period=60.0,
                hetero_scale=np.ones(self.num_followers),
            )
        if name == "BrakingPulse":
            return ScenarioParams(
                headway=1.2,
                leader_profile="brake",
                braking_intensity=-3.5,
                braking_window=(30, 60),
                sinusoid_amp=0.0,
                sinusoid_period=60.0,
                hetero_scale=np.ones(self.num_followers),
            )
        if name == "StopAndGo":
            return ScenarioParams(
                headway=1.2,
                leader_profile="sinusoid",
                braking_intensity=-2.0,
                braking_window=(30, 60),
                sinusoid_amp=2.0,
                sinusoid_period=50.0,
                hetero_scale=np.ones(self.num_followers),
            )
        if name == "HardBrakingShortHeadway":
            headway = self.rng.uniform(0.6, 1.2)
            return ScenarioParams(
                headway=headway,
                leader_profile="brake",
                braking_intensity=-4.0,
                braking_window=(25, 55),
                sinusoid_amp=0.0,
                sinusoid_period=50.0,
                hetero_scale=np.ones(self.num_followers),
            )
        if name == "HeterogeneousPlatoon":
            hetero = self.rng.uniform(0.7, 1.3, size=self.num_followers)
            return ScenarioParams(
                headway=1.1,
                leader_profile="brake",
                braking_intensity=-3.0,
                braking_window=(35, 65),
                sinusoid_amp=0.0,
                sinusoid_period=50.0,
                hetero_scale=hetero,
            )
        raise ValueError(f"Unknown scenario: {name}")


def leader_accel(
    t: int,
    dt: float,
    params: ScenarioParams,
) -> float:
    """Compute leader acceleration given scenario params."""

    if params.leader_profile == "cruise":
        return 0.0
    if params.leader_profile == "brake":
        start, end = params.braking_window
        return params.braking_intensity if start <= t <= end else 0.0
    if params.leader_profile == "sinusoid":
        omega = 2.0 * np.pi / params.sinusoid_period
        return params.sinusoid_amp * np.sin(omega * t * dt)
    raise ValueError(f"Unknown leader profile: {params.leader_profile}")
