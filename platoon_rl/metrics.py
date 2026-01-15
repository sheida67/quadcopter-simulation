"""Metrics computation for platoon experiments."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class EpisodeMetrics:
    """Summary metrics for an episode."""

    collisions: int
    min_gap: float
    min_ttc: float
    ttc_below_threshold_pct: float
    peak_spacing_errors: List[float]
    peak_speed_errors: List[float]
    amp_spacing: List[float]
    amp_speed: List[float]
    mean_abs_jerk: float
    max_abs_accel: float


def compute_amplification(peaks: np.ndarray) -> np.ndarray:
    """Compute amplification ratios downstream."""

    amp = np.ones_like(peaks)
    for i in range(1, len(peaks)):
        denom = peaks[i - 1] if peaks[i - 1] > 1e-6 else 1.0
        amp[i] = peaks[i] / denom
    return amp


def summarize_episode(
    gaps: np.ndarray,
    ttcs: np.ndarray,
    spacing_errors: np.ndarray,
    speed_errors: np.ndarray,
    jerks: np.ndarray,
    accels: np.ndarray,
    ttc_threshold: float,
) -> EpisodeMetrics:
    """Summarize metrics for a single episode."""

    collisions = int(np.any(gaps < 0.5))
    min_gap = float(np.min(gaps))
    min_ttc = float(np.min(ttcs))
    ttc_below_threshold_pct = float(np.mean(ttcs < ttc_threshold))

    peak_spacing = np.max(np.abs(spacing_errors), axis=0)
    peak_speed = np.max(np.abs(speed_errors), axis=0)
    amp_spacing = compute_amplification(peak_spacing)
    amp_speed = compute_amplification(peak_speed)

    mean_abs_jerk = float(np.mean(np.abs(jerks)))
    max_abs_accel = float(np.max(np.abs(accels)))

    return EpisodeMetrics(
        collisions=collisions,
        min_gap=min_gap,
        min_ttc=min_ttc,
        ttc_below_threshold_pct=ttc_below_threshold_pct,
        peak_spacing_errors=peak_spacing.tolist(),
        peak_speed_errors=peak_speed.tolist(),
        amp_spacing=amp_spacing.tolist(),
        amp_speed=amp_speed.tolist(),
        mean_abs_jerk=mean_abs_jerk,
        max_abs_accel=max_abs_accel,
    )
