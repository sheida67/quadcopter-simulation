"""Evaluate learned and baseline controllers."""
from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from platoon_rl.config import ProjectConfig
from platoon_rl.env import PlatoonEnv
from platoon_rl.logging_utils import append_csv, build_run_id, ensure_dir, write_json
from platoon_rl.metrics import summarize_episode
from platoon_rl.ppo import PPOTrainer
from platoon_rl.scenarios import ScenarioLibrary


BASELINES = {
    "pure_local": 1.0,
    "pure_leader": 0.0,
    "fixed_hybrid": 0.5,
    "adaptive": None,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate platoon controllers.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--num-followers", type=int, default=5)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument("--scenario-list", type=str, nargs="+", default=None)
    return parser.parse_args()


def run_episode(
    env: PlatoonEnv,
    trainer: PPOTrainer,
    action_set: Tuple[float, ...],
    steps: int,
    baseline: float | None,
    deterministic: bool,
) -> Dict[str, np.ndarray]:
    obs = env._get_obs()

    gaps = []
    ttcs = []
    spacing_errors = []
    speed_errors = []
    jerks = []
    accels = []
    alphas = []
    positions = []
    velocities = []
    rewards = []

    for _ in range(steps):
        if baseline is None:
            actions, _, _ = trainer.act(obs, deterministic=deterministic)
            alpha = np.array([action_set[a] for a in actions], dtype=float)
        else:
            alpha = np.full(env.platoon_cfg.num_followers, baseline, dtype=float)

        result = env.step(alpha)
        obs = result.obs

        gaps.append(result.info["gap"])
        ttcs.append(result.info["ttc"])
        spacing_errors.append(result.info["e_pos_local"])
        speed_errors.append(result.info["e_vel_local"])
        jerks.append(result.info["jerk"][1:])
        accels.append(result.info["accel"][1:])
        alphas.append(alpha)
        positions.append(result.info["positions"])
        velocities.append(result.info["velocities"])
        rewards.append(result.reward)

    return {
        "gaps": np.stack(gaps),
        "ttcs": np.stack(ttcs),
        "spacing_errors": np.stack(spacing_errors),
        "speed_errors": np.stack(speed_errors),
        "jerks": np.stack(jerks),
        "accels": np.stack(accels),
        "alphas": np.stack(alphas),
        "positions": np.stack(positions),
        "velocities": np.stack(velocities),
        "rewards": np.stack(rewards),
    }


def plot_episode(run_dir: str, label: str, data: Dict[str, np.ndarray]) -> None:
    plots_dir = os.path.join(run_dir, "plots")
    ensure_dir(plots_dir)
    t = np.arange(data["velocities"].shape[0])

    plt.figure(figsize=(10, 4))
    for idx in range(data["velocities"].shape[1]):
        style = "--" if idx == 0 else "-"
        plt.plot(t, data["velocities"][:, idx], style, label=f"veh {idx}")
    plt.xlabel("t")
    plt.ylabel("speed")
    plt.title(f"Speeds ({label})")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, f"speeds_{label}.png"))
    plt.close()

    plt.figure(figsize=(10, 4))
    for idx in range(data["spacing_errors"].shape[1]):
        plt.plot(t, data["spacing_errors"][:, idx], label=f"f{idx+1}")
    plt.xlabel("t")
    plt.ylabel("spacing error")
    plt.title(f"Spacing errors ({label})")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, f"spacing_error_{label}.png"))
    plt.close()

    if data["alphas"] is not None:
        plt.figure(figsize=(10, 4))
        for idx in range(data["alphas"].shape[1]):
            plt.plot(t, data["alphas"][:, idx], label=f"f{idx+1}")
        plt.xlabel("t")
        plt.ylabel("alpha")
        plt.title(f"Alpha schedule ({label})")
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, f"alpha_{label}.png"))
        plt.close()


def main() -> None:
    args = parse_args()
    cfg = ProjectConfig()
    cfg.platoon.num_followers = args.num_followers
    cfg.dynamics.dt = args.dt

    rng = np.random.default_rng(args.seed)
    env = PlatoonEnv(cfg.dynamics, cfg.platoon, cfg.reward)
    scenario_lib = ScenarioLibrary(cfg.platoon.num_followers, rng)

    obs_dim = 9
    trainer = PPOTrainer(obs_dim, len(cfg.action_set), cfg.ppo)
    trainer.load(args.checkpoint)

    run_id = build_run_id("eval")
    run_dir = os.path.join(args.log_dir, run_id)
    ensure_dir(run_dir)

    scenarios = args.scenario_list or list(cfg.training.scenario_mix)

    summary_path = os.path.join(run_dir, "episode_summary.csv")
    summary_fields = [
        "scenario",
        "baseline",
        "episode",
        "return",
        "collisions",
        "min_gap",
        "min_ttc",
        "mean_amp_spacing",
        "mean_amp_speed",
        "mean_jerk",
        "max_accel",
    ]

    for scenario_name in scenarios:
        for baseline_name, baseline_alpha in BASELINES.items():
            for ep in range(args.episodes):
                params = scenario_lib.sample(scenario_name)
                env.reset(params)
                data = run_episode(
                    env,
                    trainer,
                    cfg.action_set,
                    cfg.training.steps_per_episode,
                    baseline_alpha,
                    deterministic=True,
                )

                metrics = summarize_episode(
                    data["gaps"],
                    data["ttcs"],
                    data["spacing_errors"],
                    data["speed_errors"],
                    data["jerks"],
                    data["accels"],
                    cfg.reward.ttc_threshold,
                )

                summary_row = {
                    "scenario": scenario_name,
                    "baseline": baseline_name,
                    "episode": ep,
                    "return": float(np.sum(data["rewards"])),
                    "collisions": metrics.collisions,
                    "min_gap": metrics.min_gap,
                    "min_ttc": metrics.min_ttc,
                    "mean_amp_spacing": float(np.mean(metrics.amp_spacing)),
                    "mean_amp_speed": float(np.mean(metrics.amp_speed)),
                    "mean_jerk": metrics.mean_abs_jerk,
                    "max_accel": metrics.max_abs_accel,
                }

                append_csv(summary_path, summary_fields, [summary_row])

                if ep == 0:
                    label = f"{scenario_name}_{baseline_name}"
                    plot_episode(run_dir, label, data)

    meta = {
        "config": {
            "dynamics": asdict(cfg.dynamics),
            "platoon": asdict(cfg.platoon),
            "reward": asdict(cfg.reward),
            "ppo": asdict(cfg.ppo),
        },
        "scenarios": scenarios,
    }
    write_json(os.path.join(run_dir, "meta.json"), meta)

    print(f"Evaluation complete. Logs saved to {run_dir}")


if __name__ == "__main__":
    main()
