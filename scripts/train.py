"""Train PPO policy for adaptive hybrid platoon control."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np
import torch

from platoon_rl.config import ProjectConfig
from platoon_rl.env import PlatoonEnv
from platoon_rl.logging_utils import append_csv, build_run_id, ensure_dir, write_json
from platoon_rl.metrics import summarize_episode
from platoon_rl.ppo import PPOTrainer, RolloutBatch
from platoon_rl.scenarios import ScenarioLibrary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train adaptive hybrid platoon controller.")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-followers", type=int, default=5)
    parser.add_argument("--dt", type=float, default=0.1)
    parser.add_argument("--scenario-mix", type=str, nargs="+", default=None)
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--eval-episodes", type=int, default=5)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    gamma: float,
    lam: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute GAE advantages and returns."""

    num_steps, num_agents = rewards.shape
    advantages = np.zeros_like(rewards)
    last_gae = np.zeros(num_agents)
    for t in reversed(range(num_steps)):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        last_gae = delta + gamma * lam * last_gae
        advantages[t] = last_gae
    returns = advantages + values[:-1]
    return advantages, returns


def main() -> None:
    args = parse_args()
    cfg = ProjectConfig()
    cfg.training.episodes = args.episodes
    cfg.training.steps_per_episode = args.steps
    cfg.training.seed = args.seed
    cfg.platoon.num_followers = args.num_followers
    cfg.dynamics.dt = args.dt
    cfg.logging.log_dir = args.log_dir
    if args.scenario_mix:
        cfg.training.scenario_mix = args.scenario_mix

    set_seed(cfg.training.seed)
    rng = np.random.default_rng(cfg.training.seed)

    env = PlatoonEnv(cfg.dynamics, cfg.platoon, cfg.reward)
    scenario_lib = ScenarioLibrary(cfg.platoon.num_followers, rng)

    obs_dim = 9
    trainer = PPOTrainer(obs_dim, len(cfg.action_set), cfg.ppo)

    run_id = build_run_id("train")
    run_dir = os.path.join(cfg.logging.log_dir, run_id)
    ensure_dir(run_dir)
    ensure_dir(os.path.join(run_dir, "plots"))

    meta = {
        "config": {
            "dynamics": asdict(cfg.dynamics),
            "platoon": asdict(cfg.platoon),
            "reward": asdict(cfg.reward),
            "ppo": asdict(cfg.ppo),
            "training": asdict(cfg.training),
        },
        "scenario_mix": list(cfg.training.scenario_mix),
        "git_commit": get_git_commit(),
    }
    write_json(os.path.join(run_dir, "meta.json"), meta)

    traj_path = os.path.join(run_dir, "traj.csv")
    signals_path = os.path.join(run_dir, "signals.csv")
    summary_path = os.path.join(run_dir, "episode_summary.csv")

    best_score = None

    for episode in range(cfg.training.episodes):
        scenario_name = rng.choice(cfg.training.scenario_mix)
        params = scenario_lib.sample(scenario_name)
        obs = env.reset(params)

        rollout_obs: List[np.ndarray] = []
        rollout_actions: List[np.ndarray] = []
        rollout_logp: List[np.ndarray] = []
        rollout_values: List[np.ndarray] = []
        rollout_rewards: List[np.ndarray] = []

        traj_rows: List[Dict[str, float]] = []
        signal_rows: List[Dict[str, float]] = []

        gaps = []
        ttcs = []
        spacing_errors = []
        speed_errors = []
        jerks = []
        accels = []

        for t in range(cfg.training.steps_per_episode):
            actions, logp, values = trainer.act(obs, deterministic=False)
            alpha = np.array([cfg.action_set[a] for a in actions], dtype=float)

            result = env.step(alpha)
            rollout_obs.append(obs)
            rollout_actions.append(actions)
            rollout_logp.append(logp)
            rollout_values.append(values)
            rollout_rewards.append(result.reward)

            for veh_id in range(cfg.platoon.num_followers + 1):
                traj_rows.append(
                    {
                        "episode": episode,
                        "t": t,
                        "veh_id": veh_id,
                        "x": result.info["positions"][veh_id],
                        "v": result.info["velocities"][veh_id],
                        "a": result.info["accel"][veh_id],
                        "alpha": float(alpha[veh_id - 1]) if veh_id > 0 else 0.0,
                        "scenario": scenario_name,
                    }
                )
            for idx in range(cfg.platoon.num_followers):
                signal_rows.append(
                    {
                        "episode": episode,
                        "t": t,
                        "i": idx + 1,
                        "gap": result.info["gap"][idx],
                        "e_pos_local": result.info["e_pos_local"][idx],
                        "e_vel_local": result.info["e_vel_local"][idx],
                        "e_pos_leader": result.info["e_pos_leader"][idx],
                        "e_vel_leader": result.info["e_vel_leader"][idx],
                        "ttc": result.info["ttc"][idx],
                        "alpha": alpha[idx],
                        "action": actions[idx],
                        "reward_total": result.info["reward_total"][idx],
                        "reward_collision": result.info["reward_collision"][idx],
                        "reward_ttc": result.info["reward_ttc"][idx],
                        "reward_tracking": result.info["reward_tracking"][idx],
                        "reward_comfort": result.info["reward_comfort"][idx],
                        "reward_string": result.info["reward_string"][idx],
                        "reward_alive": result.info["reward_alive"][idx],
                        "headway": params.headway,
                        "braking_intensity": params.braking_intensity,
                        "hetero_scale": params.hetero_scale[idx],
                        "scenario": scenario_name,
                    }
                )

            gaps.append(result.info["gap"])
            ttcs.append(result.info["ttc"])
            spacing_errors.append(result.info["e_pos_local"])
            speed_errors.append(result.info["e_vel_local"])
            jerks.append(result.info["jerk"][1:])
            accels.append(result.info["accel"][1:])

            obs = result.obs

        gaps_arr = np.stack(gaps)
        ttcs_arr = np.stack(ttcs)
        spacing_arr = np.stack(spacing_errors)
        speed_arr = np.stack(speed_errors)
        jerks_arr = np.stack(jerks)
        accels_arr = np.stack(accels)

        metrics = summarize_episode(
            gaps_arr,
            ttcs_arr,
            spacing_arr,
            speed_arr,
            jerks_arr,
            accels_arr,
            cfg.reward.ttc_threshold,
        )

        value_tail = np.zeros((1, cfg.platoon.num_followers))
        values = np.vstack([np.stack(rollout_values), value_tail])
        rewards = np.stack(rollout_rewards)
        advantages, returns = compute_gae(rewards, values, cfg.ppo.gamma, cfg.ppo.gae_lambda)

        batch = RolloutBatch(
            obs=torch.as_tensor(np.vstack(rollout_obs), dtype=torch.float32),
            actions=torch.as_tensor(np.hstack(rollout_actions), dtype=torch.int64),
            log_probs=torch.as_tensor(np.hstack(rollout_logp), dtype=torch.float32),
            returns=torch.as_tensor(returns.reshape(-1), dtype=torch.float32),
            advantages=torch.as_tensor(advantages.reshape(-1), dtype=torch.float32),
        )
        update_metrics = trainer.update(batch)

        append_csv(
            traj_path,
            ["episode", "t", "veh_id", "x", "v", "a", "alpha", "scenario"],
            traj_rows,
        )
        append_csv(
            signals_path,
            [
                "episode",
                "t",
                "i",
                "gap",
                "e_pos_local",
                "e_vel_local",
                "e_pos_leader",
                "e_vel_leader",
                "ttc",
                "alpha",
                "action",
                "reward_total",
                "reward_collision",
                "reward_ttc",
                "reward_tracking",
                "reward_comfort",
                "reward_string",
                "reward_alive",
                "headway",
                "braking_intensity",
                "hetero_scale",
                "scenario",
            ],
            signal_rows,
        )

        summary_row = {
            "episode": episode,
            "scenario": scenario_name,
            "return": float(np.sum(rewards)),
            "collisions": metrics.collisions,
            "min_gap": metrics.min_gap,
            "min_ttc": metrics.min_ttc,
            "mean_amp_spacing": float(np.mean(metrics.amp_spacing)),
            "mean_amp_speed": float(np.mean(metrics.amp_speed)),
            "mean_jerk": metrics.mean_abs_jerk,
            "max_accel": metrics.max_abs_accel,
            "policy_loss": update_metrics["policy_loss"],
            "value_loss": update_metrics["value_loss"],
            "entropy": update_metrics["entropy"],
        }
        append_csv(
            summary_path,
            [
                "episode",
                "scenario",
                "return",
                "collisions",
                "min_gap",
                "min_ttc",
                "mean_amp_spacing",
                "mean_amp_speed",
                "mean_jerk",
                "max_accel",
                "policy_loss",
                "value_loss",
                "entropy",
            ],
            [summary_row],
        )

        score = (-metrics.collisions, -np.mean(metrics.amp_spacing), np.sum(rewards))
        if best_score is None or score > best_score:
            best_score = score
            trainer.save(os.path.join(run_dir, "checkpoint.pt"), {"score": score})

        if (episode + 1) % cfg.training.eval_interval == 0:
            print(
                f"Episode {episode + 1}: return={summary_row['return']:.2f}, "
                f"collisions={metrics.collisions}, amp_spacing={summary_row['mean_amp_spacing']:.2f}"
            )

    print(f"Training complete. Logs saved to {run_dir}")


if __name__ == "__main__":
    main()
