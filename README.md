# Adaptive Hybrid Error-Feedback Control for Cooperative Vehicle Platoons via Reinforcement Learning

This project implements a research-oriented, modular Python codebase for adaptive hybrid control of vehicle platoons using reinforcement learning. It simulates a leader and multiple followers in 1D, blends local (predecessor) and global (leader) feedback, and learns a switching policy for the blend coefficient.

## Key Features

- Microscopic platoon dynamics with acceleration and jerk limits.
- Hybrid local/leader feedback control with adaptive blending.
- PPO with GAE for online learning and parameter sharing across followers.
- Scenario suite designed to highlight hybrid benefits.
- Extensive logging of trajectories, errors, rewards, and scenario parameters.
- Evaluation with baselines, metrics, and plots.

## Project Structure

```
platoon_rl/
  __init__.py
  config.py
  dynamics.py
  controllers.py
  scenarios.py
  env.py
  reward.py
  metrics.py
  logging_utils.py
  policy.py
  ppo.py

scripts/
  train.py
  evaluate.py
```

## Installation

Use Python 3.10+ and install dependencies:

```
pip install -r requirements.txt
```

Suggested dependencies:

- numpy
- torch
- matplotlib

## Training

Train the adaptive hybrid policy using PPO:

```
python scripts/train.py --episodes 200 --steps 200 --seed 7
```

Outputs are stored under `logs/<run_id>/` with trajectories, signals, summaries, and checkpoints.

## Evaluation

Evaluate the learned policy and baselines:

```
python scripts/evaluate.py --checkpoint logs/<run_id>/checkpoint.pt --episodes 20
```

Plots and metric summaries are saved to `logs/<eval_run_id>/`.

## Notes

- Leader information is assumed perfectly available (no communication modeling).
- Evaluation includes baselines: pure local, pure leader, fixed hybrid, and learned adaptive.
- Scenarios include nominal cruise, braking pulse, stop-and-go, hard braking with short headway, and heterogeneous followers.
