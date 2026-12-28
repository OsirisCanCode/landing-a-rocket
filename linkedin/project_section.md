# LinkedIn Profile → Projects Section

Go to **LinkedIn Profile → Add profile section → Recommended (or Additional) → Add project**, and paste the fields below.

---

## Project Name
`LunarLander-v3 Reward Shaping & Reward Hacking Demo (PPO)`

## Description (Copy-paste ready — ~1,150 characters, well under LinkedIn's 2,000-character limit)

Trained Proximal Policy Optimization (PPO) agents in Gymnasium `LunarLander-v3` using Stable-Baselines3 and PyTorch to demonstrate reinforcement learning, reward hacking, and potential-based reward shaping.

Key work & findings:
- Built a reproducible Google Colab notebook training `PPO("MlpPolicy")` across 16 parallel environments for 1,000,000 timesteps per policy.
- Induced reward hacking with a naive `+1.0/frame` state-based bonus (`HoverHackRewardWrapper`), causing the agent to hover near the top of the frame until the 1,000-step limit (`7.08` raw eval mean over `995.2` mean steps).
- Fixed the behavior using `PotentialTimeRewardWrapper` (frame-to-frame potential progress across distance, speed, tilt, and leg contact minus a `-0.02/step` time penalty), achieving `274.37 ± 14.49` over 10 wrapper-off evaluation episodes (beating the `264.61 ± 21.58` baseline and the `200` solved threshold).
- Automated `1200×880` side-by-side checkpoint evolution (`0% → 25% → 50% → 100%`) and 4-strategy comparison videos, smoothed Monitor learning curves, and a `pytest` contract suite.

## Skills to Tag on the Project
- Reinforcement Learning
- Python
- PyTorch
- Gymnasium
- Stable-Baselines3
- Machine Learning

## Media to Attach in the Projects Section
Attach these files from [linkedin/images/](./images) and [videos/](../videos):
1. [01_comparison_snapshot.png](./images/01_comparison_snapshot.png) — 4-strategy visual comparison (Crash vs. Baseline vs. Hovering vs. Fixed)
2. [02_adaptation_progression.png](./images/02_adaptation_progression.png) — Checkpoint adaptation from `0%` to `100%` of training
3. [03_learning_curves.png](./images/03_learning_curves.png) — Smoothed episode reward plot across 1M steps
4. [04_results_summary_card.png](./images/04_results_summary_card.png) — 10-episode wrapper-off benchmark table card
5. **Link:** Your GitHub repository URL (`https://github.com/OsirisCanCode/landing-a-rocket`)
