# Lunar Lander Reward Shaping Colab Notebook Design

**Date:** 2026-12-28
**Branch:** `feat/lunar-lander-colab-notebook`
**Source Spec:** `Training an AI to land a rocket with reward shaping_ how it works and how to build it.pdf`

## Intent & Goal
Provide a single, self-contained Google Colab notebook (`lunar_lander_reward_shaping.ipynb`) that implements the full Lunar Lander (`LunarLander-v3`) reinforcement learning and reward-shaping workflow from the PDF, runs reliably in Chrome on Google Colab without a GUI display, and can be downloaded back into this repository.

## Approaches Considered
1. **Single self-contained `.ipynb` + notebook-extracting `pytest` suite (Chosen):** All runtime code lives directly in `lunar_lander_reward_shaping.ipynb` so the user uploads one file to Colab and downloads one file back. Local `tests/test_wrappers.py` loads and tests the exact wrapper classes and notebook structure directly from the `.ipynb` JSON.
2. **Notebook importing local `.py` modules:** Cleaner Python imports locally, but breaks the single-file Google Colab upload/download workflow unless the user also mounts Drive or clones the repo in Colab. Rejected.

## Key Design Decisions
- **Headless Colab rendering:** Use `render_mode="rgb_array"` everywhere (never `render_mode="human"`), record with `gymnasium.wrappers.RecordVideo`, close environments before playback, and display `.mp4` clips inline with `IPython.display.Video(..., embed=True)`.
- **Colab dependency order:** Install `swig` before `gymnasium[box2d]`, `stable-baselines3`, and `moviepy` via `%pip`.
- **Configurable training budget:** Default `TOTAL_TIMESTEPS = 300_000` (fits all 3 PPO runs in ~10–15 minutes inside one Colab session) with a clear note to set `1_000_000` for full PDF/Hugging Face fidelity.
- **Reward wrappers:**
  - `HoverHackRewardWrapper`: adds `+1.0` per step when upright (`abs(theta) < 0.2`) and slow (`hypot(vx, vy) < 0.3`), demonstrating hovering reward hacking.
  - `PotentialTimeRewardWrapper`: adds potential-based improvement `curr_potential - prev_potential` minus `0.05` per step, rewarding progress toward the pad without paying for hovering.
- **Wrapper-off evaluation:** Evaluate all models over `n_eval_episodes=10` on plain `Monitor(gym.make("LunarLander-v3"))` with target mean reward `>= 200.0`.
