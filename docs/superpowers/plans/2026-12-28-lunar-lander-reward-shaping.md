# Lunar Lander Reward Shaping Colab Notebook Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify a single self-contained Google Colab notebook (`lunar_lander_reward_shaping.ipynb`) implementing random baseline, baseline PPO, broken hover-hacking wrapper, fixed potential+time wrapper, wrapper-off evaluation (>=10 episodes, target >=200), and inline MP4 playback, plus automated tests and README instructions.

**Architecture:** All runtime code resides inside `lunar_lander_reward_shaping.ipynb` cells so it uploads/runs standalone in Chrome Colab. A lightweight test suite (`tests/test_notebook.py`) parses the notebook JSON, validates Colab compatibility rules, and executes the extracted wrapper classes against synthetic/real Gymnasium observations to guarantee correctness.

**Tech Stack:** Python 3.10+, `swig`, `gymnasium[box2d]` (`LunarLander-v3`), `stable-baselines3` (`PPO`), `moviepy`, `nbformat`, `pytest`.

**Spec:** `docs/superpowers/specs/2026-12-28-lunar-lander-colab-design.md`

## Global Constraints

- Single self-contained notebook file at repo root: `lunar_lander_reward_shaping.ipynb`.
- Must install `swig` before `gymnasium[box2d]` on Linux/Colab.
- Must use `LunarLander-v3` (never `LunarLander-v2`).
- Must use `render_mode="rgb_array"` (never `render_mode="human"`).
- Must evaluate all models over `>= 10` episodes with custom reward wrappers OFF (`evaluate_policy(..., n_eval_episodes=10)`).
- Must embed/display recorded `.mp4` videos inline in Colab after calling `env.close()`.

## Review Focus

- Calling `IPython.display.Video` before `env.close()` produces a corrupt/unfinalized MP4 in `RecordVideo`.
- Hovering in place under `PotentialTimeRewardWrapper` must yield negative net shaped delta (no infinite-hovering loophole).
- `HoverHackRewardWrapper` must pay `+1.0` when upright and slow, and `0.0` bonus when tilted or moving fast.
- Using `render_mode="human"` or `LunarLander-v2` anywhere in code cells breaks Colab execution.
- `RecordVideo` episode triggers must record episode 0 cleanly and locate the generated `.mp4` without hardcoded fragile filenames.

---

### Task 1: Notebook Contract & Wrapper Tests (TDD RED)

**Files:**
- Create: `tests/test_notebook.py`

**Interfaces:**
- Produces: `tests/test_notebook.py` expecting `lunar_lander_reward_shaping.ipynb` with valid nbformat v4 structure, Colab setup cells, `HoverHackRewardWrapper`, `PotentialTimeRewardWrapper`, and helper functions.

- [ ] **Step 1: Write failing tests in `tests/test_notebook.py`**
  Tests assert:
  - `lunar_lander_reward_shaping.ipynb` exists and parses cleanly via `nbformat.read(..., as_version=4)`.
  - No code cell contains `LunarLander-v2` or `render_mode="human"` / `render_mode='human'`.
  - Setup cell installs `swig` before `gymnasium[box2d]`, `stable-baselines3`, `moviepy`.
  - Extracted `HoverHackRewardWrapper` adds `+1.0` when upright & slow and `+0.0` when tilted or fast, without mutating observations/terminated/truncated/info.
  - Extracted `PotentialTimeRewardWrapper` rewards moving closer/slower/upright (`delta > 0`), penalizes hovering in identical state (`-time_penalty < 0`), and resets `prev_potential` cleanly on `reset()`.
  - Notebook includes `evaluate_policy` with `n_eval_episodes >= 10` on plain `LunarLander-v3` (wrapper off).

- [ ] **Step 2: Run pytest to verify RED failure**
  Run: `pytest tests/test_notebook.py -v`
  Expected: FAIL (`FileNotFoundError` because `lunar_lander_reward_shaping.ipynb` does not exist yet).

---

### Task 2: Build `lunar_lander_reward_shaping.ipynb` (TDD GREEN)

**Files:**
- Create: `lunar_lander_reward_shaping.ipynb`

**Interfaces:**
- Consumes: Task 1 contract in `tests/test_notebook.py`
- Produces: `lunar_lander_reward_shaping.ipynb` with markdown explanations and runnable Colab cells.

- [ ] **Step 1: Generate `lunar_lander_reward_shaping.ipynb`**
  Cells in order:
  1. Markdown intro & PDF attribution + Colab instructions.
  2. Colab dependency install (`apt-get install -y swig` + `%pip install -q "gymnasium[box2d]" stable-baselines3 moviepy`).
  3. Config & imports (`SEED = 42`, `TOTAL_TIMESTEPS = 300_000`, `EVAL_EPISODES = 10`, output dirs, `record_and_play(...)` helper).
  4. Random baseline on `LunarLander-v3` (`render_mode="rgb_array"`), printing the 8-number observation table and playing the crash clip.
  5. Baseline `PPO("MlpPolicy", ...)` training (`ep_rew_mean` logged), model save/reload, landing clip recording & playback.
  6. Custom wrappers (`HoverHackRewardWrapper` and `PotentialTimeRewardWrapper`) + inline sanity-check assertions.
  7. Train & record `ppo_hover_hack` (broken) and `ppo_fixed` (fixed) models.
  8. Wrapper-off evaluation (`>= 10` episodes) across Random, Baseline, Hover Hack, and Fixed models + summary table.

- [ ] **Step 2: Run pytest to verify GREEN**
  Run: `pytest tests/test_notebook.py -v`
  Expected: PASS (all tests green).

- [ ] **Step 3: Local execution verification in `.venv` (smoke test)**
  Create `.venv` (if `gymnasium[box2d]` installs cleanly on macOS), run an executed smoke test of the notebook logic (`TOTAL_TIMESTEPS` overridden to a tiny smoke count or wrapper+PPO+RecordVideo check) to prove imports, Box2D physics, PPO training, and `.mp4` generation work without errors.

---

### Task 3: Update `README.md` & Whole-Branch Review

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update `README.md`** with concise usage instructions for opening `lunar_lander_reward_shaping.ipynb` in Google Colab in Chrome, running it, and downloading it back into the repo.
- [ ] **Step 2: Run full test suite & git diff check**
  Run: `pytest -v && git status`
  Expected: All tests pass and working tree is clean on commit.
