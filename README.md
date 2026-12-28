# landing-a-rocket

Training a reinforcement learning agent (`PPO` via Stable-Baselines3) to land a rocket in Gymnasium's `LunarLander-v3`—demonstrating **how reward shaping works**, **how a naive bonus causes hovering reward hacking**, and **how potential-based reward shaping fixes it**.

> Built from *Training an AI to land a rocket with reward shaping: how it works and how to build it* by Hari (`@harixganesh`) and tuned with Hugging Face Deep RL Course Unit 1 `PPO` hyperparameters (`16` parallel envs, `1,000,000` timesteps).

---

## Visual Results

### 1. All 4 Strategies Side-by-Side (Same Seed)
Random actions crash, the built-in reward lands cleanly, the `+1/frame` bonus hovers near the top of the screen for ~1,000 frames, and the potential-delta + time-fee wrapper lands with the highest evaluation score.

![Side-by-side comparison of Random, Baseline PPO, Hover Hack PPO, and Potential + Time PPO](videos/comparison_grid.gif)

### 2. How the Model Adapts (`0% → 25% → 50% → 100%` of 1M Steps)
Snapshots saved during training of `PotentialTimeRewardWrapper` show the progression from firing blindly off-screen (`-824.8`) to controlling tilt (`-74.0`), approaching the pad (`+148.6`), and landing softly between the flags (`+245.1`).

![Model adaptation across 0%, 25%, 50%, and 100% of 1M training steps](videos/adaptation_evolution.gif)

### 3. Learning Curves During Training
Smoothed episode reward across `1,000,000` timesteps (`16` parallel environments). **Hover Hack PPO** plateaus around `+75` shaped reward because it stalls until the 1,000-step cutoff instead of landing, while **Baseline PPO** and **Potential + Time PPO (Fixed)** cross the `200` solved line around `800k` steps.

![Smoothed episode reward curves for Baseline PPO, Hover Hack PPO, and Potential + Time PPO](videos/learning_curves.png)

---

## 10-Episode Benchmark (Custom Wrappers OFF)

Every policy is evaluated on the **unwrapped** `LunarLander-v3` environment (`deterministic=True`, `10` episodes) so custom shaping terms never inflate test scores. Gymnasium considers `LunarLander-v3` solved at an average score of **`200.0`+**.

| Policy | Training Reward | Mean Eval Reward | Std Dev | Mean Episode Steps | Solved (`>= 200`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Random Baseline** | Untrained | `-162.56` | `62.25` | `90.3` | NO |
| **Baseline PPO** | Built-in `LunarLander-v3` | `264.61` | `21.58` | `285.5` | **YES** |
| **Hover Hack PPO (Broken)** | Built-in + `HoverHackRewardWrapper` | `7.08` | `53.47` | `995.2` *(Hover)* | NO |
| **Potential + Time PPO (Fixed)** | Built-in + `PotentialTimeRewardWrapper` | **`274.37`** | **`14.49`** | `315.1` | **YES** |

---

## How It Works

### Observation & Action Space (`LunarLander-v3`, 50 FPS)
The policy receives an 8-number state vector (no pixels) and picks one of four discrete actions each frame:

| # | Observation | Description | Actions (4 Discrete) |
| :-: | :--- | :--- | :--- |
| 1 | `x` | Horizontal offset from landing pad | `0`: Do nothing |
| 2 | `y` | Height above landing pad | `1`: Fire left orientation engine |
| 3 | `vx` | Horizontal speed | `2`: Fire main engine |
| 4 | `vy` | Vertical speed | `3`: Fire right orientation engine |
| 5 | `angle` | Tilt in radians (`0` = upright) | |
| 6 | `angular_vel` | Spin speed | |
| 7 | `left_leg` | Left leg ground contact (`0` or `1`) | |
| 8 | `right_leg` | Right leg ground contact (`0` or `1`) | |

### The Bug: Reward Hacking (`HoverHackRewardWrapper`)
Adding `+1.0` per frame whenever the rocket is upright (`|angle| < 0.2`) and slow (`speed < 0.3`) makes hovering more profitable than landing:

```python
class HoverHackRewardWrapper(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        speed = float(np.hypot(obs[2], obs[3]))
        upright = abs(float(obs[4])) < 0.2
        if upright and speed < 0.3:
            reward += 1.0  # Pays for staying in place; landing stops the payout
        return obs, reward, terminated, truncated, info
```

Because an episode caps at `1,000` frames and landing terminates the episode immediately, PPO learns to float near the top of the frame collecting frame bonuses (`995.2` mean steps, `7.08` unwrapped eval score).

### The Fix: Potential Delta + Time Fee (`PotentialTimeRewardWrapper`)
Instead of paying for *being* in a good state, pay only for frame-to-frame *improvement* toward landing (`curr_potential - prev_potential`) and subtract a small `-0.02` fee per frame:

```python
class PotentialTimeRewardWrapper(gym.Wrapper):
    def __init__(self, env, time_penalty=0.02):
        super().__init__(env)
        self.time_penalty = time_penalty
        self.prev_potential = 0.0

    @staticmethod
    def _potential(obs):
        dist = float(np.hypot(obs[0], obs[1]))
        speed = float(np.hypot(obs[2], obs[3]))
        tilt = abs(float(obs[4]))
        legs = float(obs[6] + obs[7])
        return -(10.0 * dist + 10.0 * speed + 15.0 * tilt) + 5.0 * legs

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        curr_potential = self._potential(obs)
        shaping = (curr_potential - self.prev_potential) - self.time_penalty
        self.prev_potential = curr_potential
        return obs, reward + shaping, terminated, truncated, info
```

Hovering in place now produces `0` potential gain and `-0.02` per frame, so PPO returns to landing cleanly between the flags (`274.37 ± 14.49`).

---

## Run in Google Colab (Chrome)

1. Open [Google Colab](https://colab.research.google.com/) in Chrome and choose **Upload** → select [lunar_lander_reward_shaping.ipynb](lunar_lander_reward_shaping.ipynb).
2. Click **Runtime → Run all**.
   - Installs `swig` before `gymnasium[box2d]` so Box2D builds cleanly on Linux/Colab.
   - Uses `render_mode="rgb_array"` (headless-safe; never uses `render_mode="human"`).
   - Trains `PPO("MlpPolicy")` across `N_ENVS = 16` environments for `TOTAL_TIMESTEPS = 1_000_000` per model.
   - Displays individual `width=720` clips, `1200×880` (`width=960`) adaptation & comparison videos, learning curves, and the 10-episode wrapper-off table.
3. Optional: choose **File → Download → Download .ipynb** to save your executed copy back into this folder.

---

## Run & Verify Locally

```bash
# Create virtual environment and install dependencies (macOS arm64 has Box2D wheels; Linux needs swig first)
python3 -m venv .venv
.venv/bin/pip install "gymnasium[box2d]" stable-baselines3 moviepy matplotlib pillow nbformat pytest ipython

# Run contract & wrapper tests
.venv/bin/pytest tests/test_notebook.py -v
```

---

## Repository Structure

```text
landing-a-rocket/
├── lunar_lander_reward_shaping.ipynb     # Self-contained Google Colab notebook
├── videos/
│   ├── comparison_grid.gif / .mp4        # 4-strategy side-by-side clip (1200x880)
│   ├── adaptation_evolution.gif / .mp4   # 0% -> 25% -> 50% -> 100% progression (1200x880)
│   ├── learning_curves.png               # Smoothed training reward plot
│   ├── random/                           # Random crash clip
│   ├── baseline/                         # Baseline PPO landing clip
│   ├── hover_hack/                       # Hover-hacking failure clip
│   └── fixed/                            # Fixed Potential+Time landing clip
├── linkedin/
│   ├── carousel_lunar_lander_reward_shaping.pdf  # 7-slide 1080x1350 LinkedIn Carousel PDF
│   ├── linkedin_post.md                          # Copy-ready post variants
│   ├── project_section.md                        # Copy-ready LinkedIn Projects description
│   ├── README.md                                 # Upload instructions
│   └── images/                                   # Static PNG snapshots & summary card
├── tests/
│   └── test_notebook.py                  # Notebook & reward wrapper verification tests
└── docs/                                 # Design spec and implementation plan
```
