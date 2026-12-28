# LinkedIn Post Templates

Pick either option below. **Option 1** is written specifically to accompany [carousel_lunar_lander_reward_shaping.pdf](./carousel_lunar_lander_reward_shaping.pdf) uploaded as a LinkedIn **Document** post (so readers can swipe through the 7 slides).

---

## Option 1 — Carousel Post (Recommended with `carousel_lunar_lander_reward_shaping.pdf`)

I trained an RL rocket to land in Gymnasium's `LunarLander-v3`—and broke it on purpose to watch reward hacking happen in real time.

When I added a bonus that sounded harmless (`+1.0` per frame whenever the rocket stayed upright and slow), the training reward climbed. Then I watched the rollout video.

The rocket wasn't landing at all. It parked near the top of the screen and hovered until the 1,000-frame episode limit. Landing *ended* the episode and cut off the `+1/frame` payout, so hovering beat landing.

Evaluated across 10 episodes with the custom wrapper turned off (`>= 200` is solved):
- Random baseline: `-162.56` (mean `90.3` steps)
- Baseline PPO (`1M` steps × `16` envs): `264.61` (`285.5` steps — Solved)
- Hover Hack PPO (broken wrapper): `7.08` (`995.2` steps — hovering forever)
- Potential + Time PPO (fixed wrapper): `274.37` (`315.1` steps — Solved)

Two fixes brought it back above baseline:
1. Pay only for frame-over-frame **improvement** in potential (distance, speed, tilt, plus leg contact) rather than staying in a good state—hovering yields `0` delta.
2. Add a small `-0.02` per-frame time fee so waiting costs points instead of paying them. (An earlier `-0.05` test without leg-contact weights stalled/rushed at `-9.08`, which reinforced how sensitive shaping weights are.)

Swipe through the slides for the wrapper code, the `0% → 100%` checkpoint progression, and the learning curves.

Code, Colab notebook, and side-by-side videos: https://github.com/OsirisCanCode/landing-a-rocket

#ReinforcementLearning #MachineLearning #Python #PyTorch #Gymnasium #PPO #AI

---

## Option 2 — Video / GIF Post (Pair with `videos/comparison_grid.mp4` or `videos/adaptation_evolution.gif`)

Same environment, same PPO hyperparameters (`1,000,000` steps across `16` parallel `LunarLander-v3` environments), completely different policies—just by changing how points are awarded.

In the 4-panel comparison:
- Top-left: Random actions (`-162.56` mean) — tumbles and crashes.
- Top-right: Built-in reward (`264.61` mean) — lands cleanly between the flags.
- Bottom-left: Naive `+1/frame` upright+slow bonus (`7.08` mean raw score) — learns to hover at the top of the frame for `~995` steps to farm frame bonuses instead of landing.
- Bottom-right: Potential-based delta + `-0.02/frame` time fee (`274.37` mean) — lowers variance (`std 14.49` vs `21.58`) and lands cleanly.

Two rules I took away from building this:
1. Always watch rollout clips, not just the training reward curve.
2. Always evaluate your agent with custom reward wrappers turned **off**, otherwise your own bonus hides whether it actually solved the task.

Full self-contained Google Colab notebook and `pytest` verification suite: https://github.com/OsirisCanCode/landing-a-rocket

#ReinforcementLearning #ArtificialIntelligence #MachineLearning #Python #OpenSource #DeepRL
