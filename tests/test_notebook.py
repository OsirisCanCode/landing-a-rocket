import ast
import pathlib
import gymnasium as gym
import nbformat
import pytest

NOTEBOOK_PATH = pathlib.Path(__file__).resolve().parent.parent / "lunar_lander_reward_shaping.ipynb"


def _load_notebook():
    assert NOTEBOOK_PATH.exists(), f"Missing notebook at {NOTEBOOK_PATH}"
    return nbformat.read(NOTEBOOK_PATH, as_version=4)


def _code_cells(nb):
    return [cell.source for cell in nb.cells if cell.cell_type == "code"]


def _load_wrapper_namespace():
    """Extract and exec the cell defining HoverHackRewardWrapper & PotentialTimeRewardWrapper."""
    nb = _load_notebook()
    target_sources = [
        src
        for src in _code_cells(nb)
        if "class HoverHackRewardWrapper" in src and "class PotentialTimeRewardWrapper" in src
    ]
    assert len(target_sources) == 1, "Expected one cell defining both custom wrappers"
    ns = {"gym": gym, "np": __import__("numpy")}
    exec(compile(target_sources[0], str(NOTEBOOK_PATH), "exec"), ns)
    return ns


class _FakeEnv(gym.Env):
    """Minimal Gymnasium Env returning deterministic 8-float observations."""

    def __init__(self, obs_sequence, base_reward=0.0):
        super().__init__()
        self._obs_sequence = list(obs_sequence)
        self._idx = 0
        self._base_reward = base_reward
        self.action_space = gym.spaces.Discrete(4)
        self.observation_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(8,), dtype=float)

    def reset(self, *, seed=None, options=None):
        self._idx = 0
        return self._obs_sequence[0], {}

    def step(self, action):
        self._idx += 1
        obs = self._obs_sequence[self._idx]
        terminated = self._idx >= len(self._obs_sequence) - 1
        return obs, self._base_reward, terminated, False, {"step": self._idx}


def test_notebook_exists_and_is_valid_nbformat():
    nb = _load_notebook()
    assert len(nb.cells) >= 6
    for src in _code_cells(nb):
        # Strip IPython line magics / shell commands before AST syntax check
        py_lines = [
            line
            for line in src.splitlines()
            if not line.lstrip().startswith(("!", "%"))
        ]
        ast.parse("\n".join(py_lines))


def test_notebook_uses_colab_safe_settings():
    full_code = "\n".join(_code_cells(_load_notebook()))
    assert "LunarLander-v2" not in full_code, "Must use LunarLander-v3, not v2"
    assert "LunarLander-v3" in full_code
    assert 'render_mode="human"' not in full_code and "render_mode='human'" not in full_code
    assert 'render_mode="rgb_array"' in full_code or "render_mode='rgb_array'" in full_code
    assert "swig" in full_code
    assert "gymnasium[box2d]" in full_code
    assert "stable-baselines3" in full_code
    assert "moviepy" in full_code
    assert full_code.index("swig") < full_code.index("gymnasium[box2d]")
    assert "RecordVideo" in full_code
    assert "evaluate_policy" in full_code
    assert "n_eval_episodes" in full_code
    assert "width=960" in full_code
    assert "render_grid_video" in full_code
    assert "plot_learning_curves" in full_code
    assert "make_vec_env" in full_code
    assert "N_ENVS = 16" in full_code


def _load_helpers_namespace():
    """Extract cell containing record_and_play, render_grid_video, and plot_learning_curves."""
    nb = _load_notebook()
    target_sources = [
        src
        for src in _code_cells(nb)
        if "def record_and_play" in src and "def render_grid_video" in src
    ]
    assert len(target_sources) == 1, "Expected one cell defining notebook video & plot helpers"
    ns = {}
    exec(compile(target_sources[0], str(NOTEBOOK_PATH), "exec"), ns)
    return ns


def test_render_grid_video_creates_large_mp4_and_gif(tmp_path):
    imageio = pytest.importorskip("imageio.v3")
    np = pytest.importorskip("numpy")
    ns = _load_helpers_namespace()
    render_grid_video = ns["render_grid_video"]

    # Four panels of unequal frame counts (600x400 RGB uint8)
    def make_frames(n, color):
        frame = np.zeros((400, 600, 3), dtype=np.uint8)
        frame[:] = color
        return [frame.copy() for _ in range(n)]

    panels = [
        ("Stage 1: 0k steps", make_frames(5, (200, 50, 50))),
        ("Stage 2: 100k steps", make_frames(8, (50, 200, 50))),
        ("Stage 3: 200k steps", make_frames(3, (50, 50, 200))),
        ("Stage 4: 400k steps", make_frames(6, (200, 200, 50))),
    ]
    mp4_path = tmp_path / "grid.mp4"
    gif_path = tmp_path / "grid.gif"
    render_grid_video(panels, str(mp4_path), str(gif_path), fps=10)

    assert mp4_path.exists() and mp4_path.stat().st_size > 0
    assert gif_path.exists() and gif_path.stat().st_size > 0

    meta = imageio.immeta(str(mp4_path), plugin="pyav") if False else None
    frames_out = list(imageio.imiter(str(mp4_path)))
    assert len(frames_out) == 8
    h, w, c = frames_out[0].shape
    assert w >= 1200 and h >= 840 and c == 3


def test_plot_learning_curves_reads_monitor_csv(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    ns = _load_helpers_namespace()
    plot_learning_curves = ns["plot_learning_curves"]

    single_dir = tmp_path / "baseline"
    single_dir.mkdir()
    (single_dir / "monitor.csv").write_text(
        '#{"t_start": 0.0, "env_id": "LunarLander-v3"}\n'
        "r,l,t\n"
        "-180.0,90,0.5\n"
        "-120.0,110,1.0\n"
        "50.0,220,2.0\n"
        "210.0,260,3.5\n"
    )

    vec_dir = tmp_path / "fixed_vec"
    vec_dir.mkdir()
    (vec_dir / "0.monitor.csv").write_text(
        '#{"t_start": 0.0, "env_id": "LunarLander-v3"}\n'
        "r,l,t\n"
        "-100.0,100,0.6\n"
        "220.0,280,2.2\n"
    )
    (vec_dir / "1.monitor.csv").write_text(
        '#{"t_start": 0.0, "env_id": "LunarLander-v3"}\n'
        "r,l,t\n"
        "-50.0,120,0.8\n"
        "240.0,290,2.5\n"
    )
    # macOS AppleDouble files on ExFAT drives must be ignored
    (vec_dir / "._0.monitor.csv").write_bytes(b"\x00\x05\x16\x07Mac OS X\xb0\xff")

    out_png = tmp_path / "curves.png"
    fig = plot_learning_curves(
        {"Baseline PPO": str(single_dir), "Fixed Vec PPO": str(vec_dir)},
        save_path=str(out_png),
        window=2,
    )
    assert out_png.exists() and out_png.stat().st_size > 0
    assert len(fig.axes[0].lines) >= 3


def test_hover_hack_wrapper_rewards_upright_slow_and_ignores_fast_tilted():
    ns = _load_wrapper_namespace()
    HoverHackRewardWrapper = ns["HoverHackRewardWrapper"]

    # [x, y, vx, vy, angle, ang_vel, left_leg, right_leg]
    upright_slow = [0.0, 0.5, 0.05, -0.05, 0.02, 0.0, 0.0, 0.0]
    fast_tilted = [0.0, 0.5, 0.80, -0.80, 0.60, 0.5, 0.0, 0.0]

    env = HoverHackRewardWrapper(_FakeEnv([upright_slow, upright_slow, fast_tilted], base_reward=0.25))
    obs, _ = env.reset()
    assert obs == upright_slow

    _, r1, term1, trunc1, info1 = env.step(0)
    assert r1 == pytest.approx(1.25)
    assert not term1 and not trunc1 and info1 == {"step": 1}

    _, r2, term2, _, _ = env.step(0)
    assert r2 == pytest.approx(0.25)
    assert term2


def test_potential_time_wrapper_rewards_progress_and_penalizes_hovering():
    ns = _load_wrapper_namespace()
    PotentialTimeRewardWrapper = ns["PotentialTimeRewardWrapper"]

    far = [0.5, 0.8, 0.4, -0.4, 0.3, 0.0, 0.0, 0.0]
    closer = [0.1, 0.2, 0.1, -0.1, 0.05, 0.0, 0.0, 0.0]

    # Moving closer/slower/upright should produce positive shaping bonus
    env = PotentialTimeRewardWrapper(_FakeEnv([far, closer, closer], base_reward=0.0))
    env.reset()
    _, r_progress, _, _, _ = env.step(0)
    assert r_progress > 0.0

    # Hovering in the exact same state should pay strictly negative (time penalty only)
    _, r_hover, _, _, _ = env.step(0)
    assert r_hover < 0.0
