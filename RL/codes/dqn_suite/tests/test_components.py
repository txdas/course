"""不依赖 pytest 的组件测试:  python -m tests.test_components
(缺少 box2d / ale-py / torch 时对应的测试会被跳过)
"""
import dataclasses
import importlib.util
import sys

import numpy as np

from dqn.config import DQNConfig, get_preset, load_config
from dqn.envs import DiscretizeAction, FrameStack, GrayCrop, build_env, make_vec_env
from dqn.replay import ReplayBuffer, SumTree

HAS = {m: importlib.util.find_spec(m) is not None for m in ("torch", "Box2D", "ale_py")}


def test_config():
    cfg, resume = load_config(["--env", "carracing", "--lr", "5e-5", "--per", "--no-dueling"])
    assert resume is None and cfg.env_id == "CarRacing-v3" and cfg.lr == 5e-5
    assert cfg.per is True and cfg.dueling is False and cfg.double is True       # 命令行覆盖预设
    cfg2, _ = load_config(["--env", "bipedalwalker", "--env-kwargs", '{"hardcore": true}'])
    assert cfg2.env_kwargs == {"hardcore": True}
    assert DQNConfig(**dataclasses.asdict(cfg)) == cfg                           # 可序列化往返


def test_sum_tree():
    tree = SumTree(8)
    for i, p in enumerate([1, 2, 3, 4, 0, 0, 0, 0]):
        tree.update(i, p)
    assert abs(tree.total() - 10) < 1e-9
    counts = np.zeros(8)
    for s in np.random.uniform(0, 10, 20_000):
        counts[tree.get(s)[0]] += 1
    assert counts[4:].sum() == 0                                    # 优先级 0 的叶子永不被采到
    assert abs(counts[3] / counts.sum() - 0.4) < 0.03               # 按比例采样


def test_replay_buffer(prioritized):
    N, T = 3, 20
    buf = ReplayBuffer(T * N, N, (2,), np.float32, prioritized=prioritized)
    # 构造 obs:obs[t, n] = [t, n],这样能检验 s' 确实是同一环境的下一行
    trunc_marks = set()
    for t in range(45):                                              # 写满并回绕
        obs = np.array([[t, n] for n in range(N)], dtype=np.float32)
        trunc = np.zeros(N, dtype=bool)
        if t % 7 == 6:
            trunc[1] = True
            trunc_marks.add(t)
        term = np.zeros(N, dtype=bool)
        buf.add(obs, np.full(N, t % 5), np.full(N, t, dtype=np.float32), term, trunc)
        if len(buf) >= 8:
            b = buf.sample(16, beta=0.5)
            newest = (buf.pos - 1) % buf.T
            assert (b["idx"] // N != newest).all(), "不应采到最新(尚无 s')的一行"
            # s' 必须是同一环境的下一时间步:列 1 是环境编号,必须相同;列 0 是时间,差 1(回绕处除外)
            assert (b["s"][:, 1] == b["s2"][:, 1]).all()
            assert (b["s"][:, 0] + 1 == b["s2"][:, 0]).all()
            # 截断的 transition(环境 1,时间 ≡ 6 mod 7)不能被采到
            bad = (b["s"][:, 1] == 1) & (b["s"][:, 0] % 7 == 6)
            assert not bad.any(), "采到了被截断的 transition"
            assert b["w"].max() <= 1.0 + 1e-6
            if prioritized:
                buf.update_priorities(b["idx"], np.random.randn(16))


def test_wrappers():
    import gymnasium as gym
    # 用一个最小连续动作环境检验 DiscretizeAction
    class Dummy(gym.Env):
        observation_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (4,), np.float32)
        def reset(self, seed=None, options=None):
            return np.zeros(2, np.float32), {}
        def step(self, a):
            self.last = a
            return np.zeros(2, np.float32), 0.0, False, False, {}
    d = DiscretizeAction(Dummy(), bins=3)
    assert d.action_space.n == 81
    d.reset(); d.step(0); assert np.allclose(d.env.last, [-1, -1, -1, -1])
    d.step(80); assert np.allclose(d.env.last, [1, 1, 1, 1])

    class Img(gym.Env):
        observation_space = gym.spaces.Box(0, 255, (96, 96, 3), np.uint8)
        action_space = gym.spaces.Discrete(2)
        def reset(self, seed=None, options=None):
            return np.full((96, 96, 3), 100, np.uint8), {}
        def step(self, a):
            return np.full((96, 96, 3), 200, np.uint8), 1.0, False, False, {}
    e = FrameStack(GrayCrop(Img()), 4)
    o, _ = e.reset(); assert o.shape == (4, 84, 84) and o.dtype == np.uint8
    o, *_ = e.step(0); assert (o[:3] == 100).all() and (o[3] == 200).all()


def test_vec_envs_equivalent():
    cfg = get_preset("cartpole")
    cfg = dataclasses.replace(cfg, num_envs=3)
    outs = []
    for mode in ("dummy", "subproc"):
        venv = make_vec_env(dataclasses.replace(cfg, vec_env=mode), seed=7)
        obs = venv.reset(seed=7)
        traj, n_eps = [obs.copy()], 0
        rng = np.random.RandomState(0)
        for _ in range(120):
            obs, r, te, tr, infos = venv.step(rng.randint(0, 2, size=3))
            traj.append(obs.copy())
            n_eps += sum("episode" in i for i in infos)
        venv.close()
        outs.append((np.stack(traj), n_eps))
    assert np.allclose(outs[0][0], outs[1][0]) and outs[0][1] == outs[1][1] > 0


def test_networks_and_agent():
    import torch
    from dqn.agent import DQNAgent
    for kind, obs_shape in (("vector", (24,)), ("image", (4, 84, 84))):
        for dueling in (False, True):
            for noisy in (False, True):
                cfg = dataclasses.replace(get_preset("cartpole"), dueling=dueling, noisy=noisy,
                                          double=True, per=True, hidden_dim=64, batch_size=8)
                agent = DQNAgent(cfg, obs_shape, 7, torch.device("cpu"))
                dtype = np.uint8 if kind == "image" else np.float32
                buf = ReplayBuffer(200, 2, obs_shape, dtype, prioritized=True)
                for _ in range(30):
                    o = (np.random.rand(2, *obs_shape) * 255).astype(dtype)
                    buf.add(o, np.random.randint(0, 7, 2), np.random.randn(2).astype(np.float32),
                            np.zeros(2, bool), np.zeros(2, bool))
                batch = buf.sample(8, 0.4)
                stats = agent.learn(batch)
                buf.update_priorities(batch["idx"], stats["td"])
                a = agent.act(batch["s"][:3], eps=0.3)
                assert a.shape == (3,) and a.max() < 7 and np.isfinite(stats["loss"])
    # 评估模式下 Noisy 网络应是确定性的
    cfg = dataclasses.replace(get_preset("cartpole"), noisy=True, hidden_dim=32)
    agent = DQNAgent(cfg, (4,), 2, torch.device("cpu"))
    x = np.random.randn(5, 4).astype(np.float32)
    agent.q.reset_noise(); a1 = agent.act(x, deterministic=True)
    agent.q.reset_noise(); a2 = agent.act(x, deterministic=True)
    assert (a1 == a2).all()


def test_env_builders():
    if HAS["Box2D"]:
        for name, shape, n_act in (("bipedalwalker", (24,), 81), ("carracing", (4, 84, 84), 5)):
            cfg = get_preset(name)
            env = build_env(cfg, seed=0)
            obs, _ = env.reset(seed=0)
            assert obs.shape == shape and env.action_space.n == n_act, (name, obs.shape)
            for _ in range(5):
                obs, r, te, tr, _ = env.step(env.action_space.sample())
            assert obs.shape == shape
            env.close()
            print(f"  [ok] {name}: obs {shape}, actions {n_act}")
    else:
        print("  [skip] 未安装 Box2D,跳过 bipedalwalker / carracing 环境构造测试")
    if HAS["ale_py"]:
        env = build_env(get_preset("pong"), seed=0)
        obs, _ = env.reset(seed=0)
        assert obs.shape == (4, 84, 84)
        env.close()
        print("  [ok] pong: obs (4, 84, 84)")


if __name__ == "__main__":
    tests = [("config", test_config), ("sum_tree", test_sum_tree),
             ("replay(uniform)", lambda: test_replay_buffer(False)),
             ("replay(PER)", lambda: test_replay_buffer(True)),
             ("wrappers", test_wrappers), ("vec_envs", test_vec_envs_equivalent),
             ("env_builders", test_env_builders)]
    if HAS["torch"]:
        tests.append(("networks+agent", test_networks_and_agent))
    else:
        print("[skip] 未安装 torch,跳过 networks+agent 测试")
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as ex:                       # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL  {name}: {ex!r}")
    sys.exit(1 if failed else 0)
