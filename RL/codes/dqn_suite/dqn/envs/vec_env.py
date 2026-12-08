"""向量化环境(不依赖 gymnasium 的 vector API,避免版本差异)。

约定(两种实现完全一致):
  - reset(seed)  -> obs (N, *obs_shape);第 i 个环境使用 seed + i
  - step(actions) -> obs, reward(N,), terminated(N,), truncated(N,), infos(list[dict])
  - 自动重置:某个环境结束时,返回的 obs 已经是**新回合的初始观测**;
    结束回合的统计放在 info["episode"] = {"r": 原始回报, "l": 步数}
    (回放缓冲区只需要存 s,s' 取下一个槽位,见 replay.py)
"""
import multiprocessing as mp
import traceback

import numpy as np


class VecEnv:
    num_envs: int
    observation_space = None
    action_space = None

    def reset(self, seed=None):
        raise NotImplementedError

    def step(self, actions):
        raise NotImplementedError

    def close(self):
        pass


class DummyVecEnv(VecEnv):
    """同进程顺序执行,便于调试;num_envs=1 时优先使用。"""

    def __init__(self, env_fns):
        self.envs = [fn() for fn in env_fns]
        self.num_envs = len(self.envs)
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space
        self._ret = np.zeros(self.num_envs, dtype=np.float64)
        self._len = np.zeros(self.num_envs, dtype=np.int64)

    def reset(self, seed=None):
        obs = []
        for i, env in enumerate(self.envs):
            o, _ = env.reset(seed=None if seed is None else seed + i)
            obs.append(o)
        self._ret[:] = 0.0
        self._len[:] = 0
        return np.stack(obs)

    def step(self, actions):
        obs, rews, terms, truncs, infos = [], [], [], [], []
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            o, r, te, tr, _ = env.step(int(a))
            self._ret[i] += r
            self._len[i] += 1
            info = {}
            if te or tr:
                info["episode"] = {"r": float(self._ret[i]), "l": int(self._len[i])}
                o, _ = env.reset()
                self._ret[i], self._len[i] = 0.0, 0
            obs.append(o); rews.append(r); terms.append(te); truncs.append(tr); infos.append(info)
        return (np.stack(obs), np.asarray(rews, dtype=np.float32),
                np.asarray(terms, dtype=bool), np.asarray(truncs, dtype=bool), infos)

    def close(self):
        for env in self.envs:
            env.close()


def _worker(conn, env_fn):
    """子进程:持有一个环境,响应 reset / step / close 命令。"""
    try:
        env = env_fn()
        ret, length = 0.0, 0
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                obs, _ = env.reset(seed=data)
                ret, length = 0.0, 0
                conn.send(obs)
            elif cmd == "step":
                obs, r, te, tr, _ = env.step(int(data))
                ret += r
                length += 1
                info = {}
                if te or tr:
                    info["episode"] = {"r": float(ret), "l": int(length)}
                    obs, _ = env.reset()
                    ret, length = 0.0, 0
                conn.send((obs, r, te, tr, info))
            elif cmd == "spaces":
                conn.send((env.observation_space, env.action_space))
            elif cmd == "close":
                env.close()
                break
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception:                                   # 把子进程的异常带回主进程
        try:
            conn.send(RuntimeError("env worker 出错:\n" + traceback.format_exc()))
        except Exception:
            pass
    finally:
        conn.close()


class SubprocVecEnv(VecEnv):
    """每个环境一个子进程。使用 spawn(macOS / MPS / CUDA 下 fork 不安全)。

    env_fns 必须可 pickle(顶层函数或 functools.partial),
    并且调用方脚本必须有 `if __name__ == "__main__":` 保护。
    """

    def __init__(self, env_fns):
        ctx = mp.get_context("spawn")
        self.num_envs = len(env_fns)
        self.remotes, self.procs = [], []
        for fn in env_fns:
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, fn), daemon=True)
            proc.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(proc)
        self.remotes[0].send(("spaces", None))
        self.observation_space, self.action_space = self._recv(self.remotes[0])
        self._closed = False

    @staticmethod
    def _recv(remote):
        out = remote.recv()
        if isinstance(out, Exception):
            raise out
        return out

    def reset(self, seed=None):
        for i, remote in enumerate(self.remotes):
            remote.send(("reset", None if seed is None else seed + i))
        return np.stack([self._recv(r) for r in self.remotes])

    def step(self, actions):
        for remote, a in zip(self.remotes, actions):
            remote.send(("step", int(a)))
        results = [self._recv(r) for r in self.remotes]
        obs, rews, terms, truncs, infos = zip(*results)
        return (np.stack(obs), np.asarray(rews, dtype=np.float32),
                np.asarray(terms, dtype=bool), np.asarray(truncs, dtype=bool), list(infos))

    def close(self):
        if getattr(self, "_closed", True):
            return
        self._closed = True
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
