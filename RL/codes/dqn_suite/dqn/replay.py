"""回放缓冲区:支持并行环境、uint8 图像省内存、可选优先回放(SumTree)。

存储布局 [T, N, ...]:T 是时间槽位数,N 是并行环境数。
  - 只存 s(不存 s'):同一环境的 s' 就是下一个时间槽位的 s。
    回合结束时环境自动重置,下一槽位是新回合的初始状态,但此时 s' 要么被 (1-terminated)
    屏蔽(真正终止),要么该 transition 被排除(截断,见下)。
  - 最新写入的那一行还没有 s',不参与采样。
  - **截断(truncated 且非 terminated)的 transition 不参与采样**:
    它的真实 s' 已经丢失,而把价值置零(当作终止)会引入偏差。
    CarRacing 每 ~250 个 agent step 才丢掉 1 条,可忽略。
"""
import numpy as np


class SumTree:
    """求和树:叶子存优先级,内部节点存子树和;采样与更新都是 O(log N)。"""

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self._updates = 0

    def total(self):
        return float(self.tree[0])

    def priority(self, i):
        return float(self.tree[i + self.capacity - 1])

    def update(self, i, p):
        idx = i + self.capacity - 1
        change = p - self.tree[idx]
        while True:
            self.tree[idx] += change
            if idx == 0:
                break
            idx = (idx - 1) // 2
        self._updates += 1
        if self._updates % 200_000 == 0:                  # 定期重建,消除浮点累积误差
            self.rebuild()

    def rebuild(self):
        for i in range(self.capacity - 2, -1, -1):
            self.tree[i] = self.tree[2 * i + 1] + self.tree[2 * i + 2]

    def get(self, s):
        """返回 (叶子编号, 优先级)。用 `<` 而不是 `<=`,避免 s=0 时落入优先级为 0 的左子树。"""
        idx, n = 0, len(self.tree)
        while True:
            left = 2 * idx + 1
            if left >= n:
                break
            if s < self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = left + 1
        return idx - self.capacity + 1, float(self.tree[idx])


class ReplayBuffer:
    def __init__(self, capacity, num_envs, obs_shape, obs_dtype=np.uint8,
                 prioritized=False, alpha=0.6, eps=1e-6):
        self.N = num_envs
        self.T = max(capacity // num_envs, 2)
        self.obs = np.zeros((self.T, self.N, *obs_shape), dtype=obs_dtype)
        self.act = np.zeros((self.T, self.N), dtype=np.int64)
        self.rew = np.zeros((self.T, self.N), dtype=np.float32)
        self.term = np.zeros((self.T, self.N), dtype=np.float32)   # 1 = 真正终止,屏蔽 bootstrap
        self.trunc = np.zeros((self.T, self.N), dtype=bool)        # 截断:不参与采样
        self.pos, self.size = 0, 0
        self.prioritized, self.alpha, self.eps = prioritized, alpha, eps
        if prioritized:
            self.tree = SumTree(self.T * self.N)                   # 叶子编号 = t * N + n
            self.max_p = 1.0

    def __len__(self):                                             # 近似可采样 transition 数
        return max(self.size - 1, 0) * self.N

    @property
    def memory_mb(self):
        return self.obs.nbytes / 1e6

    # ------------------------------------------------------------------ 写入
    def add(self, obs, act, rew, term, trunc):
        """一次写入所有并行环境的一步:每个参数的第 0 维都是 N。"""
        i = self.pos
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.term[i] = term
        self.trunc[i] = np.logical_and(trunc, np.logical_not(term))
        if self.prioritized:
            for n in range(self.N):
                self.tree.update(i * self.N + n, 0.0)              # 新行暂无 s',不可采样
            if self.size > 0:                                      # 上一行现在有了 s',启用
                prev = (i - 1) % self.T
                for n in range(self.N):
                    if not self.trunc[prev, n]:
                        self.tree.update(prev * self.N + n, self.max_p ** self.alpha)
        self.pos = (i + 1) % self.T
        self.size = min(self.size + 1, self.T)

    # ------------------------------------------------------------------ 采样
    def _uniform_tn(self, k):
        """随机取 k 个 (t, n):t 覆盖"最旧 ~ 次新"的行。"""
        t = (self.pos - self.size + np.random.randint(0, self.size - 1, size=k)) % self.T
        n = np.random.randint(0, self.N, size=k)
        return t, n

    def _sample_uniform(self, B):
        t, n = self._uniform_tn(B)
        bad = self.trunc[t, n]
        while bad.any():                                           # 只重抽被排除的那些
            t2, n2 = self._uniform_tn(int(bad.sum()))
            t[bad], n[bad] = t2, n2
            bad = self.trunc[t, n]
        return t, n

    def _sample_per(self, B):
        total = self.tree.total()
        seg = total / B
        flat = np.empty(B, dtype=np.int64)
        pr = np.empty(B, dtype=np.float64)
        for k in range(B):                                         # 分层采样
            for _ in range(10):
                i, p = self.tree.get(np.random.uniform(seg * k, seg * (k + 1)))
                if p > 0:
                    break
            else:                                                  # 浮点误差兜底:退回均匀
                t, n = self._sample_uniform(1)
                i = int(t[0] * self.N + n[0])
                p = max(self.tree.priority(i), 1e-12)
            flat[k], pr[k] = i, p
        return flat, pr

    def sample(self, batch_size, beta=0.4):
        if self.prioritized:
            flat, pr = self._sample_per(batch_size)
            t, n = flat // self.N, flat % self.N
            probs = pr / self.tree.total()
            w = (len(self) * probs) ** (-beta)
            w = (w / w.max()).astype(np.float32)                   # 归一化的重要性采样权重
        else:
            t, n = self._sample_uniform(batch_size)
            flat = t * self.N + n
            w = np.ones(batch_size, dtype=np.float32)
        t2 = (t + 1) % self.T
        return dict(s=self.obs[t, n], a=self.act[t, n], r=self.rew[t, n],
                    s2=self.obs[t2, n], d=self.term[t, n], w=w, idx=flat)

    def update_priorities(self, idx, td_errors):
        p = np.abs(td_errors) + self.eps
        self.max_p = max(self.max_p, float(p.max()))
        for i, pi in zip(idx, p):
            self.tree.update(int(i), float(pi) ** self.alpha)
