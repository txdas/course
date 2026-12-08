"""网络模块:编码器(CNN / MLP) + 价值头(普通 / Dueling),全连接层可换成 NoisyLinear。"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class NoisyLinear(nn.Module):
    """因子化高斯噪声线性层(Fortunato et al., 2018)。

    训练模式使用 μ + σ⊙ε;eval 模式只用 μ(关闭噪声)。
    ε 存为 buffer,需手动调用 reset_noise() 重新采样。
    """

    def __init__(self, in_features, out_features, sigma0=0.5):
        super().__init__()
        self.in_features, self.out_features, self.sigma0 = in_features, out_features, sigma0
        self.weight_mu = nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = nn.Parameter(torch.empty(out_features))
        self.bias_sigma = nn.Parameter(torch.empty(out_features))
        self.register_buffer("weight_eps", torch.zeros(out_features, in_features))
        self.register_buffer("bias_eps", torch.zeros(out_features))
        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        bound = 1 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-bound, bound)
        self.bias_mu.data.uniform_(-bound, bound)
        self.weight_sigma.data.fill_(self.sigma0 / math.sqrt(self.in_features))
        self.bias_sigma.data.fill_(self.sigma0 / math.sqrt(self.in_features))

    @staticmethod
    def _f(x):
        return x.sign() * x.abs().sqrt()

    def reset_noise(self):
        dev = self.weight_mu.device
        eps_in = self._f(torch.randn(self.in_features, device=dev))
        eps_out = self._f(torch.randn(self.out_features, device=dev))
        self.weight_eps.copy_(torch.outer(eps_out, eps_in))
        self.bias_eps.copy_(eps_out)

    def forward(self, x):
        if self.training:
            w = self.weight_mu + self.weight_sigma * self.weight_eps
            b = self.bias_mu + self.bias_sigma * self.bias_eps
        else:
            w, b = self.weight_mu, self.bias_mu
        return F.linear(x, w, b)


class NatureCNN(nn.Module):
    """Nature-DQN 卷积编码器。输入 uint8 (B,C,H,W),内部除以 255;输出维度由 dummy 前向自动推断。"""

    def __init__(self, in_channels, hw):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            self.out_dim = self.net(torch.zeros(1, in_channels, *hw)).shape[1]

    def forward(self, x):
        return self.net(x.float() / 255.0)


class MLPEncoder(nn.Module):
    def __init__(self, in_dim, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
        self.out_dim = hidden

    def forward(self, x):
        return self.net(x.float())


class QNetwork(nn.Module):
    """obs_shape 为 (C,H,W) 用 CNN,为 (D,) 用 MLP;dueling / noisy 为可选项。"""

    def __init__(self, obs_shape, n_actions, hidden_dim=512, dueling=False, noisy=False):
        super().__init__()
        obs_shape = tuple(obs_shape)
        if len(obs_shape) == 3:
            self.encoder = NatureCNN(obs_shape[0], obs_shape[1:])
        elif len(obs_shape) == 1:
            self.encoder = MLPEncoder(obs_shape[0], hidden_dim)
        else:
            raise ValueError(f"不支持的观测形状 {obs_shape}")

        Lin = NoisyLinear if noisy else nn.Linear
        d = self.encoder.out_dim

        def head(out_dim):
            return nn.Sequential(Lin(d, hidden_dim), nn.ReLU(), Lin(hidden_dim, out_dim))

        self.dueling = dueling
        if dueling:
            self.value, self.advantage = head(1), head(n_actions)
        else:
            self.head = head(n_actions)

    def forward(self, x):
        h = self.encoder(x)
        if self.dueling:
            v, a = self.value(h), self.advantage(h)
            return v + a - a.mean(dim=1, keepdim=True)       # 减均值保证 V/A 可辨识
        return self.head(h)

    def reset_noise(self):
        for m in self.modules():
            if isinstance(m, NoisyLinear):
                m.reset_noise()


def build_q_network(obs_shape, n_actions, cfg):
    return QNetwork(obs_shape, n_actions, cfg.hidden_dim, cfg.dueling, cfg.noisy)
