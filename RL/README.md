# codes

强化学习动手实践笔记（基于 `Hands-on-RL`），以 Jupyter Notebook 为主要载体，涵盖 DQN、策略梯度、PPO、DDPG、SAC、模仿学习、离线强化学习、多智能体强化学习等内容。

## 环境要求

- Python 3.12（见 `.python-version`）
- [uv](https://docs.astral.sh/uv/)

若尚未安装 uv，首次安装命令：

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

也可通过包管理器安装：`brew install uv`（macOS）、`pipx install uv`。安装完成后新开终端执行 `uv --version` 验证。

依赖已在 `pyproject.toml` 中声明：`torch`、`gymnasium`（含 box2d、classic-control）、`numpy`、`matplotlib`、`pandas`、`tqdm`、`swig`，开发依赖含 `ipykernel`。

## 首次运行

```bash
uv sync
```

该命令会创建项目虚拟环境 `.venv` 并安装全部依赖。

接着注册项目内核（只需执行一次），把 `.venv` 中的 Python 注册为 Jupyter 内核：

```bash
uv run python -m ipykernel install --user --name codes --display-name "Python (codes)"
```

## 启动 Jupyter Lab

```bash
uv run --with jupyter jupyter lab
```

启动后请在内核选择器中选择 **Python (codes)**（即 `Hands-on-RL/` 目录下的 Notebook 所使用的内核，其解释器为当前目录的 `.venv/bin/python`），不要使用 Lab 默认提供的其它内核，否则会找不到 `torch`、`gymnasium` 等依赖。

## 目录结构

```
.
├── pyproject.toml          # 项目依赖与配置
├── uv.lock                 # 锁定版本
├── main.py                 # 占位入口
└── Hands-on-RL/            # 强化学习教程 Notebook 与工具代码
    ├── rl_utils.py         # 通用算法/绘图工具
    ├── 00 RL环境配置.ipynb
    ├── 第2章-多臂老虎机问题.ipynb
    ├── ...
    └── 第21章-多智能体强化学习进阶.ipynb
```

## 备注

- 部分环境（如 Box2D、ALE、CarRacing）首次运行 Notebook 时会自动下载或需要额外系统依赖，请以对应 Notebook 内的说明为准。
- 训练类 Notebook 耗时较长，建议按章节顺序阅读并逐步运行。
