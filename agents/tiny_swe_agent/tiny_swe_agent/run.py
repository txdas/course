"""单任务命令行入口。

示例（Ollama 本地调试，在 demo 目录的临时副本里跑，不会改动原文件）：
    python -m tiny_swe_agent.run -m qwen2.5-coder:7b --workdir demo --copy \
        -t "tests/test_calc.py 失败了，请修复 calc.py 里的 bug" -o runs/demo.traj.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from .agent import Agent, AgentConfig
from .environment import DockerEnvironment, LocalEnvironment
from .model import OpenAIChatModel


def init_git_baseline(path: str):
    """若目录还不是 git 仓库，就初始化并提交基线，方便结束后用 git diff 取 patch。"""
    if (Path(path) / ".git").exists():
        return
    cmds = (
        "git init -q && "
        "printf '__pycache__/\\n*.pyc\\n.pytest_cache/\\n' >> .git/info/exclude && "  # 噪声文件不进 diff
        "git add -A && "
        "git -c user.name=tsa -c user.email=tsa@example.com commit -qm baseline"
    )
    subprocess.run(["bash", "-c", cmds], cwd=path, capture_output=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="tiny-swe-agent: 教学用极简代码智能体")
    p.add_argument("-t", "--task", help="任务描述（文本）")
    p.add_argument("--task-file", help="从文件读取任务描述")
    # 模型
    p.add_argument("-m", "--model", required=True, help="模型名，如 qwen2.5-coder:7b")
    p.add_argument("--base-url", default=None, help="默认读 OPENAI_BASE_URL，否则为 Ollama 本地端点")
    p.add_argument("--api-key", default=None, help="默认读 OPENAI_API_KEY，否则为 'ollama'")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--extra-body", default=None, help='JSON，原样传给接口，如 \'{"reasoning_effort":"none"}\'')
    # 环境
    p.add_argument("--env", choices=["local", "docker"], default="local")
    p.add_argument("--workdir", default=".", help="local：工作目录")
    p.add_argument("--copy", action="store_true", help="local：先复制 workdir 到临时目录再运行（推荐）")
    p.add_argument("--image", help="docker：镜像名")
    p.add_argument("--docker-cwd", default="/", help="docker：容器内工作目录")
    p.add_argument("--timeout", type=int, default=60, help="单条命令超时（秒）")
    # 智能体
    p.add_argument("--step-limit", type=int, default=30)
    p.add_argument("--confirm", action="store_true", help="每条命令执行前人工确认")
    p.add_argument("-o", "--output", default=None, help="轨迹 JSON 输出路径")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    task = args.task or (Path(args.task_file).read_text(encoding="utf-8") if args.task_file else None)
    if not task:
        raise SystemExit("请通过 -t 或 --task-file 提供任务描述")

    model = OpenAIChatModel(
        args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        extra_body=json.loads(args.extra_body) if args.extra_body else None,
    )
    config = AgentConfig(step_limit=args.step_limit, confirm=args.confirm)

    tmp = None
    if args.env == "docker":
        if not args.image:
            raise SystemExit("--env docker 需要 --image")
        env = DockerEnvironment(args.image, cwd=args.docker_cwd, timeout=args.timeout)
    else:
        workdir = args.workdir
        if args.copy:
            tmp = tempfile.mkdtemp(prefix="tsa-")
            workdir = str(Path(tmp) / "work")
            shutil.copytree(args.workdir, workdir, ignore=shutil.ignore_patterns(".git", "__pycache__"))
            print(f"[info] 在临时副本中运行: {workdir}")
        init_git_baseline(workdir)
        env = LocalEnvironment(cwd=workdir, timeout=args.timeout)

    with env:
        agent = Agent(model, env, config, traj_path=args.output)
        status, _ = agent.run(task)
        patch = env.execute("git add -A && git diff --cached")["output"]

    print(f"\n===== 结束: {status}，共 {agent.n_steps} 步，模型统计 {model.stats} =====")
    print("----- 最终 patch -----\n" + (patch or "(无改动)"))
    if tmp:
        print(f"[info] 临时目录保留在 {tmp}，可自行检查后删除")


if __name__ == "__main__":
    main()
