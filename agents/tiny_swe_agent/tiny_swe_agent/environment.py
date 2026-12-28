"""环境层：负责"在某个地方执行一条 bash 命令并返回输出"。

两种实现，接口一致：execute(command) -> {"output", "returncode", "timed_out"}
    LocalEnvironment  : 直接在本机子进程里执行（不安全，只用于教学演示/自己的沙盒目录）
    DockerEnvironment : 在容器里执行（SWE-bench 评测必须用它）

关键设计（与 mini-swe-agent 一致）：每条命令都是一个全新的 `bash -c`，
所以 cd / export 不会保留。这让环境保持无状态，也避免了管理持久 shell 的复杂度。
"""
from __future__ import annotations

import os
import signal
import subprocess
import uuid

# 让常见工具不要进入交互/分页/进度条模式，否则会卡住或污染输出
NON_INTERACTIVE_ENV = {
    "PAGER": "cat",
    "MANPAGER": "cat",
    "GIT_PAGER": "cat",
    "LESS": "-R",
    "PIP_PROGRESS_BAR": "off",
    "TQDM_DISABLE": "1",
}


class LocalEnvironment:
    def __init__(self, cwd: str = "", timeout: int = 60, env: dict | None = None):
        self.cwd = cwd or os.getcwd()
        self.timeout = timeout
        self.env = {**os.environ, **NON_INTERACTIVE_ENV, **(env or {})}

    def execute(self, command: str) -> dict:
        proc = subprocess.Popen(
            ["bash", "-c", command],
            cwd=self.cwd,
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # stderr 合并进 stdout，模型看到的就是终端的样子
            stdin=subprocess.DEVNULL,  # 禁止读 stdin，避免交互式命令卡死
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,  # 独立进程组，超时能整组杀掉
        )
        timed_out = False
        try:
            output, _ = proc.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(proc.pid, signal.SIGKILL)
            output, _ = proc.communicate()
        return {"output": output or "", "returncode": proc.returncode, "timed_out": timed_out}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class DockerEnvironment:
    """用 `docker run -d ... sleep` 起一个常驻容器，再用 `docker exec` 执行每条命令。"""

    def __init__(
        self,
        image: str,
        cwd: str = "/",
        timeout: int = 60,
        shell_prefix: str = "",
        platform: str = "",
        env: dict | None = None,
    ):
        self.image = image
        self.cwd = cwd
        self.timeout = timeout
        self.shell_prefix = shell_prefix  # 每条命令前自动执行，例如激活 conda 环境
        self.platform = platform  # Apple Silicon 上跑 x86 镜像可设为 linux/amd64
        self.env = {**NON_INTERACTIVE_ENV, **(env or {})}
        self.container_name = f"tsa-{uuid.uuid4().hex[:10]}"

    def start(self):
        cmd = ["docker", "run", "-d", "--rm", "--name", self.container_name, "-w", self.cwd]
        if self.platform:
            cmd += ["--platform", self.platform]
        cmd += [self.image, "sleep", "2h"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"docker run failed:\n{r.stderr}")

    def execute(self, command: str) -> dict:
        full = f"{self.shell_prefix}\n{command}" if self.shell_prefix else command
        cmd = ["docker", "exec", "-w", self.cwd]
        for k, v in self.env.items():
            cmd += ["-e", f"{k}={v}"]
        # 用容器内的 timeout 命令限时：只杀 docker exec 客户端的话，容器里的进程会残留
        cmd += [self.container_name, "timeout", "-k", "5", str(self.timeout), "bash", "-c", full]
        r = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace",
        )
        timed_out = r.returncode == 124  # coreutils timeout 超时的约定返回码
        return {"output": r.stdout or "", "returncode": r.returncode, "timed_out": timed_out}

    def stop(self):
        subprocess.run(["docker", "rm", "-f", self.container_name], capture_output=True)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False
