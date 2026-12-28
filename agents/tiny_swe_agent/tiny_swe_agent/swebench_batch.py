"""SWE-bench 批量运行：每个实例起一个容器，让智能体修复，收集 patch。

示例：
    python -m tiny_swe_agent.swebench_batch --subset lite --split dev --slice 0:3 \
        -m qwen2.5-coder:7b -o runs/lite_dev_smoke --workers 1

产物：
    <output>/<instance_id>/<instance_id>.traj.json   每个实例的完整轨迹
    <output>/preds.json / preds.jsonl                  官方评测器可读取的预测文件

提示：容器镜像名、conda 环境名遵循 SWE-bench 官方镜像的约定，
我没有在真实镜像上验证过，首次使用请先 --slice 0:1 冒烟，必要时用 --shell-prefix 调整。
"""
from __future__ import annotations

import argparse
import json
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .agent import Agent, AgentConfig
from .environment import DockerEnvironment
from .model import OpenAIChatModel

DATASETS = {
    "lite": "princeton-nlp/SWE-bench_Lite",
    "verified": "princeton-nlp/SWE-bench_Verified",
    "full": "princeton-nlp/SWE-bench",
}
# 官方实例镜像：instance_id 里的双下划线 "__" 被替换成 "_1776_"
IMAGE_TEMPLATE = "docker.io/swebench/sweb.eval.x86_64.{iid}:latest"
DEFAULT_SHELL_PREFIX = "source /opt/miniconda3/bin/activate && conda activate testbed"

_lock = threading.Lock()


def load_instances(subset: str, split: str, slice_: str | None, ids: list[str] | None):
    from datasets import load_dataset  # 延迟导入：只有批量运行才需要

    ds = load_dataset(DATASETS[subset], split=split)
    rows = list(ds)
    if ids:
        rows = [r for r in rows if r["instance_id"] in set(ids)]
    if slice_:
        a, _, b = slice_.partition(":")
        rows = rows[int(a) if a else None : int(b) if b else None]
    return rows


def process_instance(inst: dict, args, preds: dict):
    iid = inst["instance_id"]
    traj = Path(args.output) / iid / f"{iid}.traj.json"

    # 断点续跑：已有轨迹且有结束状态的实例直接跳过
    if traj.exists():
        info = json.loads(traj.read_text(encoding="utf-8")).get("info", {})
        if info.get("exit_status") and iid in preds:
            print(f"[skip] {iid}")
            return

    image = IMAGE_TEMPLATE.format(iid=iid.replace("__", "_1776_")).lower()
    status, patch = "", ""
    try:
        model = OpenAIChatModel(  # 每个实例单独的 model 对象，统计互不干扰
            args.model, base_url=args.base_url, api_key=args.api_key,
            temperature=args.temperature, max_tokens=args.max_tokens,
        )
        env = DockerEnvironment(
            image, cwd="/testbed", timeout=args.timeout,
            shell_prefix=args.shell_prefix, platform=args.platform,
        )
        with env:
            agent = Agent(model, env, AgentConfig(step_limit=args.step_limit, verbose=args.workers == 1), str(traj))
            status, _ = agent.run(inst["problem_statement"])
            # 不论智能体是否"主动提交"，都以容器内的 git diff 作为最终 patch
            patch = env.execute("git add -A && git diff --cached")["output"]
    except Exception:
        status = "Error"
        traceback.print_exc()

    with _lock:
        preds[iid] = {"instance_id": iid, "model_name_or_path": args.model, "model_patch": patch}
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        (out / "preds.json").write_text(json.dumps(preds, indent=2, ensure_ascii=False), encoding="utf-8")
        with open(out / "preds.jsonl", "w", encoding="utf-8") as f:
            for v in preds.values():
                f.write(json.dumps(v, ensure_ascii=False) + "\n")
    print(f"[done] {iid}: {status}, patch {len(patch)} chars")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--subset", choices=list(DATASETS), default="lite")
    p.add_argument("--split", default="dev")
    p.add_argument("--slice", default=None, help="如 0:5")
    p.add_argument("--instance-ids", nargs="*", default=None)
    p.add_argument("-m", "--model", required=True)
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=None)
    p.add_argument("--step-limit", type=int, default=50)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--shell-prefix", default=DEFAULT_SHELL_PREFIX)
    p.add_argument("--platform", default="", help="Apple Silicon 可设 linux/amd64（很慢）")
    p.add_argument("-o", "--output", required=True)
    args = p.parse_args(argv)

    insts = load_instances(args.subset, args.split, args.slice, args.instance_ids)
    print(f"共 {len(insts)} 个实例")

    preds: dict = {}
    pf = Path(args.output) / "preds.json"
    if pf.exists():
        preds = json.loads(pf.read_text(encoding="utf-8"))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda i: process_instance(i, args, preds), insts))

    print(
        "\n评测命令：\n"
        f"python -m swebench.harness.run_evaluation --dataset_name {DATASETS[args.subset]} "
        f"--predictions_path {args.output}/preds.jsonl --max_workers 4 --run_id {Path(args.output).name}"
    )


if __name__ == "__main__":
    main()
