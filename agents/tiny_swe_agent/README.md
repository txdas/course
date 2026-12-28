# tiny-swe-agent：教学用极简代码智能体

仿照 [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) 的设计，**不依赖该库、不依赖 litellm**，
唯一的第三方依赖是 `openai` SDK（用于调用任何 OpenAI 兼容接口，包括 Ollama）。
核心代码约 300 行，建议按下面的顺序阅读。

## 结构

| 文件 | 作用 | 对应概念 |
|---|---|---|
| `prompts.py` | 系统/任务提示词、格式约定、提交哨兵 | 文本协议 |
| `model.py` | OpenAI Chat Completions 封装，统计 token | 模型层 |
| `environment.py` | `LocalEnvironment` / `DockerEnvironment`，执行 bash | 环境层（ACI 的底座） |
| `agent.py` | 主循环：query → parse → execute | 智能体循环 |
| `run.py` | 单任务命令行入口 | |
| `swebench_batch.py` | SWE-bench 批量运行并产出 preds | 评测 |

## 设计要点（讲课可用）

1. **只用 bash，不用 function calling**：动作 = 回复里唯一的 ```bash 代码块，用正则解析。
   好处是对任何模型都通用，小模型也不需要支持工具调用。
2. **无状态执行**：每条命令一个新的 `bash -c`，`cd`/`export` 不保留，环境实现极简。
3. **异常即控制流**：格式错误、命令被拒绝等"可恢复"错误，把错误信息当作下一条 user 消息回给模型，由模型自我纠正；
   提交、步数超限等"终止型"异常结束循环。
4. **提交协议**：命令输出的第一行等于哨兵即提交，哨兵之后的内容是提交物（通常是 patch）。
5. **输出截断**：保留头尾、丢弃中间，防止一条命令撑爆上下文。
6. **轨迹每步落盘**：便于复盘失败案例，这是研究智能体最重要的数据。

## 快速开始（Ollama 本地调试）

```bash
pip install -r requirements.txt
ollama pull qwen2.5-coder:7b

# 关键：Ollama 默认上下文很短（常见为 4096），多轮轨迹会被静默截断，表现为"模型突然变傻"。
# 启动服务时调大（较新版本支持该环境变量），并用 `ollama ps` 核对 CONTEXT 列：
OLLAMA_CONTEXT_LENGTH=32768 ollama serve
# 旧版本可用 Modelfile：  FROM qwen2.5-coder:7b  +  PARAMETER num_ctx 32768

# 1) 先跑自带的 demo（在临时副本中运行，不改原文件）
python -m tiny_swe_agent.run -m qwen2.5-coder:7b --workdir demo --copy \
  -t "tests 失败了：test_calc.py 里的 test_even。请修复 calc.py 中的 bug，修完后运行 pytest 验证并提交。" \
  -o runs/demo.traj.json

# 2) 不连模型，验证代码本身（脚本化的假 OpenAI 服务）
python tests/test_with_mock_server.py
```

换成云端模型只需改参数：
`--base-url https://api.openai.com/v1 --api-key sk-...`（或设置 `OPENAI_BASE_URL` / `OPENAI_API_KEY`）。
`--confirm` 可让每条命令执行前人工确认，课堂演示时很直观。

## SWE-bench 基线

需要 Docker；Apple Silicon 上 x86 镜像很慢，建议用 Linux 服务器。

```bash
pip install datasets swebench
python -m tiny_swe_agent.swebench_batch --subset lite --split dev --slice 0:1 \
  -m qwen2.5-coder:7b -o runs/smoke          # 先 1 题冒烟
# 脚本结束时会打印官方评测命令，形如：
python -m swebench.harness.run_evaluation --dataset_name princeton-nlp/SWE-bench_Lite \
  --predictions_path runs/smoke/preds.jsonl --max_workers 4 --run_id smoke
```

> 镜像命名与 conda 环境激活方式（`--shell-prefix`）按官方镜像约定编写，尚未在真实镜像上验证，首次请务必先冒烟。

## 安全提示

`LocalEnvironment` 会真实执行模型生成的命令（包括 `rm`）。务必使用 `--copy` 或 Docker，不要在重要目录直接运行。

## 可做的课堂实验

- 把提示词改成中文，比较格式错误率与解决率。
- 修改 `truncate` 策略，或加入"历史摘要/裁剪"，对应前面调研的上下文管理消融。
- 把 `step_limit`、`max_output_chars`、`temperature` 做成单变量实验。
- 加一个"提交前必须先跑过测试"的检查，观察对解决率和步数的影响。
- 用 `*.traj.json` 做失败归因：格式错误、死循环、定位错误、改错文件、没有验证。
