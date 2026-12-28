# 基线实验：mini-SWE-agent 简化版 × Ollama gemma4:e2b

## 实验设计

| 层级 | 内容 | 是否需要 Docker | 目的 |
|---|---|---|---|
| 第 0 层 | 预检（版本、模型、上下文、冒烟调用） | 否 | 确认链路通 |
| 第 1 层 | 8 个小型修 bug 任务，pytest 自动判分 | 否 | **跑通基线**，几十分钟内出结果 |
| 第 2 层 | SWE-bench Lite 切片 | 是 | 与公开成绩对齐（小模型预计很低，先看轨迹再下结论） |

第 1 层任务：`median_even`、`chunk_list`、`palindrome`、`parse_kv`、`fizzbuzz`、`flatten`、`textstats`（多文件）、`bank`。
判分时会用**原始测试文件覆盖**工作副本再跑 pytest，模型改测试不算解决，并会被标记 `tests_modified`。

## 运行步骤

```bash
pip install -r requirements.txt            # openai + pytest 即可跑第 1 层
ollama --version                           # gemma4 需要 >= 0.20.0
ollama pull gemma4:e2b

# 关键：保证上下文足够，并用 `ollama ps` 核对
OLLAMA_CONTEXT_LENGTH=16384 ollama serve

# 1) 先自检题目有效性（不连模型）
python -m experiments.run_baseline --selfcheck

# 2) 跑基线（含预检；先看 1 轮）
python -m experiments.run_baseline -m gemma4:e2b

# 3) 看方差：3 轮、温度 0.3
python -m experiments.run_baseline -m gemma4:e2b --repeats 3 --temperature 0.3 -o runs/baseline_t03
```

结果在 `runs/baseline_gemma4-e2b/`：`report.md`（汇总）、`results.jsonl`（每次运行一行）、
`<任务>/rep<k>.traj.json`（完整轨迹）、`rep<k>.patch`。中断后重跑同一命令会自动续跑。

## 针对 gemma4:e2b 的注意事项

- **上下文：** 官方标称 128K，但有第三方测试（单次运行，仅供参考）显示 E2B 在超过约 16k tokens 后检索能力明显下降。
  因此默认 `--step-limit 30`、`--max-output-chars 4000`，把轨迹控制在较短范围。
- **思考模式：** gemma4 带思考能力。思考内容也计入 `max_tokens`，太小会导致回复为空，所以默认 4096。
  预检发现空回复会给出警告。可做 A/B 实验比较关闭思考的效果：
  `--extra-body '{"reasoning_effort":"none"}'`（该参数在 Ollama 的 OpenAI 兼容接口上的支持情况我没有在 gemma4 上验证，请以实测为准）。
- **采样参数：** 模型自带默认值为 temperature=1、top_k=64、top_p=0.95；本实验显式设为 temperature=0 作为确定性基线，
  对照时可改用 `--temperature 1`。

## 如何读结果

1. 先看 `report.md` 的“结局分布”：
   - 格式错误多 → 提示词/模型不遵循单代码块协议。
   - 未收敛（步数耗尽）→ 看轨迹是否在重复同一命令、是否被长输出占满上下文。
   - 已提交但未修好 → 模型没有验证就提交，或定位错了文件。
2. 若 8 题全部失败，不要直接下结论，先打开 2 到 3 条轨迹确认是模型能力问题，还是协议/上下文/空回复等工程问题。
3. 汇报时写明：模型 tag、Ollama 版本、上下文长度、温度、步数上限、提示词版本、重复次数。

## 第 2 层：SWE-bench Lite 切片

```bash
python -m tiny_swe_agent.swebench_batch --subset lite --split dev --slice 0:5 \
  -m gemma4:e2b -o runs/lite_dev5 --step-limit 40 --timeout 120
```
镜像命名与 conda 激活方式尚未在真实镜像上验证，请先 `--slice 0:1` 冒烟。
