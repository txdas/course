# Harness 组件实验：历史策略 × 提交门控

面向 qwen3.5 小模型（4b～13b）的 harness 优化。两个组件都是 `AgentConfig` 里的一个字段，可单独开关、任意组合。

## 组件

### 历史策略（`--history`）
决定每一步**发给模型的内容**。只改发送视图，完整历史 `agent.messages` 和轨迹文件不受影响，所以不同策略之间公平可比。
所有策略都不新增消息，而是把说明并入第一条 user 消息，兼容要求 user/assistant 严格交替的聊天模板。

| 策略 | 做法 | 预期取舍 |
|---|---|---|
| `full` | 不处理（基线） | 上下文增长最快 |
| `window` | 只留最近 K 步 | 最省，但会丢掉早期发现（文件结构、已排除的假设） |
| `mask` | 保留全部动作，K 步前的命令输出换成占位符 | 动作轨迹完整，体积主要来自输出，通常省得多 |
| `summary` | K 步前的内容由模型滚动压缩为笔记 | 信息保留最好，但多一次模型调用，且小模型的摘要质量不确定 |

### 提交门控（`--gates`）
智能体声明完成时，harness 先核验，不合格就驳回并反馈。同一次运行里驳回达到上限（默认 3）后放行，防止死锁。

| 门控 | 检查 | 说明 |
|---|---|---|
| `nonempty` | 工作区相对 HEAD 有改动 | 挡住"什么都没改就提交" |
| `ran_tests` | 模型自己跑过测试、结果通过、之后代码没再变 | 证据型；按输出判断通过与否，因为 `pytest | tail` 会吞掉退出码 |
| `harness_tests` | harness 亲自跑 `--test-command`，必须通过 | 执行型，最可靠，但只能用智能体**可见**的测试命令 |

工作区变化用"临时索引 + `git write-tree`"的树哈希判断，不受提交命令里 `git add -A` 的暂存状态影响（早期版本用 `git status` 做指纹，被这个问题误判过，已用测试覆盖）。

## 使用

```bash
# 单配置
python -m experiments.run_baseline -m qwen3.5:4b --history mask --keep-last 4 --gates nonempty,ran_tests

# 一组配置对比（第一个为基线），自动出配对统计
python -m experiments.sweep -m qwen3.5:4b --repeats 3 --temperature 0.3 -o runs/sweep_q4b
python -m experiments.sweep -m qwen3.5:9b --configs full mask:4 "mask:4+nonempty,ran_tests" --repeats 3
```

配置写法：`<策略>[:<保留步数>][+<门控,门控>]`。默认扫 7 个配置：`full`、`window:6`、`mask:4`、`summary:4`、`full+nonempty,ran_tests`、`full+nonempty,harness_tests`、`mask:4+nonempty,ran_tests`。

输出：每个配置一个子目录（`report.md`、`results.jsonl`、轨迹），汇总在 `sweep_report.md`：解决率、平均步数、平均上下文长度、prompt token、门控驳回次数，以及相对基线的 Δ解决率（bootstrap 95% 区间）和 McNemar 精确检验。
轨迹 `info.context_chars` 记录了每一步实际发送的上下文长度，可直接画"上下文增长曲线"。

## 验证情况与局限

- 已验证：单元测试覆盖各历史策略的视图形状、角色交替、原历史不被修改、摘要失败降级；门控覆盖 8 种场景（空改动、未跑测试、测试后又改代码、管道吞退出码、harness 复测、驳回上限、与历史策略联用）；扫参用"偷懒型"假模型走通全流程。
- **没有验证**：qwen3.5 上的真实效果。以上测试只证明机制正确，不证明有收益。
- 当前 8 个任务只够"跑通"。单题占 12.5 个百分点，检测不出几个点的差别。正式比较前请扩到 50 题以上、每题重复 3 次。
- `harness_tests` 使用的是智能体可见的测试，所以在 SWE-bench 上只能用 `ran_tests`（隐藏测试无法使用）。
- `ran_tests` 靠正则识别测试命令、靠输出关键词判断通过，属于启发式，换测试框架可能需要调整 `TEST_CMD_RE` 和 `looks_passed`。
- `summary` 的额外模型调用已计入 token 统计；`window` 可能因丢失早期信息而变差，这是待检验的假设，不是结论。

## 建议先检验的假设

1. `mask` 能显著降低上下文长度而解决率不降（尤其在小窗口、大输出任务上）。
2. `window` 在需要回看早期发现的任务（如多文件的 `textstats`）上明显退化。
3. 门控对"过早提交"占比高的模型收益最大；先统计基线里"提交但未修好"的比例，它是门控收益的上限。
4. 门控驳回后模型是否真的采纳反馈，还是重复提交（看 `gate_rejects` 与轨迹）。
5. 不同规模（4b、9b、13b）上最优配置是否一致：预期小模型更依赖强约束，大模型更依赖保留信息。
