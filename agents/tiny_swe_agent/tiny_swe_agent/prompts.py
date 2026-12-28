"""提示词模板。

刻意使用英文：小模型（尤其是 7B 以下的代码模型）对英文指令的遵循度通常更好。
教学时可以让学生改成中文，对比格式错误率的变化，这本身就是个好实验。
"""

# 提交信号：命令输出的"第一行"等于它，就视为任务结束。
SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

SYSTEM_PROMPT = (
    "You are a helpful assistant that can interact with a computer by running "
    "shell commands to solve programming tasks."
)

INSTANCE_PROMPT = """\
Please solve the following task in the current working directory.

<task>
{task}
</task>

## Response format
Every response MUST contain:
1. A short THOUGHT: your reasoning and what you will do next.
2. EXACTLY ONE bash code block containing ONE command (you may chain with && or ||).

Example:

THOUGHT: I should look at the repository layout first.

```bash
ls -la
```

## Rules
- Each command runs in a fresh subshell: `cd` and environment variables do NOT
  persist between commands. Use `cd dir && cmd` inside a single command.
- No interactive programs (vim, nano, python REPL, less). Edit files with
  sed, `cat <<'EOF' > file`, or small python scripts.
- A command times out after {timeout} seconds.
- Long output is truncated; use head / tail / grep to focus.

## Recommended workflow
1. Explore the codebase and find the relevant files.
2. Write a small script that reproduces the problem (when applicable).
3. Edit the source code to fix it.
4. Re-run your script / the tests to verify. Think about edge cases.
5. Submit.

## Submitting
When you are done, run this as your command (it must be the first thing that
prints output):

```bash
echo {sentinel}
```

You may chain it to print your final patch:
`echo {sentinel} && git add -A && git diff --cached`
After submitting you cannot continue working.
"""

FORMAT_ERROR_PROMPT = (
    "Format error: I found {n} ```bash code blocks in your reply, but exactly 1 is "
    "required. Reply with a short THOUGHT followed by exactly ONE ```bash block."
)

OBSERVATION_PROMPT = "<returncode>{returncode}</returncode>\n<output>\n{output}\n</output>"

TIMEOUT_PROMPT = (
    "The command timed out after {timeout} seconds and was killed. "
    "Partial output (if any):\n<output>\n{output}\n</output>\n"
    "Try a faster command, or run it on a smaller input."
)

TRUNCATION_NOTE = (
    "\n[... {n} characters elided; narrow your command with grep/head/tail ...]\n"
)
