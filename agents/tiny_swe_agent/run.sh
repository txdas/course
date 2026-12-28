export NO_PROXY=localhost,127.0.0.1
export no_proxy=localhost,127.0.0.1
# python -m tiny_swe_agent.run -m qwen3.5:4b  --workdir demo --copy \
#   -t "修复 calc.py 中 test_even 失败的 bug，验证后提交" -o runs/demo.traj.json
#
# python -m experiments.run_baseline --selfcheck

python -m experiments.run_baseline -m gemma4:e2b
