python -m tiny_swe_agent.run -m qwen3.5:4b  --workdir demo --copy \
  -t "修复 calc.py 中 test_even 失败的 bug，验证后提交" -o runs/demo.traj.json
