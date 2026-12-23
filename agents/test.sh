cd /Users/john/git/course/agents/locomo_exp

# 1. 看实际生成了哪些 jsonl / 目录
find . -maxdepth 3 -name "*.jsonl" -o -name "outputs*"

# 2. 确认 Ollama 服务端与模型是否正常响应（排障用，非正式基线）
# curl -s http://localhost:11434/api/tags
