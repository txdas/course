#!/usr/bin/env bash
set -euo pipefail

unset HTTP_PROXY HTTPS_PROXY ALL_PROXY FTP_PROXY \
      http_proxy https_proxy all_proxy ftp_proxy \
      OPENAI_PROXY OPENAI_HTTP_PROXY OPENAI_HTTPS_PROXY \
      REQUESTS_CA_BUNDLE CURL_CA_BUNDLE 2>/dev/null || true

export NO_PROXY=localhost,127.0.0.1
export no_proxy=localhost,127.0.0.1
export OPENAI_API_KEY="ollama"
export OPENAI_BASE_URL="http://localhost:11434/v1"

# 1. 强制关闭 Python stdout/stderr 缓冲
export PYTHONUNBUFFERED=1
# 2. 若重定向/后台跑，让 tqdm 也能按间隔吐出文本进度
export TQDM_MININTERVAL=2


mkdir -p outputs/gemma4:e2b
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    python -u run_exp.py \
      --data data/locomo10.json \
      --split dev \
      --model gemma4:e2b \
      --top-k 3 \
      --max-context-tokens 1800 \
      --cache-dir caches/gemma4:e2b \
      --out-dir outputs/gemma4:e2b \
  2>&1 | tee -a outputs/gemma4:e2b/console_dev.log

# mkdir -p outputs/qwen3.5:4b
#
# env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
#     -u http_proxy -u https_proxy -u all_proxy \
#     python -u run_exp.py \
#       --data data/locomo10.json \
#       --split dev \
#       --model qwen3.5:4b \
#       --top-k 3 \
#       --max-context-tokens 1800 \
#       --cache-dir caches/qwen3.5:4b \
#       --out-dir outputs/qwen3.5:4b \
#   2>&1 | tee -a outputs/qwen3.5:4b/console_dev.log
