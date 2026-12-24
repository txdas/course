#!/usr/bin/env bash
set -euo pipefail

export NO_PROXY=localhost,127.0.0.1
export no_proxy=localhost,127.0.0.1
export OPENAI_API_KEY="ollama"
export OPENAI_BASE_URL="http://localhost:11434/v1"

#gemma4:e2b naive_rag,structured_mem,full_context,oracle_evidence
model=qwen3.5:4b
methods=naive_rag,structured_mem,full_context,oracle_evidence
mkdir -p outputs/$model


python -u run_exp.py \
    --data data/locomo10.json \
    --split dev \
    --model $model \
    --top-k 10 \
    --methods $methods \
    --max-context-tokens 3600 \
    --cache-dir caches/$model \
    --out-dir outputs/$model

python analyze_records.py \
    --input "outputs/$model/records_*.jsonl" \
    --out-dir outputs/$model/analysis

python plot_analysis.py \
    --pareto outputs/$model/analysis/pareto_by_category.json \
    --noise outputs/$model/analysis/noise_sweep.json \
    --out-dir outputs/$model/figures
