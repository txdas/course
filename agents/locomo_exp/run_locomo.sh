#!/usr/bin/env bash
set -euo pipefail

export NO_PROXY=localhost,127.0.0.1
export no_proxy=localhost,127.0.0.1
export HF_ENDPOINT=https://hf-mirror.com
export ZHIPUAI_BASE_URL="https://open.bigmodel.cn/api/paas/v4/"
export ZHIPUAI_API_KEY="18c45b6fcd1d48c495ee92a685b8563d.JbCOncrlyIaUWzwo"


#gemma4:e2b qwen3.5:4b naive_rag,structured_mem,hybrid_rag,hybrid_rerank,full_context,oracle_evidence
model=qwen3.5:4b
# methods=naive_rag,structured_mem,hybrid_rag,hybrid_rerank,full_context,oracle_evidence
methods=hybrid_rag,hybrid_rerank
mkdir -p outputs/$model

# python eval_retrieval.py --data data/locomo10.json


python -u run_exp.py \
    --data data/locomo10.json \
    --split dev \
    --local \
    --model $model \
    --top-k 10 \
    --methods $methods \
    --max-context-tokens 2400 \
    --cache-dir caches/$model \
    --out-dir outputs/$model


# model="GLM-4-Flash"
# python -u run_exp.py \
#     --data data/locomo10.json \
#     --split dev \
#     --model $model \
#     --base_url $ZHIPUAI_BASE_URL \
#     --api_key $ZHIPUAI_API_KEY \
#     --top-k 10 \
#     --methods hybrid_rerank \
#     --max-context-tokens 2400 \
#     --cache-dir caches/$model \
#     --out-dir outputs/$model


# python analyze_records.py \
#     --input "outputs/$model/records_*.jsonl" \
#     --out-dir outputs/$model/analysis
#
# python plot_analysis.py \
#     --pareto outputs/$model/analysis/pareto_by_category.json \
#     --noise outputs/$model/analysis/noise_sweep.json \
#     --out-dir outputs/$model/figures
