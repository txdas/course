#!/usr/bin/env bash
set -euo pipefail

export NO_PROXY=localhost,127.0.0.1
export no_proxy=localhost,127.0.0.1
export HF_ENDPOINT=https://hf-mirror.com
export ZHIPUAI_BASE_URL="https://open.bigmodel.cn/api/paas/v4/"
export ZHIPUAI_API_KEY="18c45b6fcd1d48c495ee92a685b8563d.JbCOncrlyIaUWzwo"


#gemma4:e2b qwen3.5:4b naive_rag,structured_mem,hybrid_rag,hybrid_rerank,full_context,oracle_evidence
model=qwen3.5:4b
dataset=data/locomo10.json
# methods=naive_rag,structured_mem,hybrid_rag,hybrid_rerank,extractive_mem,tree_mem,agent_tree,full_context,oracle_evidence
methods=naive_rag,hybrid_rag,full_context,memoryos,memoryos_no_lpm,memoryos_mtm_only,mem0,mem0g
mkdir -p outputs/$model

# python run_exp.py --data $dataset --split dev --methods extractive_mem --dry-run
# python run_exp.py --data $dataset --split dev --methods tree_mem --tree-model $model --dry-run
# python agent_demo.py --data $dataset --model $model --mode tools
# python train_manager.py --data $dataset --model Qwen/Qwen2.5-0.5B-Instruct --out outputs/mgr_rl_v1
# python memoryos_demo.py --data $dataset --sessions 4 --model gemma4:e2b
# python run_exp.py --data $dataset --split dev --methods memoryos --dry-run
# python mem0_demo.py --data $dataset --sessions 3 --model $model

# python eval_retrieval.py --data data/locomo10.json


python -u run_exp.py \
    --data $dataset \
    --split dev \
    --local \
    --model $model \
    --tree-model $model \
    --top-k 10 \
    --trace \
    --methods $methods \
    --max-context-tokens 2400 \
    --cache-dir caches/$model \
    --out-dir outputs/$model


# model="GLM-4-Flash"
# python -u run_exp.py \
#     --data $dataset \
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
#     --judge-model gemma4:e2b \
#     --out-dir outputs/$model/analysis

# python plot_analysis.py \
#     --pareto outputs/$model/analysis/pareto_by_category.json \
#     --noise outputs/$model/analysis/noise_sweep.json \
#     --out-dir outputs/$model/figures
