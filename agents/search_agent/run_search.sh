export NO_PROXY=localhost,127.0.0.1
export no_proxy=localhost,127.0.0.1
export HF_ENDPOINT=https://hf-mirror.com
# python openai_client.py \
#   --model qwen3.5:4b \
#   --model-url http://localhost:11434/v1 \
#   --index-path /Users/john/data/databases/browsecomp-plus/indexes/bm25/ \
#   --dense-index-glob "/Users/john/data/databases/browsecomp-plus/indexes/qwen3-embedding-0.6b/*.pkl" \
#   --query-file /Users/john/data/databases/browsecomp-plus/topics-qrels/queries.tsv \
#   --output-dir runs/bm25/qwen3-4b \
#   --num-threads 1 --max-turns 5 --limit 2


python openai_client.py \
  --retriever dense \
  --model qwen3.5:4b \
  --model-url http://localhost:11434/v1 \
  --index-path /Users/john/data/databases/browsecomp-plus/indexes/bm25/ \
  --dense-index-glob "/Users/john/data/databases/browsecomp-plus/indexes/qwen3-embedding-0.6b/*.pkl" \
  --query-file /Users/john/data/databases/browsecomp-plus/topics-qrels/queries.tsv \
  --output-dir runs/dense/qwen3-4b \
  --num-threads 1 --max-turns 5 --limit 2



# python openai_client.py \
#   --model Qwen/Qwen4-35B-A3B \
#   --api-key ms-432023e5-5bcd-4e27-be34-803059a202f5 \
#   --model-url https://api-inference.modelscope.cn/v1 \
#   --index-path /Users/john/data/databases/browsecomp-plus/indexes/bm25/ \
#   --query-file /Users/john/data/databases/browsecomp-plus/topics-qrels/queries.tsv \
#   --output-dir runs/bm25/qwen3-4b \
#   --num-threads 1 --max-turns 20 --limit 2

# python openai_client.py \
#   --model deepseek-flash \
#   --api-key $DEEPSEEK_API_KEY \
#   --model-url https://api.deepseek.com \
#   --index-path /Users/john/data/databases/browsecomp-plus/indexes/bm25/ \
#   --query-file /Users/john/data/databases/browsecomp-plus/topics-qrels/queries.tsv \
#   --output-dir runs/bm25/deepseek-flash \
#   --num-threads 1 --max-turns 20 --limit 2
