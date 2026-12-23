export NO_PROXY=localhost,127.0.0.1
export no_proxy=localhost,127.0.0.1

python niah_ollama.py \
  --model qwen3.5:4b \
  --haystack_file background/apple.txt \
  --needle "The secret passkey is BLUE-ORCHID-7391." \
  --answer "BLUE-ORCHID-7391" \
  --question "What is the secret passkey?"
