#!/usr/bin/env bash
set -euo pipefail
export NO_PROXY=localhost,127.0.0.1
export no_proxy=localhost,127.0.0.1
python -m experiments.run_baseline -m qwen3.5:4b --sample 10 --seed 0
