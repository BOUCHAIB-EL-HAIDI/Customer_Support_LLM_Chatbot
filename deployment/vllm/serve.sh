#!/usr/bin/env bash
set -e
MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
vllm serve "$MODEL" --host 0.0.0.0 --port 8001
