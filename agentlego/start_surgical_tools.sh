#!/bin/bash
# Start the surgical tool server (AgentLego) with the 20 SURGENT tools.
#   ./start_surgical_tools.sh [qwen|gpt] [port]
#   qwen (default): tool VLM = Qwen3-VL-32B on an OpenAI-compatible server (TOOL_VLM_BASE, default http://localhost:12581/v1)
#   gpt:            tool VLM = an API model through SURGENT_API_URL (key in GPT_ASTRA_KEY or OPENAI_API_KEY)
set -e
cd "$(dirname "$0")"
VLM=${1:-qwen}
PORT=${2:-16182}
case "$VLM" in qwen|gpt) ;; *) echo "usage: $0 [qwen|gpt] [port]"; exit 1 ;; esac
export TOOL_VLM=$VLM
echo "Tool VLM: $VLM | port $PORT"
exec agentlego-server start --port "$PORT" --extra ./benchmark.py \
    --extra ./surgical_tools.py $(cat surgical_toollist.txt) --host 0.0.0.0
