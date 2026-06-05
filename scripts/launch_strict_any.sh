#!/usr/bin/env bash
# STRICT vLLM-aligned launch, MODEL-parameterized (same comm path as FP8 strict: no allreduce-fusion).
set -u
MODEL="${MODEL:?set MODEL}"
SGLANG=/sgl-workspace/sglang-v0.5.12/python
TP="${TP:-4}"; PORT="${PORT:-30100}"; GPUS="${GPUS:-0,1,2,3}"; LOG="${LOG:-/workspace/srv_strict_any.log}"
echo "[strict] model=$MODEL tp=$TP extra=$* -> $LOG"
sudo -E env HIP_VISIBLE_DEVICES="$GPUS" PYTHONUNBUFFERED=1 SGLANG_USE_AITER=1 \
  TORCH_EXTENSIONS_DIR=/tmp/torch-extensions MPLCONFIGDIR=/tmp/mpl-cache \
  PYTHONPATH="${SGLANG}:/sgl-workspace/aiter" \
  setsid /opt/venv/bin/python -m sglang.launch_server --model-path "$MODEL" \
    --tp-size "$TP" --context-length 131072 --max-running-requests 256 \
    --mem-fraction-static 0.9 --disable-radix-cache --attention-backend aiter \
    --disable-custom-all-reduce --reasoning-parser qwen3 --trust-remote-code \
    "$@" --host 0.0.0.0 --port "$PORT" > "$LOG" 2>&1 < /dev/null &
echo "[strict] detached pid=$!"
