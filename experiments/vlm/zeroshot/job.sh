#!/bin/bash
# Track 2 zero-shot: one open vision-language model over in/list.txt on one GPU pod. Raw answers + timing come back; the pod ends.
# --cmd 'MODEL=Qwen/Qwen3-VL-2B-Instruct REV=<commit> PROMPT=generic bash in/job.sh'
set -uo pipefail
cd /heocr; mkdir -p out/raw
export DEBIAN_FRONTEND=noninteractive HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
{ python3 -m venv /heocr/venv && /heocr/venv/bin/pip install -q "vllm==${VLLM:-0.11.2}" pillow; } > out/setup.log 2>&1
echo "start $(date -u +%FT%TZ) model=$MODEL rev=${REV:-main} prompt=$PROMPT files=$(wc -l < in/list.txt) gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)" > out/run.log
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > out/gpumem.txt 2>/dev/null & SMI=$!
/heocr/venv/bin/python in/infer.py --model "$MODEL" --rev "${REV:-main}" --prompt "$PROMPT" --list in/list.txt --out out >> out/run.log 2>&1
kill $SMI 2>/dev/null; echo "peak_gpu_mib $(sort -n out/gpumem.txt | tail -1)" >> out/run.log
echo "end $(date -u +%FT%TZ) raw=$(ls out/raw | wc -l)" >> out/run.log
rm -rf ~/.cache/huggingface 2>/dev/null; true
