#!/usr/bin/env bash
# Autonomous pod entrypoint. A failed smoke still returns its diagnostic log.
set -euo pipefail
cd /heocr
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
mkdir -p out work
started=$SECONDS
backend=qwen
base_mode=base
transformers_version=4.57.6
peft_version=0.18.1
if [[ "${1:-}" == granite ]]; then
    backend=granite
    base_mode=granite-base
    transformers_version=5.23.0
    peft_version=0.22.0
    shift
fi
run_training() {
    echo "$(date -u +%FT%TZ) preparing whole-page training"
    python3 -m venv --system-site-packages work/venv
    if ! work/venv/bin/python -c 'import torchvision' >/dev/null 2>&1; then
        work/venv/bin/python -m pip --disable-pip-version-check install -q --no-deps \
            --index-url https://download.pytorch.org/whl/cu128 'torchvision==0.23.0'
    fi
    work/venv/bin/python -m pip --disable-pip-version-check install -q \
        "transformers==$transformers_version" "peft==$peft_version" 'Pillow==11.3.0'
    python3 in/unpack.py /heocr/r2-in/base.tar /heocr/work/base "$base_mode"
    python3 in/unpack.py /heocr/r2-in/train.tar /heocr/work/dataset train
    echo "$(date -u +%FT%TZ) starting model"
    work/venv/bin/python -u in/train.py --base work/base --dataset work/dataset --output out --backend "$backend" "$@"
}
smoke=0
if [[ "${1:-}" == smoke ]]; then
    smoke=1
    shift
    mode=--synthetic-only
else
    mode=--save-adapter
fi
( run_training "$mode" "$@" ) > out/training.log 2>&1 &
child=$!
status=0
wait "$child" || status=$?
printf '%s\n' "$status" > out/training.exit
echo "$(date -u +%FT%TZ) training exit=$status"
if (( smoke )); then
    # Keep the pod reachable for the required 10-minute live log read.
    remaining=$((660 - SECONDS + started))
    if (( remaining > 0 )); then sleep "$remaining"; fi
fi
# Absolute paths and unrelated intermediate state are excluded from the return.
items=(training.log training.exit pod.json)
for artifact in training.json adapter; do
    if [[ -e "out/$artifact" ]]; then items+=("$artifact"); fi
done
tar -C out -cf out/output.tar "${items[@]}"
