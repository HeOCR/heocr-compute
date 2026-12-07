#!/usr/bin/env bash
# Autonomous pod entrypoint. A failed smoke still returns its diagnostic log.
set -euo pipefail
cd /heocr
umask 077
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
mkdir -p out work
started=$SECONDS
run_training() {
    echo "$(date -u +%FT%TZ) preparing whole-page training"
    python3 -m venv --system-site-packages work/venv
    if ! work/venv/bin/python -c 'import torchvision' >/dev/null 2>&1; then
        work/venv/bin/python -m pip --disable-pip-version-check install -q --no-deps \
            --index-url https://download.pytorch.org/whl/cu128 'torchvision==0.23.0'
    fi
    work/venv/bin/python -m pip --disable-pip-version-check install -q \
        'transformers==4.57.6' 'peft==0.18.1' 'Pillow==11.3.0'
    python3 in/unpack.py /heocr/r2-in/base.tar /heocr/work/base base
    python3 in/unpack.py /heocr/r2-in/train.tar /heocr/work/dataset train
    echo "$(date -u +%FT%TZ) starting model"
    work/venv/bin/python -u in/train.py --base work/base --dataset work/dataset --output out "$@"
}
if [[ "${1:-}" == smoke ]]; then
    shift
    ( run_training --synthetic-only "$@" ) > >(tee out/training.log) 2>&1 &
    child=$!
    status=0
    wait "$child" || status=$?
    printf '%s\n' "$status" > out/training.exit
    echo "$(date -u +%FT%TZ) training exit=$status"
    # Keep the pod reachable for the required 10-minute live log read.
    remaining=$((660 - SECONDS + started))
    if (( remaining > 0 )); then sleep "$remaining"; fi
else
    ( run_training --save-adapter "$@" ) > >(tee out/training.log) 2>&1 &
    child=$!
    status=0
    wait "$child" || status=$?
    printf '%s\n' "$status" > out/training.exit
fi
# Absolute paths and unrelated intermediate state are excluded from the return.
items=(training.log training.exit pod.json)
for artifact in training.json adapter; do
    if [[ -e "out/$artifact" ]]; then items+=("$artifact"); fi
done
tar -C out -cf out/output.tar "${items[@]}"
