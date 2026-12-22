#!/usr/bin/env bash
# Template launcher for one VLM GPU pod run: try GPU plans cheapest first until one has capacity, run a live-log
# check at ten minutes, then wait for the collector to bring the run's archive home.
#
# Usage: launch_pod_template.sh RESULTS_DIR HOURS MAXCAP [--dry-run]
#
#   RESULTS_DIR  launch.log, run.id, the per-attempt logs and results/ go here (dry runs log to dry-launch.log).
#   HOURS        pod hours; the job limit is HOURS x 3600 - VLM_LIMIT_MARGIN_S seconds.
#   MAXCAP       USD; a plan whose cap, price x (HOURS + VLM_CAP_PAD_H), is above it is skipped.
#   --dry-run    each plan is checked by the launcher tool's own --dry-run; nothing starts, nothing is collected.
#
# Exit status: the collector's own exit status once a pod has started; 1 when no plan started; 2 on bad usage.
# Every setting below is read from the environment (or filled in on a copy); give absolute paths, since the
# launcher cds into VLM_WORK_DIR (VLM_PYTHON, VLM_LIVE_LOG_PY and VLM_AWAIT_PY may be relative to it). Nothing here holds a credential:
# VLM_ENV_FILE and VLM_ARCHIVE_CREDENTIALS are paths to files, and neither file's contents is ever printed.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# ---- the run: inputs and recipe -------------------------------------------------------------------------
VLM_MANIFEST=${VLM_MANIFEST:-}            # --manifest: the run's recipe JSON
VLM_STAGING_ROOT=${VLM_STAGING_ROOT:-}    # --root: the staged input folder
VLM_PINS=${VLM_PINS:-}                    # --r2-train-pins: pinned R2 inputs JSON (empty: not passed)
VLM_PURPOSE=${VLM_PURPOSE:-}              # --purpose: train or other
VLM_TRAIN_LIST=${VLM_TRAIN_LIST:-}        # --train-list: TARGET.tar:MEMBER in the pins (train only; checked before any pod)
VLM_TRAIN_KIND=${VLM_TRAIN_KIND:-}        # --train-kind: handwriting or other (train only)
VLM_TRAIN_NC=${VLM_TRAIN_NC:-}            # 1: the model will carry a non-commercial licence (--train-nc)
VLM_JOB=${VLM_JOB:-}                      # pod-side job script, relative to the staged root (e.g. in/job.sh)
VLM_PLANS=${VLM_PLANS:-}                  # "GPU|cloud|USD per hour" entries, ';'-separated, cheapest first
VLM_DISK_GB=${VLM_DISK_GB:-200}
VLM_MAX_UPLOAD_GB=${VLM_MAX_UPLOAD_GB:-64}
VLM_LIMIT_MARGIN_S=${VLM_LIMIT_MARGIN_S:-2700}  # job limit = HOURS x 3600 - this
VLM_CAP_PAD_H=${VLM_CAP_PAD_H:-0.75}            # cap = price x (HOURS + this)
VLM_MIN_POD_S=${VLM_MIN_POD_S:-660}             # the pod stays up at least this long, so the ten-minute check sees it
VLM_WINDOW_S=${VLM_WINDOW_S:-7200}              # stop retrying for capacity after this many seconds
VLM_RETRY_SLEEP_S=${VLM_RETRY_SLEEP_S:-300}

# ---- the tools: launcher, ten-minute check, collector ------------------------------------------------------
VLM_WORK_DIR=${VLM_WORK_DIR:-}            # the tools' working folder; the launcher cds here
VLM_PYTHON=${VLM_PYTHON:-work/venv/bin/python}
VLM_HOST_PYTHON=${VLM_HOST_PYTHON:-python3}     # only for cap and limit arithmetic
VLM_PYTHONPATH=${VLM_PYTHONPATH:-}        # e.g. a heocr-compute checkout (empty: PYTHONPATH left as is)
VLM_REMOTE_PY=${VLM_REMOTE_PY:-}          # launcher tool, called as: run --profile gpu ...
VLM_LIVE_LOG_PY=${VLM_LIVE_LOG_PY:-work/live-log-at-ten.py}   # empty: no ten-minute check
VLM_AWAIT_PY=${VLM_AWAIT_PY:-work/await-return.py}
VLM_RUN_AND_LOG_RC=${VLM_RUN_AND_LOG_RC:-$here/run_and_log_rc.sh}
VLM_KEEP_AWAKE=${VLM_KEEP_AWAKE-caffeinate -i}  # set empty to run without it; skipped where it is missing

# ---- credentials: paths only -------------------------------------------------------------------------------
VLM_ENV_FILE=${VLM_ENV_FILE:-}            # KEY=value file exported to the tools (storage keys); never printed
VLM_ARCHIVE_CREDENTIALS=${VLM_ARCHIVE_CREDENTIALS:-}  # path handed to --r2-archive-credentials (empty: not passed)

R=${1:?results dir}; hours=${2:?hours}; maxcap=${3:?maxcap}; mode=${4:-}
case "$mode" in ""|--dry-run) ;; *) echo "unknown mode: $mode" >&2; exit 2 ;; esac
for v in VLM_MANIFEST VLM_STAGING_ROOT VLM_PURPOSE VLM_JOB VLM_PLANS VLM_WORK_DIR VLM_REMOTE_PY VLM_ENV_FILE; do
  if [[ -z ${!v} ]]; then echo "$v is not set" >&2; exit 2; fi
done
[[ -r $VLM_ENV_FILE ]] || { echo "VLM_ENV_FILE is not a readable file" >&2; exit 2; }

mkdir -p "$R"
R=$(cd "$R" && pwd)
tag=${mode:+dry-}
L="$R/${tag}launch.log"
note() { echo "$(date -u +%T) $*" >> "$L"; }

limit=$("$VLM_HOST_PYTHON" -c 'import sys; print(int(float(sys.argv[1]) * 3600 - int(sys.argv[2])))' "$hours" "$VLM_LIMIT_MARGIN_S")
keep_awake=()
if [[ -n $VLM_KEEP_AWAKE ]]; then
  read -ra keep_awake <<< "$VLM_KEEP_AWAKE"
  command -v "${keep_awake[0]}" > /dev/null 2>&1 || keep_awake=()
fi
IFS=';' read -ra plans <<< "$VLM_PLANS"
pins=(); [[ -n $VLM_PINS ]] && pins=(--r2-train-pins "$VLM_PINS")
archive=(); [[ -n $VLM_ARCHIVE_CREDENTIALS ]] && archive=(--r2-archive-credentials "$VLM_ARCHIVE_CREDENTIALS")
purpose=(--purpose "$VLM_PURPOSE")
[[ -n $VLM_TRAIN_LIST ]] && purpose+=(--train-list "$VLM_TRAIN_LIST")
[[ -n $VLM_TRAIN_KIND ]] && purpose+=(--train-kind "$VLM_TRAIN_KIND")
[[ $VLM_TRAIN_NC == 1 ]] && purpose+=(--train-nc)
dry=(); [[ -n $mode ]] && dry=("$mode")

set -a; source "$VLM_ENV_FILE"; set +a
cd "$VLM_WORK_DIR"
[[ -n $VLM_PYTHONPATH ]] && export PYTHONPATH="$VLM_PYTHONPATH"

pod_cmd="set -e; bash $VLM_JOB $limit; delay=\$(($VLM_MIN_POD_S - SECONDS)); if (( delay > 0 )); then sleep \"\$delay\"; fi"
give_up=$(( $(date +%s) + VLM_WINDOW_S ))
while :; do
  for plan in ${plans[@]+"${plans[@]}"}; do
    IFS='|' read -r gpu cloud price <<< "$plan"
    cap=$("$VLM_HOST_PYTHON" -c 'import math, sys; p, h, pad = map(float, sys.argv[1:]); print(math.ceil(p * (h + pad) * 100) / 100)' \
      "$price" "$hours" "$VLM_CAP_PAD_H")
    if "$VLM_HOST_PYTHON" -c 'import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)' "$cap" "$maxcap"; then
      note "${tag}skip $gpu $cloud: cap $cap > MAXCAP $maxcap"; continue
    fi
    flag=(); [[ $cloud == community ]] && flag=(--community)
    log="$R/${tag}launch-attempt-${gpu// /_}-$cloud.log"
    note "${tag}try $gpu $cloud (--hours $hours, cap $cap, limit $limit)"
    if VLM_SMOKE_GPU="$gpu" VLM_DISK_GB="$VLM_DISK_GB" ${keep_awake[@]+"${keep_awake[@]}"} "$VLM_PYTHON" -B -u "$VLM_REMOTE_PY" run \
        --profile gpu "${purpose[@]}" ${flag[@]+"${flag[@]}"} --manifest "$VLM_MANIFEST" --root "$VLM_STAGING_ROOT" --cmd "$pod_cmd" \
        --hours "$hours" --run-cap "$cap" --max-upload-gb "$VLM_MAX_UPLOAD_GB" ${pins[@]+"${pins[@]}"} \
        ${archive[@]+"${archive[@]}"} --yes ${dry[@]+"${dry[@]}"} > "$log" 2>&1; then
      if [[ -n $mode ]]; then note "dry run passed on $gpu $cloud"; continue; fi
      run_id=$(grep -o 'run [0-9]\{8\}-[0-9]\{6\}-[0-9a-f]\{4\}' "$log" | tail -1 | cut -d' ' -f2 || true)
      if [[ -z $run_id ]]; then note "started on $gpu $cloud but no run id in $(basename "$log"); not collected"; exit 1; fi
      echo "$run_id" > "$R/run.id"
      note "launched on $gpu $cloud: $run_id"
      # The ten-minute check is logged but never stops the collector: a pod that is up must still be collected.
      if [[ -n $VLM_LIVE_LOG_PY ]]; then
        "$VLM_RUN_AND_LOG_RC" "$L" ten-minute-check -- "$VLM_PYTHON" -B "$VLM_LIVE_LOG_PY" "$R/run.id" \
          > "$R/ten-minute.log" 2>&1 || true
      fi
      rc=0
      "$VLM_RUN_AND_LOG_RC" "$L" collector -- ${keep_awake[@]+"${keep_awake[@]}"} "$VLM_PYTHON" -B "$VLM_AWAIT_PY" \
        "$R/run.id" "$R/results" > "$R/collect.log" 2>&1 || rc=$?
      exit "$rc"
    fi
    note "failed on $gpu $cloud: $(tail -1 "$log")"
    grep -q "no longer any instances available\|create refused" "$log" || exit 1
  done
  [[ -n $mode ]] && exit 0
  if (( $(date +%s) >= give_up )); then note "no capacity within $(( VLM_WINDOW_S / 60 )) min; stopped"; exit 1; fi
  sleep "$VLM_RETRY_SLEEP_S"
done
