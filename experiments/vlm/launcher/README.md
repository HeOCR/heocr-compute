# VLM pod launcher: start from this template, not from an old run's launcher

- `launch_pod_template.sh`: tries GPU plans cheapest first (retrying while RunPod reports no capacity), runs the ten-minute
  live-log check, then waits for the collector. `--dry-run` checks each plan with the launcher tool's own dry run. Every path
  (recipe, staged inputs, pins, job script, tools) and the plan list are `VLM_*` variables at the top; credentials are only
  ever paths to files (`VLM_ENV_FILE`, `VLM_ARCHIVE_CREDENTIALS`), never values. `VLM_PURPOSE` is required; a training run also sets `VLM_TRAIN_LIST` and `VLM_TRAIN_KIND`.
- `run_and_log_rc.sh LOG LABEL -- CMD...`: runs one command, appends `<UTC time> <LABEL> exit <rc>` to `LOG`, exits with `rc`.

The launcher's own exit status is the collector's. A failing ten-minute check is logged but does not stop the collector.

## Why: the old launchers logged "collector exit 0" for a crashed collector

Launchers copied from run to run ended like this:

```sh
caffeinate -i python await-return.py run.id results > collect.log 2>&1
echo "$(date -u +%T) collector exit $?" >> launch.log
exit 0
```

`$?` is expanded after the `$(date ...)` substitution in the same word, so it is `date`'s status, always 0; and the script then
exited 0 whatever happened. On 2026-12-13 a collector died on a RunPod network error while `launch.log` said `collector exit 0`.
The copies that also had `set -e` had the opposite gap: a failing collector ended the script before anything was logged.

Do not copy a launcher from an earlier run folder: those copies are kept unchanged because records cite them by hash, and they
all carry this bug. Copy `launch_pod_template.sh`, fill in the variables, and keep `run_and_log_rc.sh` beside it.

`tests/test_vlm_launcher_rc.py` runs both scripts under bash with stand-in tools (no pod, no network).
