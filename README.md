# heocr-compute

**🌐 Website: [heocr.org](https://heocr.org)**

HeOCR's tooling for running open-data training and engine jobs on rented machines, so a laptop stops being the bottleneck. It has one tool, `heocr-remote`, which runs one job on a [RunPod](https://www.runpod.io) pod and keeps it inside a budget:
- the live account balance must cover open reservations, the new run's worst case, and a $20 reserve;
- the per-run cap is $25 by default.

Every pod is terminated at the end, whether the job succeeded or failed.

Python 3.11 or later. The core runner uses the standard library. The optional line-render publisher and autonomous training collector use the Hugging Face Hub client.

See [autonomous private Hub training](docs/autonomous-hf-training.md) for approved jobs that pull inputs on the pod and return snapshots through the private Hub.
For jobs staged from open roots that return one verified tar, see [autonomous private R2 archive return](docs/autonomous-r2-archive.md).

For comparator containers, see the [image digests, licences, and corresponding source](comparators/IMAGES.md#licences-and-source).
The Kraken and TrOCR images **contain non-open-source but redistributable components**.
Their Linux AMD64 PyTorch CPU wheel bundles Intel oneMKL under the
[Intel Simplified Software License (ISSL)](https://www.intel.com/content/dam/develop/external/us/en/documents/pdf/intel-simplified-software-license.pdf).
See the [image NOTICE](docker/comparators/NOTICE) for the bundled component disclosure.

```sh
pip install .
heocr-remote profiles
heocr-remote quote --profile cpu                 # live price, worst case, the caps' verdict; spends nothing
heocr-remote smoke --dry-run                     # the whole check, no pod
heocr-remote smoke                               # the smallest real run, at most $0.50; also proves the pod can remove itself
heocr-remote spend                               # month to date
heocr-remote sweep --dry-run                     # preview cleanup from your ledger
```

## Profiles

| Profile | Machine | Live price on 2026-11-18 | Default wall-time limit |
|---|---|---|---|
| `cpu` | 32 vCPUs, compute-optimised (`cpu3c`), 64 GB RAM | $0.97/h | 12 h (worst case $11.86) |
| `gpu` | 1 × RTX 4090 (24 GB), secure cloud | $0.90/h | 4 h (worst case $3.84) |
| `gpu --community` | the same on the community cloud | $0.35/h | 4 h (worst case $1.50) |
| `smoke` | 2 vCPUs (`cpu3c`) | $0.06/h | 30 min (worst case $0.05) |

When the default size has no capacity, `--cpu-flavor` and `--vcpus` (a power of two) choose another CPU size for `quote` and `run`; the caps and the live price check are unchanged. The `cpu` profile is sized for 4–8 lstmtraining runs side by side, eight at their usual four OpenMP threads. Prices are never taken from this table: every run reads the live catalogue price first. The images are RunPod's own:
- `runpod/base:1.0.2-ubuntu2404` for the CPU profiles;
- `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` for the GPU profile.

The job installs what it needs. For lstmtraining, it should check that its Tesseract version matches the one the round is compared with.

## A run

```sh
heocr-remote manifest ~/heocr-remote/open/synthetic/r10 -o r10.json   # every file with its sha256
heocr-remote run --purpose train --train-kind other --train-list list.tar:R10-TRAIN.jsonl --profile cpu --manifest r10.json \
  --r2-train-pins r10-pins.json --r2-archive-credentials ~/.config/heocr/r2-heocr-runs.env \
  --cmd 'bash in/train.sh' --hours 10
```

On the pod, the inputs are in `/heocr/in`. The job runs in `/heocr`, under `timeout`. The runner writes `/heocr/out/pod.json` (run id, pod id, pod type, hourly price) first, so the results name their machine. The job writes what should come back to `/heocr/out`, and anything else, such as intermediate checkpoints and scratch files, to `/heocr/work`. Its output goes to `/heocr/out/job.log`.

`run` goes through these steps, and stops at the first that fails:

1. **Sweep report.** List the heocr pods that `heocr-remote sweep` would end (below). A launch never ends a pod: sessions on one machine share the ledger, so such a pod may be another session's.
2. **Inputs.** Hash every manifest file again; a file that changed since the manifest stops the run. Check every file against the open roots and the local denylist (below).
3. **Training list.** `--purpose train` checks the job's list against the TRAIN registry (next section) before any pod or reservation exists.
4. **Money.** The ledger lock serializes admission and accounts for each newly booked run.
   - read the live price and the account balance;
   - compute the worst case: price × (wall-time limit + 15 min of start-up), plus disk;
   - refuse when the worst case exceeds the per-run cap (`--run-cap`) or the available balance after all open reservations and a $20 reserve. Apply an additional monthly cap if the operator supplies `--month-cap`;
   - reserve the worst case in the ledger.
5. **Pod.** Create it, then:
   - terminate it at once if it is billed more than 5% above the quote;
   - wait for SSH;
   - arm a dead-man's switch on the pod: after the wall-time limit plus 15 minutes, the pod removes itself with `runpodctl` and RunPod's pod-scoped key, even if this machine slept or lost its network. An SSH session does not inherit the container's environment, so the switch reads the pod id and key from the container's first process. If either is missing, or the image has no `runpodctl`, the run says which, and the sweeper is the only backstop.
6. **Upload** the manifest's files as one tar stream over SSH. On the pod, `sha256sum -c` checks every hash.
7. **Job.** Start it detached on the pod and poll for its exit code with short SSH calls, so a dropped connection doesn't end it. At the wall-time limit it ends as `timeout`.
8. **Results.** Pull back what the job left in `out/`, which must be checkpoints, logs and scores only. By suffix:
   - checkpoints: `.checkpoint`, `_checkpoint`, `.traineddata`, `.pt`, `.safetensors` and similar;
   - logs and scores: `.log`, `.json`, `.tsv`, `.txt`, `.csv`, `.md`.

   lstmtraining's intermediate checkpoints (`name_0.512_120_9000.checkpoint`) stay on the pod, unless `--pull-intermediate` is given. Further limits:
   - `--pull GLOB` narrows the set;
   - `--max-pull-gb` (2 GB by default) and this machine's free disk bound it.

   Every file's sha256 is compared with the pod's. A mismatch is fetched once more, then the run fails. The hashes are written to `SHA256SUMS` next to the results, in `~/heocr-remote/results/RUN_ID` by default.
9. **Terminate** the pod, on success, error, wall-time limit or Ctrl-C (SIGINT, SIGTERM and SIGHUP are trapped), and confirm it is gone. Write the ledger's final record. If termination can't be confirmed, the run says so loudly, and its reservation stays open in the ledger.

Without `--yes`, `run` asks before creating the pod. `--dry-run` does steps 1–3 against the live price and balance, lists orphans without terminating them, and shows the pod it would create. While a run is active on macOS, `caffeinate` keeps the machine from idle sleep.

Before reserving a CPU pod, `run`, `render-lines`, and `hf-train` check the 64-vCPU account ceiling. Provisioning CPU pods and unresolved local reservations count toward it. GPU pods contribute zero to this ceiling. The ledger lock coordinates launches that share the same ledger. RunPod still decides whether it can accept the create, including when another machine launches at the same time. Dry runs quote without requiring free vCPUs. If admission reports an unconfirmed reservation, check the existing run and reconcile it before relying on those slots.

CPU launches wait in the local queue by default while the account is full. The launcher records the wait in the ledger, logs each shortage, and rechecks about every five minutes. `heocr-remote spend` shows current waiters. Use `--max-wait HOURS` to override the default six hours or `--no-wait-for-capacity` for an immediate refusal. Keep the launcher running while queued. The ledger lock is free between checks. The launcher checks live budget and capacity before reserving, and the pod wall limit starts at launch. Account verification and budget errors stop the launch immediately.

## A training run needs a CLEAN list

`run` must say what it is: `--purpose train` or `--purpose other`. A training run, on a pod (`run`, `hf-train`) or on this machine (`train-local`), starts only if the TRAIN registry's checker calls its list CLEAN.

- **The list is an R2 pin.** Put it in its own small tar in the TRAIN bucket, pin it with the other inputs, and name it: `--train-list TARGET.tar:MEMBER`. The launcher downloads it from R2, checks its size and SHA-256, and checks those bytes. The recipe must name the same file. Every JSONL, TSV, CSV or JSON row list uploaded beside the recipe goes through the same check.
- **The registry is fetched fresh** from the main branch of the repository named in `~/.config/heocr/train_registry.toml` (`repository = "OWNER/NAME"`, `path = "FOLDER"`, `start_path = "FOLDER"`; never committed). They hold `check_train.py` and `check_start.py` with their tables.
- **Anything but exit 0 and `RESULT: CLEAN` refuses the run**: a hit, a row it cannot check, a missing registry, no network, a timeout. After a wait for capacity the check runs again.
- **`--train-kind` is required.** `handwriting` (also for router and segmenter lists) makes the checker demand a writer id in every real row; `other` is for everything else.
- **Starting weights are checked too.** The registry's `check_start.py` refuses banned weights. It reads the recipe, the lists and every pin's SHA-256 before a pod exists. The pod runs it again over all its inputs, inside archives too, before the recipe starts; if it fails there, the recipe never runs and the pod ends itself. `hf-train` and `train-local` run only the first of the two.
- **There is no override.** An exception is an entry in the registry, made by its owners. `--train-nc` says the model will carry a non-commercial licence; it changes the licence rules only.
- `--purpose other` is for renders and reading runs. It is refused if the command or an uploaded script has training code.
- The ledger keeps the purpose, the registry commit and each list's SHA-256.

What it does not see: lists inside the other pinned archives, and code inside archives. Keep both in the recipe or in the named list.

```sh
heocr-remote train-local --train-kind other --train-list LIST.jsonl -- python3 train.py --list LIST.jsonl
```

## Large returns: shards straight to R2

An autonomous archive run (`--r2-archive-credentials`) returns one `out/output.tar` of at most 2 GiB. For bigger outputs, such as a render of many GB, add `--r2-write-prefix BUCKET/PREFIX/`. It is off by default.

```sh
heocr-remote run --purpose other --profile cpu --manifest render.json --hours 20 \
  --r2-archive-credentials ~/.config/heocr/r2-heocr-runs.env \
  --r2-write-prefix heocr-train-private/invented-render/ --r2-max-shards 64 \
  --cmd 'bash in/render.sh'   # moves each finished tar into out/shards/
```

- **The job** writes each shard under a name starting with a dot, then renames it into `/heocr/out/shards/NAME.tar`: an uncompressed tar of at most 4 GiB with safe member names. A shard is taken only once it has been renamed in.
- **The pod's supervisor** checks every 10 s and uploads each finished shard to `PREFIX/RUN_ID/shard-NNNNN.tar`, in name order. It confirms the upload by `HEAD` (length and MD5 ETag) and then deletes the local copy, so the pod's disk holds only shards not yet uploaded. When the job ends, it uploads the rest. It then writes `PREFIX/RUN_ID/shards.json`, which lists each shard's source name, key, size, SHA-256 and MD5. If the job wrote no `out/output.tar`, its small return holds `job.log` and `shards.json`. A job that fails, writes more shards than were signed, or leaves anything else in `out/shards/` fails the run, and nothing further is uploaded.
- **The pod holds no credential.** This machine signs a create-only `PUT` and a `HEAD` for each of the run's keys (`--r2-max-shards`, at most 1024, 64 by default), valid only for the run. A key is never overwritten. The signing key stays here:
  - for `heocr-train-private`, the local Cloudflare token that already signs training outputs;
  - for any other bucket, a mode-600, bucket-scoped `--r2-write-credentials` file, in the same format as the archive credentials.
- **`collect-archive RUN_ID`**, after the pod is gone, also reads `shards.json` back. It checks it against the reserved run, pod, bucket and prefix, confirms every shard by `HEAD`, and saves the manifest next to the archive. Pass `--r2-write-credentials` if the run used one.

## CPU line rendering

Use the [bounded line-render template](docs/line-render-pilot.md) to render pinned open training text on a CPU pod and publish the verified artifacts to an existing private HeOCR dataset. The HF credential stays on the machine running `heocr-remote`.

## What may be sent

Only open training inputs go to a pod: synthetic lists, htext and public-domain scans. `policy.py` checks every file, by its path as given and after resolving symlinks, when the manifest is written and again before upload. No flag loosens it.

1. **Open roots, an allowlist.** A file is sent only when it lies under a root listed for one of the open categories: `synthetic`, `htext`, `pd_scans`, `own_captures` (HeOCR's own phone photos, scans and crops that are not test pages) or `public_body_dev` (the wide set's public_body pages named by an accepted DEV roster, in a folder of their own). Everything else is refused by default, including a symlink that leads out of its root. The categories are fixed in code. Where their roots are on a machine goes in a local file that is never committed:

   ```toml
   # ~/.config/heocr/remote_open_roots.toml
   [roots]
   synthetic = ["~/heocr-remote/open/synthetic"]
   htext = ["~/data/htext"]
   pd_scans = ["~/heocr-remote/open/pd_scans"]
   own_captures = ["~/heocr-remote/open/captures"]
   public_body_dev = ["~/heocr-remote/open/public_body_dev"]
   ```

2. **A local denylist,** also never committed: what must never leave the machine, even from inside an open root. It is required, so without it nothing is sent. One rule per line:

   ```text
   # ~/.config/heocr/remote_denylist.txt
   ~/data/private-set                 a path: it and everything under it
   */reference-texts/*                a glob on the full resolved path, ignoring case
   sha256-names: ~/data/private-set   files named by their sha256: a file with one of those hashes
                                      is refused wherever it sits and whatever it is called
   ```

`heocr-remote policy PATH…` shows what is in force and checks paths against it.

## The ledger

`~/.config/heocr/remote/spend.jsonl` (or `$HEOCR_REMOTE_STATE/spend.jsonl`), outside any repository. JSON lines, one per event:
- `queue`: a waiting run's ID, vCPU request, launcher identity and wait limit;
- `queue_end`: why a wait ended before reservation;
- `reserve` records the worst case, per-run cap and optional monthly cap before creation.
- `pod` records the created pod's ID and whole-pod hourly price.
- `usage` records measured runtime and its cost when positive provider billing is still pending. The full reservation remains open.
- `final` records `date`, `pod_type`, `hours`, `usd`, `usd_per_hr`, `usd_method` and `status`. Runs without a pod have no hourly rate.
- `billing` records a later, higher provider reading for a closed run.

For a completed worker receipt, the provider can return a partial positive charge at collection. With a valid rate, `usd` counts the higher of `provider_usd` and `runtime_usd` (hours from pod creation through worker finish times the pod rate). This runtime estimate excludes any later teardown or separate storage charges. The regular foreground runner retains its started-minute calculation with a disk allowance. Deadline bounds and hours inferred from a bill cannot independently establish cost.

`heocr-remote spend` and launch admission apply the same rule to historical receipts in memory. Raw events stay unchanged. Code that reads the ledger should use `Ledger.runs()` for each run's effective final or `Ledger.month_to_date()` for totals. Summing raw final lines can miss corrections or double-count a replacement receipt.

To recheck one closed run later, use `heocr-remote spend --refresh-billing RUN_ID`. This verifies the account, reads provider billing and appends a local event only for an increase. It keeps the original final month. Ordinary spend reporting stays offline. For an open reservation awaiting billing, collect again or let the sweeper reconcile it.

Month-to-date spend counts the latest final per run plus outstanding estimates for the UTC month. Each launch quote shows that total, the new run's worst case and the live balance. The optional monthly cap checks the total before each launch. The per-run cap uses the live quote, and the worker termination timer uses the wall deadline.

**The ledger counts this runner's spend.** Account-balance admission counts open reservations across month boundaries. It retains the full worst case for each unsettled run until billing is reconciled. Pending costs from other projects are outside the ledger, so use a dedicated account for a project-wide budget.

## The sweeper

`heocr-remote sweep` considers `heocr-…` pods whose exact RunPod pod IDs are recorded in the caller's ledger.
It lists any other `heocr-…` pods with a warning and leaves them running. Eligible pods include those:

- from a run that already finished;
- past its run's deadline;
- from a run whose runner process on this machine is gone.

It leaves two kinds of pod running unless `--force-run-id RUN_ID` names their run, even with `--all`:

- a pod whose run returns through R2 (`--r2-archive-credentials`): it ends itself;
- a pod still starting: no startup receipt yet, before its run's startup deadline. A detached launcher exits after the launch, so "its runner is gone" does not mean the run is.

It writes any missing final record when it can settle the run. Every `run` reports what a sweep would end, and ends nothing. `--all` includes live runs in the caller's ledger, and `--dry-run` only lists. To sweep regularly, add it to cron or launchd, for example every 30 minutes.

## Credentials and the account

- **API key.** It is read only from HeOCR's own key file, `~/.config/heocr/runpod.toml` (`apikey = "..."`, mode 600), or the file that `HEOCR_RUNPOD_CONFIG` names.
  - No other tool's configuration is read.
  - The `RUNPOD_API_KEY` variable is ignored too, since it may hold another project's key.
  - The key goes only into the `Authorization` header and is never printed or written.
- **Scopes.** The runner needs:
  - REST pods, read and write;
  - the catalogue, read;
  - GraphQL, read: the balance and the account's email;
  - billing, read: optional, for checking the ledger against RunPod's bills.

  The pod removes itself with RunPod's own pod-scoped key, not with this one.
- **Account check.** Before every command that calls RunPod, the runner asks which account the key belongs to, and refuses unless it is the one in a local file that is never committed:

  ```toml
  # ~/.config/heocr/remote_account.toml (or HEOCR_REMOTE_ACCOUNT)
  email = "..."      # the account's login address
  label = "heocr"    # how the ledger tags this account's runs
  ```

  The ledger tags every event with that label. The month's total, and so the cap, counts only the current account's runs. Earlier or other-account runs stay in the file as history, and `spend` reports them apart.
- **SSH** uses HeOCR's own key pair, `~/.config/heocr/remote/ssh/id_ed25519`, made on first use. Its public half is passed to the pod, so it needs no registration with any account.

## Tests

```sh
python -m unittest discover -s tests
```

Offline only: the RunPod API and the pod are fakes, the SSH tar streams run against local folders, and every path is an invented one in a temporary folder.

## Licence

Apache-2.0.
