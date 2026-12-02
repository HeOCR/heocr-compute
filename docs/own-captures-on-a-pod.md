# Running heocr (or a scorer) over our own captures on a many-core CPU pod

Our own phone photos and scans that are **not test pages** may be processed on remote pods. The policy has an open category `own_captures` for them; the roots are local (`~/.config/heocr/remote_open_roots.toml`, never committed), and a local denylist, by path and by content hash, still refuses held-out test material and documents that must stay local. Check a path: `heocr-remote policy PATH`.

## One worked example (tried on 20 captures; 4 vCPUs, 69 s for the 20 files, output back, pod gone)

```sh
cd ~/clones/heocr-compute
R=<open root>/_runs/my-run                              # a run folder UNDER an open root
mkdir -p $R/in-files
ln <a capture under an open root> $R/in-files/          # a hard link for each capture of your list
(cd $R && ls in-files | sed 's#^#in-files/#' > list.txt)
cp examples/own_captures/job.sh $R/job.sh
python3 -m heocr_compute.remote manifest $R -o $R/manifest.json        # the manifest must sit in the run folder
python3 -m heocr_compute.remote run --profile cpu --vcpus 32 --manifest $R/manifest.json \
   --cmd 'CORES=32 bash in/job.sh' --hours 2 --yes
```

- **Results** come back to `~/heocr-remote/results/<run id>/`: `json/<capture>.json` (one heocr output per capture), `run.log` (start, cores, version, end, counts), `setup.log`, `failed.txt` if any; every file is sha256 verified. The pod is terminated at the end, on success or failure.
- **Pass `CORES=<vCPUs>`:** inside the pod `nproc` says 1 whatever the size (a cgroup limit), so `job.sh` takes the core count from `CORES` (default: the host's online CPUs).
- **Capacity:** RunPod's CPU pods are often sold out. On 2 Dec 32, 16 and 8 vCPUs (`cpu3c` and `cpu5c`) were refused, and 4 vCPUs and the 2-vCPU smoke worked. Try `--vcpus 16|8|4` or `--cpu-flavor cpu5c`; `quote --profile cpu --vcpus N` shows the price and the caps. A refused create retries by itself and gives up after about 5 minutes.
- **Cost:** about $0.12 an hour at 4 vCPUs and about $1 an hour at 32. `--hours` bounds the worst case.
- **A scorer instead of heocr:** change the one `xargs` line in `job.sh` (and `HEOCR_SPEC`/`MODEL` at the top). The scorer's code and gold must be in the run folder too (hard link them from an open root). Outputs are limited to logs and scores (`.json .tsv .txt .csv .log .md`).
- **heocr version:** `HEOCR_SPEC='heocr==0.3.1'` in the environment of `job.sh` (set it in `--cmd`), or a wheel hard-linked into the run folder. `MODEL` is the `heocr --download-model` name (default `heocr_modern_measured`).
