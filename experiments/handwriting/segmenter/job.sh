#!/usr/bin/env bash
# hw-segmenter v1 (heocr-data, 2026-12-13): our own blla-style line segmenter, Kraken 7.2 ketos segtrain FROM SCRATCH
# (no -i/--load/--resume: no stock blla weights). Inputs: one R2 heocr-train-private TRAIN tar (pinned sha below).
# Output: out/output.tar = keep/ (best weights .safetensors + sha, segtest metrics, logs, freeze). Training only.
set -Eeuo pipefail
umask 077
cd /heocr
mkdir -p work out/keep
LOG=/heocr/out/keep/chain.txt
TRAIN_SHA="${TRAIN_SHA:?}"; EPOCHS="${EPOCHS:-30}"; TRAIN_SECONDS="${TRAIN_SECONDS:-18000}"; WORKERS="${WORKERS:-$(( $(nproc) > 10 ? 8 : $(nproc) - 2 ))}"
finish() {
    code=$?; trap - EXIT; set +e; cd /heocr
    echo "$code" > out/keep/status.txt
    cp out/job.log out/keep/job.log 2>/dev/null
    ls -laR work/ckpt > out/keep/ckpt-list.txt 2>/dev/null
    (cd out && tar cf output.tar keep); exit 0
}
trap finish EXIT
stamp() { echo "== $(date -u +%H:%M:%S) $*" | tee -a $LOG; }
stamp "gpu"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a $LOG; nproc | tee -a $LOG
stamp "venv: torch 2.9.1 (cu128) + kraken 7.2 with the heocr [handwriting] lock as constraints"
python3 -m venv /heocr/kv
/heocr/kv/bin/pip install -q --disable-pip-version-check torch==2.9.1 torchvision==0.24.1
/heocr/kv/bin/pip install -q --disable-pip-version-check -c in/constraints.txt kraken==7.2
/heocr/kv/bin/pip freeze > out/keep/freeze.txt
/heocr/kv/bin/python -c "import torch,kraken;from importlib.metadata import version;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0),'kraken',version('kraken'))" | tee -a $LOG
stamp "inputs"
test "$(sha256sum r2-in/hwseg-train.tar | cut -d' ' -f1)" = "$TRAIN_SHA"
tar -xf r2-in/hwseg-train.tar -C work && rm -f r2-in/hwseg-train.tar
cd work/data
sha256sum -c --quiet MANIFEST.sha256
wc -l train.lst val.lst | tee -a $LOG
cp COUNTS.json /heocr/out/keep/ 2>/dev/null || true
stamp "calibration: 1 epoch on 300 train entries + 40 val pages (throwaway weights)"
shuf -n 300 --random-source=<(yes) train.lst > calib.lst; head -40 val.lst > calib-val.lst
t0=$(date +%s)
/heocr/kv/bin/ketos -d cuda:0 --workers "$WORKERS" --threads 4 -s 1 segtrain -o /heocr/work/calib -f page -t calib.lst -e calib-val.lst \
  --augment -N 1 -q fixed > /heocr/out/keep/calib.log 2>&1 || { stamp "calibration failed"; tail -30 /heocr/out/keep/calib.log; exit 3; }
t1=$(date +%s); rm -rf /heocr/work/calib
NT=$(wc -l < train.lst); NV=$(wc -l < val.lst)
EPOCHS=$(python3 -c "import sys;t,nt,nv,cap=map(float,sys.argv[1:]);per=max(t-20,t*0.6)/(300+40*0.4);ep=(cap*0.93)/(per*(nt+nv*0.4));print(max(3,min(40,int(ep))))" $((t1-t0)) $NT $NV $TRAIN_SECONDS)
stamp "calibration $((t1-t0))s for 300+40 -> EPOCHS=$EPOCHS (train entries $NT, val $NV, cap ${TRAIN_SECONDS}s)"
stamp "segtrain from scratch: $EPOCHS epochs (fixed), cosine, AdamW 2e-4, warmup 1000, augment, seed 20261213, cap ${TRAIN_SECONDS}s"
set +e
timeout --signal=INT --kill-after=300 "$TRAIN_SECONDS" /heocr/kv/bin/ketos -d cuda:0 --workers "$WORKERS" --threads 4 -s 20261213 \
  segtrain -o /heocr/work/ckpt/hwseg -f page -t train.lst -e val.lst --augment -N "$EPOCHS" -q fixed \
  --optimizer AdamW -r 2e-4 --warmup 1000 --schedule cosine --cos-max "$EPOCHS" --cos-min-lr 2e-5 -F 1 \
  > /heocr/out/keep/segtrain.log 2>&1
rc=$?
set -e
stamp "segtrain exit $rc"
cd /heocr
stamp "selection: every kept checkpoint -> safetensors -> ketos segtest on val.lst; pick max baseline recall, then F1"
mkdir -p work/sel out/keep/selection
for CK in work/ckpt/hwseg/checkpoint_*.ckpt; do
  n=$(basename "$CK" .ckpt)
  /heocr/kv/bin/python -c "import sys;from kraken.models.convert import convert_models;convert_models([sys.argv[1]],sys.argv[2],weights_format='safetensors')" "$CK" "work/sel/$n.safetensors" || continue
  (cd work/data && /heocr/kv/bin/ketos -d cuda:0 --workers "$WORKERS" segtest -m "/heocr/work/sel/$n.safetensors" -f page -e val.lst) > "out/keep/selection/$n.txt" 2>&1 || true
done
BEST=$(python3 - <<'PY'
import glob, re
rows = []
for f in glob.glob("out/keep/selection/*.txt"):
    m = re.search(r"Overall\s*\S\s*([0-9.]+)\s*\S\s*([0-9.]+)\s*\S\s*([0-9.]+)", open(f, errors="replace").read())
    if m:
        p, r, f1 = map(float, m.groups()); rows.append((r, f1, p, f))
rows.sort(reverse=True)
with open("out/keep/selection/RANKING.tsv", "w") as o:
    o.write("recall\tf1\tprecision\tcheckpoint\n" + "".join(f"{r}\t{f1}\t{p}\t{f}\n" for r, f1, p, f in rows))
print("work/sel/" + rows[0][3].split("/")[-1][:-4] + ".safetensors" if rows else "")
PY
)
if [ -z "$BEST" ]; then
  stamp "no segtest result parsed: falling back to kraken's best (mean IU) weights"
  BEST=$(ls work/ckpt/hwseg/best_*.safetensors 2>/dev/null | head -1 || true)
fi
head -4 out/keep/selection/RANKING.tsv | tee -a $LOG
mkdir -p out/keep/model && cp "$BEST" out/keep/model/hw-segmenter-v1.safetensors
basename "$BEST" > out/keep/model/best-name.txt
(cd out/keep/model && sha256sum hw-segmenter-v1.safetensors > SHA256SUMS) ; cat out/keep/model/SHA256SUMS | tee -a $LOG
grep -h "val_metric\|Epoch" out/keep/segtrain.log | tail -5 >> $LOG || true
stamp "segtest on the held-out validation slice (all, then per source)"
cd work/data
for lst in val.lst val-*.lst; do
  [ -s "$lst" ] || continue
  /heocr/kv/bin/ketos -d cuda:0 --workers "$WORKERS" segtest -m /heocr/out/keep/model/hw-segmenter-v1.safetensors -f page -e "$lst" \
     > "/heocr/out/keep/segtest-${lst%.lst}.txt" 2>&1 || echo "segtest $lst failed" | tee -a $LOG
done
cd /heocr
stamp "done"
