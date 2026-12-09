#!/bin/bash
# Worked example: run heocr over a list of our own captures on a many-core CPU pod. The pod runs this in /heocr; inputs are in /heocr/in.
# list.txt names the files (relative to /heocr/in). Output goes to /heocr/out (JSON per capture + a log): only logs and scores come back.
set -uo pipefail
cd /heocr
HEOCR_SPEC="${HEOCR_SPEC:-heocr}"                  # e.g. heocr==0.3.1, or a wheel staged under the input folder
MODEL="${MODEL:-heocr_modern_measured}"             # heocr --download-model NAME
mkdir -p out/json
export DEBIAN_FRONTEND=noninteractive
{ apt-get update -qq && apt-get install -y -qq tesseract-ocr tesseract-ocr-heb tesseract-ocr-eng poppler-utils python3-venv python3-pip; } > out/setup.log 2>&1
python3 -m venv /heocr/venv >> out/setup.log 2>&1
/heocr/venv/bin/pip install -q "$HEOCR_SPEC" >> out/setup.log 2>&1
/heocr/venv/bin/heocr --download-model "$MODEL" >> out/setup.log 2>&1
export OMP_THREAD_LIMIT=1                            # one Tesseract thread per process; the parallelism is across files
N="${CORES:-$(getconf _NPROCESSORS_ONLN)}"   # pass CORES=<vCPUs> in --cmd if the pod reports fewer than it has
echo "start $(date -u +%FT%TZ) cores=$N nproc=$(nproc) online=$(getconf _NPROCESSORS_ONLN) files=$(wc -l < in/list.txt) heocr=$(/heocr/venv/bin/heocr --version 2>&1)" > out/run.log
cat in/list.txt | xargs -P "$N" -I{} sh -c 'f="in/{}"; b=$(basename "$f"); /heocr/venv/bin/heocr "$f" -f json -o "out/json/${b}.json" -q 2> "out/json/${b}.err" || echo "failed $b" >> out/failed.txt'
echo "end $(date -u +%FT%TZ) done=$(ls out/json/*.json 2>/dev/null | wc -l) failed=$(wc -l < out/failed.txt 2>/dev/null || echo 0)" >> out/run.log
rm -f out/json/*.err 2>/dev/null; true
# With --r2-archive-credentials only /heocr/out/output.tar comes back: PACK=1 puts everything above into it, under run/.
if [ "${PACK:-0}" = 1 ]; then
  rm -rf pack && mkdir -p pack/run && mv out/* pack/run/ && tar cf out/output.tar -C pack run
fi
