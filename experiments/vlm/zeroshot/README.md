# Zero-shot pick: one base model per GPU pod

- `job.sh` (on the pod): installs vLLM, runs `infer.py` over `in/list.txt`, records GPU memory each second; raw answers and timing come back.
- `infer.py`: greedy decoding, seed 0, one image per request, at most 2048×2048 pixels fed; the prompt texts are fixed in the file and
  each run records its prompt's sha256 in `meta.json` (`generic`: our JSON blocks prompt; `dots_layout`: dots.ocr's own layout prompt).
- `torecord.py` (local): raw answer → one `heocr_document.v1` record per image when the answer parses (code fences removed, bare quotes
  inside strings escaped), and each answer's repair level (0 = parsed as sent, 1 = fences removed, 2 = quotes escaped) goes to `parse_levels.jsonl`; the pass counts levels 0 and 1 (see the gate), levels 0 only and ≤ 2 are reported beside it; no record means an invalid page, which the scorer counts as empty text. No other repair of the text.

Run (the run folder must sit under an open root; see the gate for which pages may go):

```sh
python3 -m heocr_compute.remote run --profile gpu --manifest <run>/manifest.json \
  --cmd 'MODEL=Qwen/Qwen3-VL-2B-Instruct REV=<commit> PROMPT=generic bash in/job.sh' --hours 2 --run-cap 4 --yes
```
