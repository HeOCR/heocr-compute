# Qwen3-VL whole-page Hebrew training

This recipe trains a LoRA adapter to transcribe a page in logical reading order. Targets put HTML tables, including merged cells, in the text flow. The vision tower is frozen. Training uses BF16 with one full page per microbatch. The token budget covers both the image tokens and the complete target. An over-budget page fails the run so it cannot silently become a partial training example.

The base is `Qwen/Qwen3-VL-2B-Instruct` at `89644892e4d85e24eaac8bacfd4f463576704203`. Its checkpoint card declares Apache-2.0. The [upstream code licence](https://github.com/QwenLM/Qwen3-VL/blob/96588727e44c78b25ba03ea03b8e12f7e64fd0da/LICENSE) contains the Apache-2.0 terms. Preserve upstream attribution when distributing an adapter or merged checkpoint.

## Build the inputs

- Use `render_synthetic.py` for a small invented batch from [hdocsyngen](https://github.com/HeOCR/hdocsyngen/tree/6d7a31d98a1e9242f76631a2497bd3ab2740f189) with headless LibreOffice, an installed Noto Sans Hebrew font, and PyMuPDF. It checks one rendered page per source tree and verifies the Hebrew letter inventory. Its targets come from the source reading sequence and table cells. This narrow check is suitable for the smoke batch.
- Use `render_layouts.py` for a larger invented batch with varied type, density, two-column bulletins, form tables, and protocols with notes. Install the hdocsyngen PDF, font and readback extras, Noto Sans Hebrew, David Libre, Fontconfig, and Poppler. The renderer produces a colour twin for each page, checks the full glyph inventory and reading order, and holds pages with overflow, substituted glyphs, or inconsistent geometry. A two-column candidate must put text in both columns. Use `--family` to sample a specific layout.
- Use `render_htext.py` to render excerpts of the [htext Tanakh v1.1 release](https://doi.org/10.5281/zenodo.24398530). It verifies both source files and each indexed line, keeps the verse IDs, and checks the rendered Hebrew letter inventory. Run `clean_roster.py collect-renders OUT MANIFEST [MANIFEST ...]` to bind the candidate page manifest to a `units.jsonl` for CLEAN. Pass the returned TRAIN directory to `clean_roster.py apply-keep CANDIDATES CLEAN_TRAIN_DIR CANDIDATES/keep-pages.jsonl`. This checks the receipt, candidate and keep hashes, counts, and kept page identities before writing the packer input. Keep the receipt and the reported manifest SHA-256 with the run record.
- For approved born-digital material, complete rights, reservation, same-edition and split checks before rasterising. `render_pdf.py` accepts a JSONL roster with `id`, `split`, sibling `pdf`, `pdf_sha256`, zero-based `page`, `edition`, `licence`, `source_url`, `target`, and `target_provenance`. Use a source-reviewed transcription and cell layout. PDF content stream order alone is insufficient for a reading-order target. The renderer checks the target against the text-layer character inventory. Operators still check the order, layout and completeness of page targets.
- `data.py` also accepts prepared synthetic and text-rendered PNGs. Each JSONL row carries `id`, `split: "train"`, `origin`, `licence`, sibling `image`, `image_sha256`, and `target`. The packer validates the roster and hashes, pre-tokenises the assistant targets against the pinned tokenizer, and writes a deterministic archive. It stops on duplicate images, unsafe targets or overlong targets. Retain the full source roster separately for the contamination and rights audit.
- Build a base tar containing the ten model files listed by `unpack.py` from the pinned checkpoint revision. Verify the original snapshot bytes before staging. Stage the base and the pre-tokenised TRAIN tar in the private TRAIN bucket with `stage_r2.py`. It reads each staged object back and checks byte size and SHA-256 before printing its pin. Use pod targets `base.tar` and `train.tar`.

## Run and collect

Stage only `job.sh`, `unpack.py`, `data.py`, and `train.py` in an approved runner root and create its SSH manifest. Save the two R2 input pins as a JSON array outside that root. Follow the [autonomous R2 archive guide](../../../docs/autonomous-r2-archive.md) for credentials and collection. A small synthetic-only smoke can use:

```sh
heocr-remote run --profile gpu --manifest "$RECIPE_MANIFEST" --root "$RECIPE_ROOT" \
  --cmd 'bash in/job.sh smoke --steps 12 --warmup 2' --hours 0.75 --run-cap 3 \
  --r2-train-pins "$INPUT_PINS" --r2-archive-credentials "$ARCHIVE_CREDENTIALS" --yes
```

Read the running pod log at 10 minutes. Collection returns the training log, exit status, hardware and measurements. Check `training.exit` and the returned `training.json` before accepting a run. Remove the `smoke` argument to save an adapter. Choose a step count and gradient accumulation window for the intended training roster. The recipe records time spent processing a page, running the model and updating the adapter. It records PyTorch peak allocated and reserved GPU memory. These measurements size future runs.

Use `infer.py` with a JSONL raster roster containing `id`, sibling `image`, and `image_sha256`. It emits one record per page with the transcription, status and elapsed time. It flags explicit incomplete responses, decoding limits, and read or inference errors. A separate reference-based coverage check is needed to detect omitted text after a normal end token.
