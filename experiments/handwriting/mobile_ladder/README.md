# Mobile handwriting compression ladder

This is a local DEV selection tool for a commercial-use Hebrew line reader. It tests
whether a serialized, dense model at most 8,000,000 bytes loses strictly less than
four percentage points of micro character error relative to the commercial FP32
reader. Comparisons use integer edit counts before rounding. KEEP is a selection
decision. No benchmark result, performance claim or model release follows from it.

## Inputs

- Use the Apache-2.0 commercial v1.2 reader and its matching FP32 and dynamic
  INT8 exports. The [mobile v1.0](https://huggingface.co/HeOCR/heocr-reader-handwriting-mobile/tree/34df66cec5b8680cd4007e9de18044e84a60ab99)
  checkpoint used for width reduction is the existing commercial student.
  The mobile graph and commercial reader have different weights. Compare each
  quantization with its own FP32 source before comparing sizes across models.
- The architecture module is the MIT HTR-VT implementation. The builder verifies
  its SHA-256 before import and uses weights-only checkpoint loading. The 20-line
  calibration manifest selects admitted generated TRAIN crops based on licensed
  glyphs (CC BY 4.0) and public-domain or CC0 text. It pins every crop and all
  three input tensors per crop. No DEV image is used for fitting or calibration.
- Use a separate frozen real, commercial-use DEV directory. Its independently
  supplied receipt SHA-256 binds the image and label manifests, counts and
  grouping. The role must be `DEV selection only`. This tool has no download,
  scoring service or publication step. Keep inputs, outputs and paths private.
- Use Python 3.12, PyTorch 2.12.0, ONNX 1.23.2, ONNX Runtime 1.32.0 CPU,
  NumPy 2.5.5, Pillow 12.0.0 and RapidFuzz 3.13.0. Put the HeOCR source tree
  at `e00445ebffce8e052713bff306d4976038301be5` on PYTHONPATH.
  The reader, bidi adapter, alphabet and priors are checked by digest.

## Build

Run from this directory with absolute paths to the supplied files. Use an empty
output directory for each run.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python build.py --source "$HTR_VT" --weights "$MOBILE_CHECKPOINT" \
  --train "$TRAIN_MANIFEST" --out "$OUT" parent early late regular delayed
```

The builder first exports the unmodified mobile FP32 parent. It then estimates
channel second moments on the 60 TRAIN tensors. It ranks hidden channels by
activation energy times squared outgoing weight norm. A ridge fit predicts
dropped channels from retained channels and folds their contribution into the
next layer. This changes dense operator shapes. It needs no gradient steps or
additional distillation.

| Arm | Hidden channels in visual blocks 4–5 | FFN width in each of four sequence layers | Horizontal pool factors in blocks 1–3 |
| --- | ---: | ---: | --- |
| parent | 320 | 768 | 2, 2, 1 |
| early | 208 | 768 | 2, 2, 1 |
| late | 320 | 224 | 2, 2, 1 |
| regular | 256 | 512 | 2, 2, 1 |
| delayed | 256 | 512 | 2, 1, 2 |

The last pair shares the same FP32 weights. Moving the second horizontal pool
preserves more early detail and leaves the final CTC stride at four. Each graph
uses the same TRAIN calibration protocol, so activation ranges may differ.
Quantization uses signed per-channel INT8 convolution weights, static signed
activations, and dynamic MatMul activations with per-channel INT8 weights.
Conversion targets ARM with fixed, basic ORT optimization. Check both serialized
sizes. ORT metadata ordering can change the file digest across builds. Preserve
the exact selected graph and its required-operator configuration.

## Select and diagnose

```sh
python select_dev.py --dev "$DEV" --pin "$DEV_PIN" --assets "$ASSETS" \
  --float "$SERVER_FLOAT" "$SERVER_INT8" "$MOBILE_ORT" "$SMALL_ORT"
python select_dev.py --dev "$DEV" --pin "$DEV_PIN" --assets "$ASSETS" \
  --float "$OUT/parent-float.onnx" "$MOBILE_ONNX" "$MOBILE_ORT"
python select_dev.py --dev "$DEV" --pin "$DEV_PIN" --assets "$ASSETS" \
  --float "$SERVER_FLOAT" "$OUT/early.basic.ort" "$OUT/late.basic.ort"
python select_dev.py --dev "$DEV" --pin "$DEV_PIN" --assets "$ASSETS" \
  --float "$SERVER_FLOAT" "$OUT/regular.basic.ort" "$OUT/delayed.basic.ort"
python saturation.py --dev "$DEV" --pin "$DEV_PIN" \
  "$SERVER_INT8" "$MOBILE_ONNX" "$OUT/regular.onnx"
```

Every arm reads identical decoded line crops with the same 64-pixel bilinear
resize, ink polarity, 1.0/0.9/1.1 scale order, 2,048-pixel cap, confidence
selection, CTC beam (12, top 8), priors and logical-order conversion. Normalize
to NFC and collapse whitespace. Empty text incurs all reference deletions.
An exception aborts the comparison. The selection script emits graph pins,
sizes and threshold decisions only. The server FP32 run is the primary gate.
The mobile FP32 comparison isolates quantization.

The saturation diagnostic probes all explicit static and dynamic activation
quantizers at nominal scale with graph optimization disabled. It tests if
rounding would fall outside the integer range. It excludes representable
endpoints and reports a warning above one clipped value in a thousand at any
tap. This is a diagnostic heuristic and does not change the selection gate.

This comparison bypasses document routing. In the app, mobile and desktop share
the line preprocessing and decoder. Mobile handwriting is opt-in and uses a
bundled student. The optional handwriting-first route also requires an engine
supporting that setting and the default Hebrew preset. Verify the app separately.
