"""All examples in this file are invented. No external OCR or model files."""

from hashlib import sha256
from importlib.util import find_spec
import json
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from pathlib import Path
import sys
import unittest

HARNESS = Path(__file__).resolve().parents[1] / "experiments/tableformer"
sys.path.insert(0, str(HARNESS))
try:
    from dense import sample, sheet, targets, upright
    from targets import otsl
    from train import load_manifest
finally:
    sys.path.remove(str(HARNESS))


def example(rows=2, cols=4):
    return {"schema": "heocr_table.v1", "direction": "ltr", "rows": rows, "cols": cols,
            "cells": [{"r": r, "c": c, "text": str(100 + c), "rowspan": 1, "colspan": 1}
                      for r in range(rows) for c in range(cols)]}


class DenseTargets(unittest.TestCase):
    def test_dense_manifest_needs_explicit_transfer_approval(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, clean = root / "train.json", root / "clean.json"
            manifest.write_text(json.dumps({"schema": "heocr.tableformer_train.v1", "split": "train",
                                            "examples": []}))
            pin = sha256(manifest.read_bytes()).hexdigest()
            clean.write_text(json.dumps({"verdict": "TRAIN CLEAN", "split": "train",
                                         "files": {manifest.name: {"sha256": pin}}}))
            args = SimpleNamespace(root=root, manifest=manifest, manifest_sha256=pin, clean=clean,
                                   clean_sha256=sha256(clean.read_bytes()).hexdigest(), recipe="dense")
            with self.assertRaisesRegex(ValueError, "transfer approval"):
                load_manifest(args)

    def test_clip_complete_rows_only_and_keep_full_sequences_terminal(self):
        gold = example()
        self.assertEqual(targets(gold), (otsl(gold), True))
        self.assertEqual(targets(gold, 9), (otsl(gold)[:5], False))
        self.assertEqual(targets(gold, 10), (otsl(gold), False))
        with self.assertRaises(ValueError):
            targets(gold, 4)

    def test_partial_targets_still_validate_the_whole_grid(self):
        gold = example(220, 8)
        tags, terminal = targets(gold)
        self.assertFalse(terminal)
        self.assertEqual(len(tags), 1024 // 9 * 9)
        self.assertEqual(tags[-1], "nl")
        gold["cells"][-1]["mask"] = True
        with self.assertRaises(ValueError):
            targets(gold)


@unittest.skipUnless(find_spec("cv2") and find_spec("numpy"), "optional image dependencies")
class DenseImages(unittest.TestCase):
    def test_sideways_capture_uses_registered_top_left_and_axes(self):
        import cv2
        import numpy as np

        matrix = [[0, -1, 100], [1, 0, 0], [0, 0, 1]]
        quad = [[100, 0], [100, 200], [0, 200], [0, 0]]
        upright(quad, matrix, 200, 100)
        for bad in (quad[1:] + quad[:1], quad[::-1]):
            with self.assertRaisesRegex(ValueError, "not upright"):
                upright(bad, matrix, 100, 200)
        with self.assertRaises(ValueError):
            upright(quad, np.zeros((3, 3)), 200, 100)
        image = np.full((201, 101), 255, np.uint8)
        image[5:30, 70:95] = 0
        raw = cv2.imencode(".png", image)[1].tobytes()
        item = {"dense_kind": "capture", "quad_px": quad, "print_to_image": matrix}
        data, tags, terminal = sample(raw, item, example(), 7)
        crop = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(crop.shape, (100, 200))
        self.assertLess(crop[15, 15], 20)
        self.assertTrue(terminal)
        self.assertEqual(tags, otsl(example()))
        with self.assertRaisesRegex(ValueError, "dense_kind"):
            sample(raw, {}, example(), 7)

    def test_synthetic_scan_is_seeded_and_does_not_change_labels(self):
        import cv2
        import numpy as np

        raw = cv2.imencode(".png", np.full((80, 180), 230, np.uint8))[1].tobytes()
        x = sample(raw, {"dense_kind": "synthetic"}, example(), 3)
        self.assertEqual(x, sample(raw, {"dense_kind": "synthetic"}, example(), 3))
        self.assertNotEqual(x[0], sample(raw, {"dense_kind": "synthetic"}, example(), 4)[0])
        self.assertEqual(x[1:], (otsl(example()), True))

    def test_generated_sheet_is_dense_and_within_budget(self):
        b, tags, terminal = sheet(42)
        self.assertTrue(b and terminal)
        self.assertEqual((b, tags, terminal), sheet(42))
        self.assertGreaterEqual(tags.count("nl"), 18)
        self.assertGreaterEqual(tags.index("nl"), 6)
        self.assertLessEqual(len(tags) + 1, 1024)
