"""Offline gate and pairing tests with invented metadata. No inference or model downloads."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


path = Path(__file__).resolve().parents[1] / "experiments/handwriting/mobile_ladder/contract.py"
spec = importlib.util.spec_from_file_location("ladder_contract", path)
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)


class MobileLadderTests(unittest.TestCase):
    def test_decimal_bytes_and_strict_percentage_points(self):
        self.assertEqual(contract.choose(8_000_000, 499, 100, 10_000), "KEEP")
        self.assertEqual(contract.choose(8_000_001, 50, 100, 10_000), "KILL")
        self.assertEqual(contract.choose(6_000_000, 500, 100, 10_000), "KILL")
        with self.assertRaises(ValueError):
            contract.choose(1, 0, 0, 0)

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        (self.root / "a").write_bytes(b"fixture")
        self.image = dict(id="a", file="a", sha256=contract.digest(self.root / "a"))
        self.label = dict(id="a", text="  a\nb  ", cluster="one")

    def panel(self, images, refs, role="DEV selection only"):
        def write(name, rows):
            file = self.root / name
            file.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return contract.digest(file)

        receipt = self.root / "DEV-PINS.json"
        receipt.write_text(json.dumps(dict(
            role=role, crops=len(images), clusters=1,
            image_manifest_sha256=write("dev-images.jsonl", images),
            labels_sha256=write("dev-labels.jsonl", refs))))
        return list(contract.paired_paths(self.root, contract.digest(receipt)))

    def test_pairing(self):
        self.assertEqual(self.panel([self.image], [self.label]), [(self.root.resolve() / "a", "a b")])
        with self.assertRaises(ValueError):
            self.panel([self.image], [self.label], "train")
        with self.assertRaises(ValueError):
            self.panel([self.image], [dict(self.label, id="b")])
        with self.assertRaises(ValueError):
            self.panel([self.image] * 2, [self.label] * 2)
        with self.assertRaises(ValueError):
            self.panel([dict(self.image, file="../a")], [self.label])
        (self.root / "a").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.panel([self.image], [self.label])
