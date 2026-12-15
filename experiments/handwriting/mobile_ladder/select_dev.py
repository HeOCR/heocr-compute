"""Paired local DEV selection. Emit selection flags only, never per-line output or error rates."""
import argparse
import json
from pathlib import Path

from PIL import Image
from rapidfuzz.distance import Levenshtein

from heocr.ocr import bidi, handwriting_reader as reader
from contract import checked, choose, digest, normal, paired_paths

READER = "695e8f3a99cd3edd2f23b1384fd857f51cf83fb1182e9cdf75c287da6005e32c"
BIDI = "c8a6355169dae25a986b0ec1a20cf38db9f88d19cac7afc521da7dc0cf282e8f"
ABC = "d00ffb524423761a8aebeccce8be07ecda30cedbfb198c4b89428ef2526f5668"
PRIORS = "5d68e8035eed29985d57ce0ee7a6382851083e25cd6a689ac648f0cfabd2e4cc"
FLOAT = "9b0381c5317c271f964311c5ff36d8a3b435f9202bcda1d3dfd438c85b3fb9a7"
MOBILE_FLOAT = "59ef51657be5ad367dd88783d5b85f3f6be291a1d39526d35d159135e8db8ed9"


def read_dev(root, pin):
    for path, ref in paired_paths(root, pin):
        with Image.open(path) as image:
            yield image.copy(), ref


def replay(graph, assets, lines):
    model = reader.HandwritingLineReader(
        graph, assets / "heocr_lines_handwriting.alphabet.json",
        assets / "heocr_lines_handwriting.priors.json.gz", alphabet_sha256=ABC, priors_sha256=PRIORS)
    errors = 0
    for image, ref in lines:
        text, _ = model.read(image)
        errors += Levenshtein.distance(ref, normal(text))
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--float", type=Path, required=True)
    p.add_argument("arms", nargs="+", type=Path)
    args = p.parse_args()
    checked(reader.__file__, READER)
    checked(bidi.__file__, BIDI)
    if digest(args.float) not in (FLOAT, MOBILE_FLOAT):
        raise ValueError("Expected the commercial reference or the matching mobile float export")
    lines = list(read_dev(args.dev, args.pin))
    chars = sum(len(ref) for _, ref in lines)
    baseline = replay(args.float, args.assets, lines)
    print("Paired reference ready", len(lines), flush=True)
    for graph in args.arms:
        pin = digest(graph)
        result = replay(graph, args.assets, lines)
        checked(graph, pin)
        size = graph.stat().st_size
        print(json.dumps(dict(graph=graph.name, bytes=size, sha256=pin,
                              under_four_pp=100 * (result - baseline) < 4 * chars,
                              signal=choose(size, result, baseline, chars))), flush=True)


if __name__ == "__main__":
    main()
