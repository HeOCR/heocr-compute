"""Offline pairing checks and integer decision gate."""
import hashlib
import json
from pathlib import Path
import unicodedata


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path, pin):
    if digest(path) != pin:
        raise ValueError("Input differs from pinned bytes")
    return path


def normal(s):
    return " ".join(unicodedata.normalize("NFC", s).split())


def paired_paths(root, pin):
    record = json.loads(checked(root / "DEV-PINS.json", pin).read_bytes())
    if record["role"] != "DEV selection only":
        raise ValueError("Requires a frozen real DEV panel")

    def rows(name, key):
        path = checked(root / name, record[key])
        data = [json.loads(s) for s in path.read_bytes().splitlines()]
        index = {r["id"]: r for r in data}
        if len(index) != len(data) or len(data) != record["crops"]:
            raise ValueError("Incomplete or duplicated DEV panel")
        return index

    images = rows("dev-images.jsonl", "image_manifest_sha256")
    refs = rows("dev-labels.jsonl", "labels_sha256")
    if images.keys() != refs.keys() or len({r["cluster"] for r in refs.values()}) != record["clusters"]:
        raise ValueError("Unpaired DEV inputs")
    for key, r in images.items():
        path = (root / r["file"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Image outside the pinned panel")
        yield checked(path, r["sha256"]), normal(refs[key]["text"])


def choose(size, errors, baseline, characters):
    if min(errors, baseline) < 0 or size <= 0 or characters <= 0:
        raise ValueError("Invalid graph size, edit count or reference length")
    return "KEEP" if size <= 8_000_000 and 100 * (errors - baseline) < 4 * characters else "KILL"
