"""Validate whole-page TRAIN records and pre-tokenise their assistant targets."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
MODEL_PINS = {
    "qwen": (MODEL, REVISION, "<|im_end|>"),
    "granite": ("ibm-granite/granite-docling-v2-2b", "1188de9c73d1944d15bbd03ea8691fffe9d1ac09", "<|end_of_text|>"),
}
ORIGINS = frozenset({"hdocsyngen-invented", "synthgen", "htext-render", "born-digital", "private-train"})
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
PROMPT = ("Transcribe every visible word in this Hebrew document page in logical reading order. "
          "Keep the original spelling, punctuation, numbers and script. Use paragraphs for text and HTML "
          "tables in their original position, with cells from the start of each row and row/column spans. "
          "Return only the transcription. If you cannot read the full page, return <incomplete/>.")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def prepare(manifest, output, base, maximum, backend="qwen"):
    from tokenizers import Tokenizer

    model, revision, eos_token = MODEL_PINS[backend]
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    eos = tokenizer.token_to_id(eos_token)
    if eos is None:
        raise ValueError(f"missing the {backend} assistant end token")
    output.mkdir(parents=True, exist_ok=False)
    (output / "pages").mkdir()
    ids, images, counts = set(), set(), {}
    with (output / "train.jsonl").open("x", encoding="utf-8") as stream:
        for row in read_rows(manifest):
            page_id, origin, target = row["id"], row["origin"], row["target"]
            if not ID.fullmatch(page_id) or page_id in ids or row["split"] != "train" or origin not in ORIGINS:
                raise ValueError("invalid or repeated TRAIN page identity")
            if not isinstance(target, str) or not target.strip() or "<incomplete/>" in target:
                raise ValueError(f"{page_id}: empty or incomplete transcription")
            if not isinstance(row.get("licence"), str) or not row["licence"].strip():
                raise ValueError(f"{page_id}: missing training rights provenance")
            image_path = Path(row["image"])
            if not ID.fullmatch(image_path.name) or image_path != Path(image_path.name) or image_path.suffix != ".png":
                raise ValueError(f"{page_id}: expected a sibling PNG filename")
            source = manifest.parent / image_path
            if source.is_symlink() or not source.is_file():
                raise ValueError(f"{page_id}: expected a regular source image")
            image_sha = digest(source)
            if image_sha != row["image_sha256"] or image_sha in images:
                raise ValueError(f"{page_id}: image mismatch or duplicate image")
            token_ids = tokenizer.encode(target, add_special_tokens=False).ids
            if (not token_ids or len(token_ids) + 1 > maximum or eos in token_ids
                    or tokenizer.decode(token_ids, skip_special_tokens=False) != target):
                raise ValueError(f"{page_id}: unsafe or oversized target")
            ids.add(page_id)
            images.add(image_sha)
            counts[origin] = counts.get(origin, 0) + 1
            dest = Path("pages") / f"{page_id}.png"
            shutil.copyfile(source, output / dest)
            record = {"id": page_id, "origin": origin, "image": dest.as_posix(), "image_sha256": image_sha,
                      "target_ids": [*token_ids, eos]}
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")
    if not ids:
        raise ValueError("empty TRAIN roster")
    meta = {"schema": "heocr.vlm.train.v1", "model": model, "revision": revision, "counts": counts,
            "manifest_sha256": digest(manifest), "tokenizer_sha256": digest(base / "tokenizer.json"),
            "train_sha256": digest(output / "train.jsonl"), "max_target_tokens": maximum}
    (output / "dataset.json").write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8")
    return meta


def bundle(output, archive):
    with tarfile.open(archive, mode="x") as tar:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                info = tar.gettarinfo(str(path), arcname=path.relative_to(output).as_posix())
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ""
                info.mode = 0o644
                with path.open("rb") as stream:
                    tar.addfile(info, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--backend", choices=MODEL_PINS, default="qwen")
    parser.add_argument("--max-target-tokens", type=int, default=4096)
    args = parser.parse_args()
    meta = prepare(args.manifest, args.output, args.base, args.max_target_tokens, args.backend)
    bundle(args.output, args.archive)
    print(json.dumps({"counts": meta["counts"], "bytes": args.archive.stat().st_size,
                      "sha256": digest(args.archive)}, sort_keys=True))


if __name__ == "__main__":
    main()
