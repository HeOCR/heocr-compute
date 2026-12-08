"""Bind rendered page candidates to their CLEAN input, receipt and keep ledger."""
from __future__ import annotations

import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil

from data import ID, ORIGINS, digest, read_rows


class VisibleLines(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.buffer = []
        self.lines = []
        self.cell = None
        self.cell_number = 0

    def flush(self):
        for line in "".join(self.buffer).splitlines():
            if line.strip():
                record = {"id": str(len(self.lines) + 1), "text": line.strip()}
                if self.cell is not None:
                    record["cell"] = self.cell
                self.lines.append(record)
        self.buffer.clear()

    def handle_starttag(self, tag, attrs):
        if tag in {"table", "tr", "th", "td", "br"}:
            self.flush()
        else:
            raise ValueError(f"unexpected transcription tag: {tag}")
        if tag in {"th", "td"}:
            self.cell_number += 1
            self.cell = f"cell-{self.cell_number}"

    def handle_endtag(self, tag):
        self.flush()
        if tag in {"td", "th"}:
            self.cell = None

    def handle_data(self, data):
        self.buffer.append(data)


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def collect_renders(manifests, output):
    output.mkdir(parents=True, exist_ok=False)
    seen = set()
    with (output / "pages.jsonl").open("x", encoding="utf-8") as pages, (
        output / "units.jsonl"
    ).open("x", encoding="utf-8") as units:
        for path in manifests:
            for row in read_rows(path):
                page_id, name = row["id"], row["image"]
                if (not ID.fullmatch(page_id) or page_id in seen or row["split"] != "train"
                        or row["origin"] not in ORIGINS - {"born-digital", "private-train"}
                        or Path(name).name != name or not name.endswith(".png")):
                    raise ValueError("invalid rendered TRAIN candidate")
                image = path.parent / name
                if image.is_symlink() or digest(image) != row["image_sha256"]:
                    raise ValueError(f"{page_id}: changed or symlinked candidate image")
                parser = VisibleLines()
                parser.feed(row["target"])
                parser.close()
                parser.flush()
                if not parser.lines:
                    raise ValueError(f"{page_id}: empty transcription")
                source = {"origin": row["origin"], "licence": row["licence"], **(row.get("source") or {})}
                if not any(key in source for key in ("source_id", "source_pdf_sha256", "leaf_1based")):
                    source.update(source_pdf_sha256=row.get("pdf_sha256"), leaf_1based=1)
                file_sha, scan_id = source.get("source_pdf_sha256"), source.get("source_id")
                leaf = source.get("leaf_1based")
                if (type(leaf) is not int or leaf < 1 or not (
                    (isinstance(file_sha, str) and re.fullmatch(r"[0-9a-f]{64}", file_sha))
                    or (isinstance(scan_id, str) and scan_id.strip())
                )):
                    raise ValueError(f"{page_id}: missing physical source identity or leaf")
                staged = f"{page_id}.png"
                shutil.copyfile(image, output / staged)
                write_row(pages, {**row, "image": staged})
                write_row(units, {"id": page_id, "source": source, "pins": {"image_sha256": row["image_sha256"]},
                                  "lines": parser.lines})
                seen.add(page_id)
    if not seen:
        raise ValueError("empty rendered page roster")
    # Bind the candidate manifest to the exact line input before delivering it to CLEAN.
    pins = {name: digest(output / name) for name in ("pages.jsonl", "units.jsonl")}
    (output / "candidate-pins.json").write_text(json.dumps(pins, sort_keys=True) + "\n", encoding="utf-8")
    return {"candidates": len(seen), **pins}


def apply_keep(candidates, result, output):
    receipt_path, keep_path = result / "clean.json", result / "keep.jsonl"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    pages_path, units_path = candidates / "pages.jsonl", candidates / "units.jsonl"
    pins = json.loads((candidates / "candidate-pins.json").read_text(encoding="utf-8"))
    if (receipt["schema"] != "heocr.clean.exact_clean.v1" or receipt["split"] != "train"
            or receipt["mode"] != "lines" or receipt["units_sha256"] != digest(units_path)
            or receipt["units_sha256"] != pins["units.jsonl"] or digest(pages_path) != pins["pages.jsonl"]
            or receipt["ordered_ledgers"]["keep"] != digest(keep_path)):
        raise ValueError("CLEAN receipt does not bind this candidate roster and keep ledger")
    pages = list(read_rows(pages_path))
    units = list(read_rows(units_path))
    kept = list(read_rows(keep_path))
    if (len(pages) != len(units) or len({row["id"] for row in pages}) != len(pages)
            or len(pages) != receipt["units"] or len(kept) != receipt["retained"]
            or len(pages) != receipt["retained"] + receipt["dropped"] or not kept
            or not 0 <= receipt["tagged"] <= len(kept)
            or receipt["verdict"] != ("HOLD" if receipt["dropped"] else "TRAIN CLEAN")):
        raise ValueError("CLEAN receipt counts disagree with the roster")
    chosen = []
    previous = 0
    for item in kept:
        ordinal = item["ordinal"]
        if type(ordinal) is not int or not previous < ordinal <= len(pages):
            raise ValueError("CLEAN keep ordinals are duplicate, out of order or out of range")
        row, unit = pages[ordinal - 1], units[ordinal - 1]
        if (item["id"] != row["id"] or item["id"] != unit["id"]
                or item["image_sha256"] != row["image_sha256"] or item["image_sha256"] != unit["pins"]["image_sha256"]):
            raise ValueError("CLEAN keep row differs from the submitted page identity")
        chosen.append(row)
        previous = ordinal
    if output.parent.resolve() != candidates.resolve():
        raise ValueError("write the kept manifest beside its page images")
    with output.open("x", encoding="utf-8") as stream:
        for row in chosen:
            write_row(stream, row)
    return {"manifest_sha256": digest(output), "clean_sha256": digest(receipt_path),
            **{key: receipt[key] for key in ("retained", "dropped", "tagged")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    collect_parser = modes.add_parser("collect-renders")
    collect_parser.add_argument("output", type=Path)
    collect_parser.add_argument("manifests", nargs="+", type=Path)
    apply_parser = modes.add_parser("apply-keep")
    apply_parser.add_argument("candidates", type=Path)
    apply_parser.add_argument("result", type=Path)
    apply_parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "collect-renders":
        print(json.dumps(collect_renders(args.manifests, args.output), sort_keys=True))
    else:
        print(json.dumps(apply_keep(args.candidates, args.result, args.output), sort_keys=True))
