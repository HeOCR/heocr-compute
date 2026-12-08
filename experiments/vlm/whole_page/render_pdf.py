"""Rasterise approved born-digital TRAIN pages with reviewed page transcriptions."""
from __future__ import annotations

import argparse
from collections import Counter
import html
import json
from pathlib import Path
import re
import unicodedata

import pymupdf

from data import ID, digest, read_rows

TAGS = re.compile(r"</?(?:table|tr|td|th|br)\b[^>]*>", re.IGNORECASE)


def visible_characters(text):
    normalized = unicodedata.normalize("NFKC", text)
    return Counter(c for c in normalized if not c.isspace() and unicodedata.category(c) != "Cf")


def render(manifest, output, dpi):
    output.mkdir(parents=True, exist_ok=False)
    seen = set()
    with (output / "pages.jsonl").open("x", encoding="utf-8") as stream:
        for row in read_rows(manifest):
            page_id, source_name, index = row["id"], row["pdf"], row["page"]
            if (not ID.fullmatch(page_id) or page_id in seen or row["split"] != "train"
                    or not ID.fullmatch(source_name) or not source_name.endswith(".pdf")
                    or type(index) is not int or index < 0):
                raise ValueError("invalid approved TRAIN PDF page identity")
            if not all(isinstance(row.get(key), str) and row[key].strip()
                       for key in ("edition", "licence", "source_url", "target", "target_provenance")):
                raise ValueError(f"{page_id}: incomplete source or transcription provenance")
            source = manifest.parent / source_name
            if source.is_symlink() or not source.is_file() or digest(source) != row["pdf_sha256"]:
                raise ValueError(f"{page_id}: PDF bytes do not match the manifest")
            image = output / f"{page_id}.png"
            with pymupdf.open(source) as pdf:
                if pdf.needs_pass or index >= len(pdf):
                    raise ValueError(f"{page_id}: unreadable or missing PDF page")
                page = pdf[index]
                text = page.get_text()
                reference = html.unescape(TAGS.sub("", row["target"]))
                if not text.strip() or visible_characters(text) != visible_characters(reference):
                    raise ValueError(f"{page_id}: target and text layer differ in visible characters")
                page.get_pixmap(dpi=dpi, alpha=False).save(image)
            record = {**row, "origin": "born-digital", "image": image.name, "image_sha256": digest(image)}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            seen.add(page_id)
    if not seen:
        raise ValueError("empty approved TRAIN PDF roster")
    return len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dpi", type=int, choices=(144, 160, 180, 200), default=160)
    args = parser.parse_args()
    print(f"Rendered {render(args.manifest, args.output, args.dpi)} TRAIN pages")
