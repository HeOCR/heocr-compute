"""Render pages from the released htext Tanakh v1.1 text and exact verse index."""
from __future__ import annotations

import argparse
import gzip
from itertools import groupby
import json
from pathlib import Path
import random

import pymupdf
from hdocsyngen import tree
from hdocsyngen.producers import lo_convert, lo_version
from hdocsyngen.writers.docx import write

from data import digest
from render_synthetic import hebrew_counts, serialize

TEXT_PIN = "0291d17d4594bc0a41b5304eb3655add4a2ebb03ab92f90fe9e4d773883d8c7b"
INDEX_PIN = "5f8ae45dfa8eb7816f550c6964eca6997a17693621241786d2439c9091580937"
RELEASE = "https://doi.org/10.5281/zenodo.24398530"
TITLE = "קטע לקריאה"


def verse_groups(text_path, index_path):
    from hashlib import sha256

    if digest(text_path) != TEXT_PIN or digest(index_path) != INDEX_PIN:
        raise ValueError("the native text and index must match the released htext Tanakh v1.1 files")
    with text_path.open(encoding="utf-8") as text, gzip.open(index_path, "rt", encoding="utf-8") as index:
        for line, raw in zip(text, index, strict=True):
            row = json.loads(raw)
            line = line.rstrip("\n")
            if sha256(line.encode()).hexdigest() != row["sha256"]:
                raise ValueError("htext line does not match its indexed digest")
            yield row["ref"], line


def batches(groups, size):
    for _, chapter in groupby(groups, key=lambda row: row[0].rsplit(".", 1)[0]):
        verses = [(ref, " ".join(text for _, text in parts)) for ref, parts in groupby(chapter, key=lambda r: r[0])]
        for offset in range(0, len(verses) - size + 1, size):
            yield verses[offset:offset + size]


def render(text_path, index_path, output, count, seed):
    pool = list(batches(verse_groups(text_path, index_path), 22))
    if not 1 <= count <= len(pool):
        raise ValueError("requested sample exceeds the eligible chapter batches")
    chosen = random.Random(seed).sample(pool, count)
    output.mkdir(parents=True, exist_ok=False)
    scratch = output / "producer"
    scratch.mkdir()
    version = lo_version()
    with (output / "pages.jsonl").open("x", encoding="utf-8") as manifest:
        for pos, batch in enumerate(chosen):
            page_id = f"htext-tanakh-{seed}-{pos:04d}"
            paragraphs = [tree.Heading("h", 1, [tree.Run(TITLE)])]
            paragraphs.extend(tree.Paragraph(f"p{i}", [tree.Run(line)]) for i, (_, line) in enumerate(batch))
            meta = tree.Meta("htext-prose", "single-column", seed + pos, font="Noto Sans Hebrew", font_size_pt=11.0)
            doc = tree.Document(page_id, meta, paragraphs)
            units = [{"id": p.id, "text": tree.text_of(p), "kind": "body"} for p in paragraphs]
            docx = scratch / f"{page_id}.docx"
            docx.write_bytes(write(doc, page_layout=True))
            receipt = lo_convert(docx.resolve(), scratch.resolve(), outputs=("pdf",))
            if receipt["version"] != version:
                raise ValueError("LibreOffice changed during rendering")
            pdf_info = receipt["outputs"]["pdf"]
            image = output / f"{page_id}.png"
            with pymupdf.open(scratch / pdf_info["path"]) as pdf:
                reference = "\n".join(unit["text"] for unit in units)
                if len(pdf) != 1 or hebrew_counts(pdf[0].get_text()) != hebrew_counts(reference):
                    raise ValueError(f"{page_id}: expected a verified one-page rendering")
                pdf[0].get_pixmap(dpi=160, alpha=False).save(image)
            row = {"id": page_id, "split": "train", "origin": "htext-render", "licence": "CC0-1.0",
                   "source": {"release": RELEASE, "text_sha256": TEXT_PIN, "index_sha256": INDEX_PIN,
                              "ref": [ref for ref, _ in batch]},
                   "image": image.name, "image_sha256": digest(image), "producer": version,
                   "pdf_sha256": pdf_info["sha256"], "target": serialize(doc, units)}
            manifest.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"rendered {pos + 1}/{count}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=95001)
    args = parser.parse_args()
    render(args.text, args.index, args.output, args.count, args.seed)
