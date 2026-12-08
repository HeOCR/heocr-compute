"""Render varied whole pages and keep only pages that pass twin and order checks."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import random
import subprocess
import tempfile
import unicodedata

import pymupdf
from hdocsyngen import page_reference, pdfcheck, reading_sequence, tree
from hdocsyngen.producers import LO_PDF, SOFFICE, lo_version
from hdocsyngen.templates import ordered
from hdocsyngen.textpool import Sentence, TextPool
from hdocsyngen.writers.docx import write

from data import digest
from render_synthetic import SENTENCES, serialize

FONTS = ("Noto Sans Hebrew", "David Libre")
SCALES = (0.42, 0.49, 0.56, 0.65)
SUBJECTS = ("רשימת החומרים", "טבלת המעקב", "הקצאת החדרים", "הזמנת הציוד", "תכנית העבודה", "מדידת השטח",
            "בקשת התחזוקה", "הוראות האריזה", "בדיקת הבטיחות", "חלוקת התפקידים", "ספירת המלאי", "מסירת המפתחות",
            "הצבת השלטים", "תיקון התאורה", "תרשים הזרימה", "שמירת העותקים", "חידוש התיקייה", "הכנת התקציב")
FRAMES = (
    "בעניין {topic} נוספה הערה על חלוקת האחריות בין המשמרות ועל מועד הבדיקה הבאה.",
    "הטיפול בנושא {topic} יתחיל רק לאחר סיום הבדיקה והחזרת הציוד למחסן.",
    "את הפרטים על {topic} יש לרשום ליד מספר העמוד ולוודא שסכום הביניים תואם לטבלה.",
    "בישיבה נבדקה הסיבה לעיכוב בנושא {topic} והוחלט לבדוק את התוצאה פעם נוספת ביום הבא.",
    "אפשר לקרוא על {topic} בסוף הדוח לצד רשימת ההערות והסברים על אופן המדידה.",
    "השינויים בנושא {topic} מופיעים בגיליון המצורף לפי הסדר שבו בוצעו.",
    "לאחר בחינת ההערות על {topic} הוצע להגדיר תאריך נפרד לכל שלב בתהליך.",
    "הערך שנמדד עבור {topic} הועתק ליומן וחושב שוב לאחר שהתקבלה התוצאה המעודכנת.",
)


def font_registry():
    registry = {}
    for family in FONTS:
        listing = subprocess.check_output(["fc-list", family, "-f", "%{postscriptname}\t%{file}\n"], text=True)
        names, file_hashes = set(), set()
        for line in listing.splitlines():
            name, path = line.split("\t", 1)
            if name:
                names.add(name)
                file_hashes.add(digest(Path(path)))
        if not names:
            raise ValueError(f"no installed PostScript names for {family}")
        registry[family] = names, sorted(file_hashes)
    return registry


def render_batch(inputs, destination):
    with tempfile.TemporaryDirectory(dir=destination) as profile:
        command = [SOFFICE, f"-env:UserInstallation={Path(profile).resolve().as_uri()}", "--headless", "--norestore",
                   "--convert-to", LO_PDF, "--outdir", str(destination), *(str(path) for path in inputs)]
        subprocess.run(command, timeout=240, check=True, capture_output=True)
    if any(not (destination / path.with_suffix(".pdf").name).is_file() for path in inputs):
        raise ValueError("LibreOffice did not produce every requested PDF")


def with_font_names(glyphs, twin):
    """Resolve names PDFium omits on Type 3 glyphs using MuPDF's glyph positions."""
    by_character = defaultdict(list)
    with pymupdf.open(twin) as pdf:
        page = pdf[0]
        for block in page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]:
            for line in block.get("lines", ()):
                for span in line["spans"]:
                    for char in span["chars"]:
                        x, y = char["origin"]
                        by_character[char["c"]].append((x, page.rect.height - y, span["font"]))
    result = []
    for item in glyphs:
        glyph = item.glyph
        if not glyph.fontname and not glyph.text.isspace() and unicodedata.category(glyph.text) != "Cf":
            x, y = glyph.origin
            matches = {font for px, py, font in by_character[glyph.text] if abs(px - x) < 0.3 and abs(py - y) < 0.3}
            if len(matches) == 1:
                item = replace(item, glyph=replace(glyph, fontname=matches.pop()))
        result.append(item)
    return result


def check(doc, units, plain, twin, allowed):
    with pymupdf.open(plain) as pdf, pymupdf.open(twin) as colour:
        if len(pdf) != 1 or len(colour) != 1:
            return "overflow"
        page_size = pdf[0].rect.width, pdf[0].rect.height
    held = page_reference.held_by_gold_checks(pdfcheck.verify_pdf(doc, plain, twin, allowed))
    if held:
        return held
    glyphs = with_font_names(page_reference.attributed_glyphs(doc, twin), twin)
    furniture = {p.id for p in doc.furniture.header + doc.furniture.footer}
    if doc.meta.columns == 2:
        has_text = {(g.glyph.x0 + g.glyph.x1) / 2 > page_size[0] / 2 for g in glyphs
                    if g.owner is not None and g.owner not in furniture and g.glyph.text.isalpha()}
        if has_text != {True, False}:
            return "empty_column"
    report = page_reference.page_reference(
        units, glyphs, page_size=page_size, columns=doc.meta.columns,
        allowed_fonts=allowed, furniture=furniture, page_number="1",
    )
    return report["held"]


def column_break(doc):
    """Start the left column at the heading closest to half the bulletin's text."""
    if doc.meta.columns != 2:
        return None
    lengths = [len(tree.text_of(block)) for block in doc.body]
    halfway = sum(lengths) / 2
    options = [i for i, block in enumerate(doc.body) if i > 2 and isinstance(block, tree.Heading)]
    split = min(options or range(2, len(lengths)), key=lambda i: abs(sum(lengths[:i]) - halfway))
    return doc.body[split].id


def render(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output / "producer"
    source.mkdir()
    fonts = font_registry()
    phrases = [*SENTENCES, *(frame.format(topic=topic) for frame in FRAMES for topic in SUBJECTS)]
    pool = TextPool([Sentence("invented", sentence, len(sentence.split())) for sentence in phrases],
                    {"invented": ("CC0-1.0", "HeOCR-authored whole-page training text")})
    version = lo_version()
    counts, holds = Counter(), Counter()
    families = (args.family,) if args.family else ordered.FAMILIES
    with (output / "pages.jsonl").open("x", encoding="utf-8") as manifest, (
        output / "holds.jsonl"
    ).open("x", encoding="utf-8") as rejected:
        for offset in range(0, args.count, 24):
            documents, paths = [], []
            for index in range(offset, min(args.count, offset + 24)):
                seed = args.seed + index
                family = families[index % len(families)]
                rng = random.Random(f"layout-variant:{seed}")
                scale = rng.choice(SCALES)
                face = FONTS[0] if family == "statement" else rng.choice(FONTS)
                page_id = f"layout-{seed}"
                doc = ordered.build(page_id, seed, pool, scale=scale, family=family)
                doc.meta.font = face
                units = reading_sequence.sequence(doc, ordered.data_tables(doc))
                second_column = column_break(doc)
                for suffix, twin in (("", False), ("-twin", True)):
                    path = source / f"{page_id}{suffix}.docx"
                    path.write_bytes(write(doc, twin=twin, page_layout=True, second_column_at=second_column))
                    paths.append(path)
                documents.append((doc, units, family, face, scale, rng.choice((150, 160, 180))))
            render_batch(paths, source)
            if lo_version() != version:
                raise ValueError("LibreOffice changed during the render")
            for doc, units, family, face, scale, dpi in documents:
                page_id = doc.doc_id
                plain, twin = source / f"{page_id}.pdf", source / f"{page_id}-twin.pdf"
                held = check(doc, units, plain, twin, fonts[face][0])
                if held:
                    holds[held] += 1
                    rejected.write(json.dumps({"id": page_id, "family": family, "reason": held}) + "\n")
                    continue
                image = output / f"{page_id}.png"
                with pymupdf.open(plain) as pdf:
                    pdf[0].get_pixmap(dpi=dpi, alpha=False).save(image)
                row = {"id": page_id, "split": "train", "origin": "hdocsyngen-invented", "licence": "CC0-1.0",
                       "family": family, "font": face, "font_sha256s": fonts[face][1], "scale": scale, "dpi": dpi,
                       "image": image.name, "image_sha256": digest(image), "target": serialize(doc, units),
                       "generator_revision": args.generator_revision, "producer": version,
                       "pdf_sha256": digest(plain), "twin_sha256": digest(twin)}
                manifest.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                counts[family] += 1
            print(json.dumps({"attempted": min(args.count, offset + 24), "kept": dict(counts), "held": dict(holds)},
                             sort_keys=True), flush=True)
    if not counts:
        raise ValueError("all layout candidates were held")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--generator-revision", required=True)
    parser.add_argument("--family", choices=ordered.FAMILIES)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    render(args)
