"""Render invented hdocsyngen pages and serialize their source order and tables."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import unicodedata

import pymupdf
from hdocsyngen import reading_sequence, tree
from hdocsyngen.producers import lo_convert, lo_version
from hdocsyngen.templates import ordered
from hdocsyngen.textpool import Sentence, TextPool
from hdocsyngen.writers.docx import write

# Invented prose for the synthetic training smoke, released CC0.
SENTENCES = (
    "צוות התחזוקה סימן שלושה מדפים פנויים בארון הכלים והחזיר את הקופסאות למקומן.",
    "לאחר בדיקת המידות נרשמה הערה על המרחק בין החלון ובין מסגרת העץ.",
    "בשעה שנפתחה הסדנה הונחו מגשי הנייר לצד המעטפות והחותמות שעל השולחן.",
    "המדידה החוזרת הראתה שהחלק התחתון רחב במעט מן החלק העליון.",
    "במהלך השבוע הועברו גיליונות הסיכום לתיקייה והצוות מיין אותם לפי נושא.",
    "מחזיקי המפתחות ימתינו ליד דלת הכניסה עד שתושלם בדיקת התאורה בחדר.",
    "דף ההנחיות מפרט את סדר הפעולות לבדיקת מנורת הקריאה וקיפול המעמד.",
    "התרשים הקטן בתחתית העמוד מתאר את התנועה הנדרשת בזמן פתיחת המכסה.",
    "ביום הבא תיערך בדיקה נוספת כדי לוודא שכל החלקים ניתנים לשימוש חוזר.",
    "רשימת החומרים כוללת נייר עבה קרטון דק ושתי פיסות בד בצבע בהיר.",
    "ברגע שמד הטמפרטורה יתייצב אפשר להעביר את המכלים בחזרה לאזור המוצל.",
    "המחסן כולל ארגז חלופי וכל מי שזקוק לציוד יוכל לסמן זאת ברשומה.",
)
FAMILIES = ("circular", "register", "intake", "statement")


def serialize(doc, units):
    by_id = {unit["id"]: unit["text"] for unit in units}
    cells = {(unit["table"], unit["r"], unit["c"]): unit["text"]
             for unit in units if unit["kind"] == "cell"}
    parts = []
    for block in doc.body:
        if not isinstance(block, tree.Table):
            parts.append(escape(by_id[block.id], quote=False))
            continue
        rows = [[] for _ in range(block.rows)]
        for cell in sorted(block.cells, key=lambda cell: (cell.r, cell.c)):
            tag = "th" if cell.header else "td"
            span = (f' rowspan="{cell.rowspan}"' if cell.rowspan > 1 else "")
            span += (f' colspan="{cell.colspan}"' if cell.colspan > 1 else "")
            text = escape(cells.get((block.id, cell.r, cell.c), ""), quote=False).replace("\n", "<br>")
            rows[cell.r].append(f"<{tag}{span}>{text}</{tag}>")
        parts.append('<table dir="rtl">\n' + '\n'.join("<tr>" + ''.join(row) + "</tr>" for row in rows) + "\n</table>")
    # This smoke roster contains no notes or extra furniture other than the footer page number.
    parts.extend(escape(unit["text"], quote=False) for unit in units if unit["kind"] == "footnote")
    parts.extend(escape(tree.text_of(paragraph), quote=False) for paragraph in doc.furniture.footer)
    return "\n\n".join(parts)


def hebrew_counts(text):
    return Counter(c for c in unicodedata.normalize("NFKC", text) if "\u05d0" <= c <= "\u05ea")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--seed", type=int, default=73000)
    parser.add_argument("--generator-revision", required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    scratch = args.out / "producer"
    scratch.mkdir()
    rows = []
    producer = lo_version()
    pool = TextPool([Sentence("invented", s, len(s.split())) for s in SENTENCES],
                    {"invented": ("CC0-1.0", "HeOCR authored for whole-page VLM smoke")})
    for number in range(args.count):
        page_id = f"synthetic-{args.seed + number}"
        family = FAMILIES[number % len(FAMILIES)]
        doc = ordered.build(page_id, args.seed + number, pool, scale=0.35, family=family)
        doc.meta.font = "Noto Sans Hebrew"
        units = reading_sequence.sequence(doc, ordered.data_tables(doc))
        docx = scratch / f"{page_id}.docx"
        docx.write_bytes(write(doc, page_layout=True))
        receipt = lo_convert(docx.resolve(), scratch.resolve(), outputs=("pdf",))
        if receipt["version"] != producer:
            raise ValueError("LibreOffice changed during rendering")
        pdf_info = receipt["outputs"]["pdf"]
        image = args.out / f"{page_id}.png"
        with pymupdf.open(scratch / pdf_info["path"]) as pdf:
            if len(pdf) != 1:
                raise ValueError(f"{page_id}: expected one PDF page, got {len(pdf)}")
            page = pdf[0]
            refs = "\n".join(unit["text"] for unit in units)
            if hebrew_counts(page.get_text()) != hebrew_counts(refs):
                raise ValueError(f"{page_id}: rendered Hebrew letter inventory differs from source")
            page.get_pixmap(dpi=160, alpha=False).save(image)
        rows.append({"id": page_id, "split": "train", "origin": "hdocsyngen-invented", "licence": "CC0-1.0",
                     "family": family, "image": image.name, "image_sha256": sha256(image.read_bytes()).hexdigest(),
                     "target": serialize(doc, units), "generator_revision": args.generator_revision,
                     "producer": producer, "pdf_sha256": pdf_info["sha256"]})
        print(f"render {number + 1}/{args.count} {family}", flush=True)
    with (args.out / "pages.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
