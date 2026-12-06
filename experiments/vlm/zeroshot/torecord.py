"""torecord.py RAW_DIR ROSTER OUT_DIR ARM: a model's raw answers -> one heocr_document.v1 record per image (only when the answer parses).
No record = an invalid page (the scorer counts it as empty text). Runs locally; nothing here sees references."""
import json, re, sys, hashlib
from html.parser import HTMLParser
from pathlib import Path

HEB_QUOTE = re.compile(r'(?<=[\u0590-\u05FF])"(?=[\u0590-\u05FF])')  # gershayim typed as ASCII " inside a word (כ"הס): escape it

def fix_quotes(t):
    """Escape a bare " inside a JSON string: a quote closes a string only when the next non-space character is , ] } or :."""
    out, inside, i, n = [], False, 0, len(t)
    while i < n:
        c = t[i]
        if inside and c == "\\": out.append(t[i:i + 2]); i += 2; continue
        if c == '"':
            if not inside: inside = True
            else:
                j = i + 1
                while j < n and t[j] in " \t\r\n": j += 1
                if j >= n or t[j] in ",]}:": inside = False
                else: out.append('\\"'); i += 1; continue
        out.append(c); i += 1
    return "".join(out)

def answer_json(t):
    """(answer, level): level 0 = parsed as sent; 1 = after removing code fences; 2 = after also escaping bare quotes; None = unparsed.
    Eval 12-06: the pass uses level 0 only; the share at levels 1-2 is reported beside it, and every arm goes through this same code."""
    tries = [t]
    f = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", t.strip()); tries.append(f)
    tries.append(fix_quotes(HEB_QUOTE.sub(r'\\"', f)))
    for level, u in enumerate(tries):
        try: return json.loads(u), level
        except Exception: pass
    return None, None

class Table(HTMLParser):
    def __init__(s): super().__init__(); s.rows, s.cell = [], None
    def handle_starttag(s, tag, at):
        at = dict(at)
        if tag == "tr": s.rows.append([])
        elif tag in ("td", "th"):
            if not s.rows: s.rows.append([])
            s.cell = dict(text="", colspan=max(1, int(at.get("colspan") or 1)), rowspan=max(1, int(at.get("rowspan") or 1)))
    def handle_endtag(s, tag):
        if tag in ("td", "th") and s.cell is not None:
            s.cell["text"] = " ".join(s.cell["text"].split()); s.rows[-1].append(s.cell); s.cell = None
    def handle_data(s, d):
        if s.cell is not None: s.cell["text"] += d

def cells(rows):
    out = []
    for r in rows:
        row = []
        for c in r:
            c = dict(c) if isinstance(c, dict) else dict(text=str(c))
            c = {k: v for k, v in c.items() if k in ("text", "colspan", "rowspan") and not (k != "text" and v == 1)}
            c["text"] = str(c.get("text", "")); row.append(c)
        out.append(row)
    return out

def md(t): return re.sub(r"^\s*(#+\s*|[-*]\s+|\d+[.)]\s+)", "", re.sub(r"[*_`]{1,3}", "", t))

def blocks_of(a):
    """[(kind, lines or None, cells or None)] from the generic answer or dots.ocr's layout list."""
    out = []
    if isinstance(a, dict) and isinstance(a.get("blocks"), list):
        for b in a["blocks"]:
            if not isinstance(b, dict): continue
            k = b.get("type", "text")
            if k == "table" and isinstance(b.get("rows"), list): out.append(("table", None, cells(b["rows"]))); continue
            ls = b.get("lines") if isinstance(b.get("lines"), list) else [b.get("text", "")]
            out.append(({"heading": "heading", "list_item": "list_item"}.get(k, "text"), [str(l) for l in ls if str(l).strip()], None))
        return out
    items = a if isinstance(a, list) else (a.get("layout") or a.get("elements") or []) if isinstance(a, dict) else []
    for e in items:
        if not isinstance(e, dict): continue
        c, t = e.get("category", "Text"), e.get("text") or ""
        if c == "Picture" or not t.strip(): continue
        if c == "Table":
            p = Table(); p.feed(t); out.append(("table", None, cells(p.rows))); continue
        kind = {"Title": "heading", "Section-header": "heading", "List-item": "list_item"}.get(c, "text")
        role = {"Page-header": "header", "Page-footer": "footer", "Footnote": "footnote"}.get(c, "body")
        out.append((kind, [md(l) for l in t.split("\n") if l.strip()], None, role))
    return out

def record(img, size, bl, arm):
    data = Path(img).read_bytes(); w, h = size; B = []
    for i, b in enumerate(bl):
        kind, lines, cs = b[:3]; role = b[3] if len(b) > 3 else "body"
        x = dict(id=f"b{i}", kind=kind, role=role, source="ocr", tool=arm, repairs=[], flags=[], page=0, ocr=dict(status="unverified"))
        if kind == "table": x["cells"] = cs; x["text"] = "\n".join(" | ".join(c["text"] for c in r) for r in cs)
        else: x["lines"] = [dict(text=l, bbox=[0, 0, w, h]) for l in lines]; x["text"] = "\n".join(lines)
        B.append(x)
    return {"schema": "heocr_document.v1", "producer": dict(name="heocr", version="0.0.0+vlm.zeroshot", components={arm: "zero-shot"}),
            "document": dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), format="image", format_evidence="roster"),
            "options": {}, "pages": [dict(index=0, width=w, height=h, class_="T5", route="vlm", signals={}, coverage={}, flags=[])],
            "blocks": B, "unread": [], "flags": []}

if __name__ == "__main__":
    raw, roster, out, arm = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]; out.mkdir(parents=True, exist_ok=True)
    timing = {}
    tf = raw.parent / "timing.jsonl"
    if tf.exists(): timing = {j["id"]: j for j in map(json.loads, open(tf))}
    ok = bad = 0; levels = open(out / "parse_levels.jsonl", "w")
    for r in map(json.loads, open(roster)):
        stem = r["id"].replace(":", "__"); f = raw / f"{stem}.txt"
        if not f.exists(): continue
        try: a, level = answer_json(f.read_text()); bl = blocks_of(a) if a is not None else None
        except Exception: bl, level = None, None
        levels.write(json.dumps(dict(id=r["id"], level=level if bl else None)) + "\n")
        if not bl: bad += 1; continue
        size = timing.get(stem, {}).get("size") or [0, 0]
        rec = record(r["image"], size, bl, arm); rec["pages"][0]["class"] = rec["pages"][0].pop("class_")
        (out / f"{r['id'].replace(':', '__')}.json").write_text(json.dumps(rec, ensure_ascii=False)); ok += 1
    levels.close(); L = [json.loads(l)["level"] for l in open(out / "parse_levels.jsonl")]
    print("records", ok, "unparsed", bad, "by level", {k: L.count(k) for k in (0, 1, 2, None)})
