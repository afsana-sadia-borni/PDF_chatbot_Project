"""Elements -> retrieval chunks.

Chunking rules (see README "Chunking"):
  * Atomic units are never split: a table, a figure, a worked example, a
    chapter summary, a definition box together with its formula.
  * A display formula is glued to the element before it (the sentence that
    introduces it, e.g. "...the model is simply a straight line:").
  * Ordinary paragraphs / definitions / key ideas of the *same section* are
    packed together up to TARGET_WORDS. Chunks never cross a section.
  * TARGET_WORDS = 180 because the embedding model (all-MiniLM-L6-v2) reads at
    most 256 word-pieces (~190 English words); anything longer would be
    silently cut off in the vector. It is also about 2-4 definitions - small
    enough for a precise citation, big enough to keep a definition with its
    explanation.
  * Each chunk may have several *search texts* (multi-vector retrieval):
    a table gets one vector for its caption+header and one per row, so a
    question about the 7th row still matches even though the whole table is
    longer than 256 tokens. Long chunks get overlapping windows.
"""
from __future__ import annotations

import json
import re

from app import config

TARGET_WORDS = 180
WINDOW_WORDS = 150
LABEL_REF = re.compile(r"\b(Table|Figure)\s+([A-Z0-9]+\.\d+\.\d+)")
PACKABLE = {"paragraph", "definition", "key_idea"}


def n_words(t: str) -> int:
    return len(t.split())


def windows(text: str, size: int = WINDOW_WORDS, overlap: int = 40) -> list[str]:
    w = text.split()
    if len(w) <= size + 20:
        return [text]
    out, i = [], 0
    while i < len(w):
        out.append(" ".join(w[i : i + size]))
        if i + size >= len(w):
            break
        i += size - overlap
    return out


def section_titles(elements) -> dict[str, str]:
    """'3.4' -> '3.4 The Bias–Variance Trade-off' (used to file floating figures/tables)."""
    out = {}
    for e in elements:
        m = re.match(r"^([0-9A-Z]+\.\d+)\s", e["section"])
        if m:
            out[m.group(1)] = e["section"]
    return out


def merge_boxes(boxes: list) -> list:
    """One highlight rectangle per page: the union of the chunk's boxes on that page."""
    per_page: dict[int, list] = {}
    for p, x0, y0, x1, y1 in boxes:
        r = per_page.setdefault(p, [x0, y0, x1, y1])
        r[:] = [min(r[0], x0), min(r[1], y0), max(r[2], x1), max(r[3], y1)]
    return [[p, *r] for p, r in sorted(per_page.items())]


def build_chunks(elements: list[dict], figure_desc: dict) -> list[dict]:
    titles = section_titles(elements)
    chunks: list[dict] = []

    def add(kind, text, section, pages, ctype="text", label="", search=None, extra=None, boxes=None):
        refs = sorted({f"{a} {b}" for a, b in LABEL_REF.findall(text)} - {label})
        chunks.append({
            "id": len(chunks),
            "kind": kind,
            "type": ctype,
            "label": label,
            "section": section,
            "page": pages[0],
            "pages": pages,
            "text": text,
            "search_texts": search or windows(text),
            "refs": refs,
            "boxes": merge_boxes(boxes or []),
            **(extra or {}),
        })

    # 1) glue formulas onto the element that introduces them
    els: list[dict] = []
    for e in elements:
        if e["kind"] == "heading":
            continue
        if e["kind"] == "formula" and els:
            prev = els[-1]
            prev["text"] += f"\nFormula ({e['extra']['eq']}): {e['text']}"
            prev["boxes"] = prev.get("boxes", []) + e.get("boxes", [])
            prev.setdefault("formulas", []).append(e["label"])
            continue
        if e["kind"] == "summary":
            e["section"] = e["chapter"]
        els.append(dict(e))

    # 2) walk elements, packing small text units within a section
    buf: list[dict] = []

    def flush():
        if not buf:
            return
        text = "\n\n".join(b["text"] for b in buf)
        pages = sorted({p for b in buf for p in b["pages"]})
        formulas = [f for b in buf for f in b.get("formulas", [])]
        add("text", text, buf[0]["section"], pages,
            ctype="formula" if formulas else "text",
            label=formulas[0] if formulas else "",
            boxes=[bx for b in buf for bx in b.get("boxes", [])])
        buf.clear()

    exercises: dict[str, list[dict]] = {}
    for e in els:
        k = e["kind"]
        if k in PACKABLE:
            if buf and (buf[0]["section"] != e["section"]
                        or sum(n_words(b["text"]) for b in buf) + n_words(e["text"]) > TARGET_WORDS):
                flush()
            buf.append(e)
            continue
        flush()
        if k == "exercises":
            exercises.setdefault(e["section"], []).append(e)
        elif k == "table":
            num = e["label"].split()[1].rsplit(".", 1)[0]
            section = titles.get(num, e["section"])
            ex = e["extra"]
            header = " | ".join(h for h in ex["header"] if h)
            row_texts = [ln[2:] for ln in e["text"].split("\n") if ln.startswith("- ")]
            search = [f"{e['label']}. {e['caption']} Columns: {header}"] + [
                f"{e['label']} ({e['caption']}): {r}" for r in row_texts
            ]
            add("table", e["text"], section, e["pages"], "table", e["label"], search,
                extra={"caption": e["caption"]}, boxes=e.get("boxes"))
        elif k == "figure":
            num = e["label"].split()[1].rsplit(".", 1)[0]
            section = titles.get(num, e["section"])
            desc = figure_desc.get(e["label"], "")
            words = [w for w in e["extra"]["figure_text"]
                     if not re.fullmatch(r"[−\-–]?\d+(\.\d+)?", w.strip())]
            text = (f"{e['label']}. {e['caption']}\n"
                    f"What the figure shows: {desc or '(no description available)'}\n"
                    f"Text printed inside the figure: {' / '.join(words)}")
            search = [f"{e['label']}. {e['caption']} {desc}"] + windows(desc) + [
                f"{e['label']}. {e['caption']} Labels: {', '.join(words)}"]
            add("figure", text, section, e["pages"], "figure", e["label"], search,
                extra={"caption": e["caption"]}, boxes=e.get("boxes"))
        else:  # worked_example, summary: atomic, never split or packed
            add(k, e["text"], e["section"], e["pages"],
                ctype="formula" if e.get("formulas") else "text",
                label=(e.get("formulas") or [""])[0], boxes=e.get("boxes"))
    flush()

    for section, items in exercises.items():
        text = "Exercises\n" + "\n".join(i["text"] for i in items)
        pages = sorted({p for i in items for p in i["pages"]})
        add("exercises", text, section, pages, boxes=[bx for i in items for bx in i.get("boxes", [])])
    return chunks


def run() -> list[dict]:
    elements = json.loads((config.PROCESSED_DIR / "elements.json").read_text())
    desc = json.loads(config.FIGURE_DESCRIPTIONS.read_text()) if config.FIGURE_DESCRIPTIONS.exists() else {}
    chunks = build_chunks(elements, desc)
    config.CHUNKS_PATH.write_text(json.dumps(chunks, indent=1, ensure_ascii=False))
    return chunks


if __name__ == "__main__":
    cs = run()
    from collections import Counter

    print(len(cs), "chunks", Counter(c["kind"] for c in cs), Counter(c["type"] for c in cs))
    lens = sorted(n_words(c["text"]) for c in cs)
    print("words per chunk: min", lens[0], "median", lens[len(lens) // 2], "max", lens[-1])
