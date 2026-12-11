"""PDF -> ordered list of structured *elements*.

An element is one logical unit of the book: a paragraph, a boxed definition,
a worked example, a key-idea box, a chapter summary, an exercise list, a
table, a figure, or a numbered formula. Every element carries its page,
chapter and section, so citations are exact.

Why work on layout instead of plain text? Because the four failure modes in
the brief are all layout problems:
  * tables are only horizontal rules + positioned words -> we rebuild the grid
    from word coordinates (column gaps + row starts);
  * figures are vector drawings whose labels are scattered words -> we cut the
    figure region out (so tick labels do not pollute the text), keep its words,
    render it to PNG and attach a saved vision description;
  * formulas use real fraction bars and superscripts -> we rebuild them as
    linear text ("(a) / (b)", "e^(-z)");
  * definition / worked-example boxes are filled rectangles -> we keep each
    box as one unit so a worked example is never cut in half.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pymupdf

from app import config

# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
CAPTION_RE = re.compile(r"^(Figure|Table)\s+([A-Z0-9]+\.\d+\.\d+)\.")
EQNUM_RE = re.compile(r"\((\d+\.\d+\.\d+)\)\s*$")
SECTION_RE = re.compile(r"^([0-9A-Z]+\.\d+)\s+(.+)$")
SKIP_PAGES = {1, 3, 4}  # cover and table of contents (PDF page numbers)


def is_bold(span) -> bool:
    return "Bold" in span["font"]


def is_body(line) -> bool:
    """Running-text line (body font, ~10pt) as opposed to figure/table labels."""
    s = line["spans"][0]
    return "Palladio" in s["font"] and s["size"] >= 9.6


def is_paragraph(line) -> bool:
    """A wide body-text line: used to find where tables/figures end."""
    return is_body(line) and (line["bbox"][2] - line["bbox"][0]) > 250


def line_text(line) -> str:
    return "".join(s["text"] for s in line["spans"]).strip()


def clean(text: str) -> str:
    text = text.replace(" ", " ").replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de-hyphenate across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def join_lines(lines: list[str]) -> str:
    """Join wrapped lines into one paragraph, removing end-of-line hyphenation."""
    out = ""
    for t in lines:
        if not out:
            out = t
        elif out.endswith("-") and len(out) > 1 and out[-2].isalpha() and t[:1].islower():
            out = out[:-1] + t
        else:
            out += " " + t
    return out


def join_cell(parts: list[str]) -> str:
    """Join wrapped table-cell lines. Keep the hyphen for real compounds
    ("high-dimensional"), drop it for syllable breaks ("re-gression")."""
    out = ""
    for t in parts:
        if not out:
            out = t
        elif out.endswith(("–", "—")):
            out += t
        elif out.endswith("-") and out[-2:-1].isalpha():
            head = re.findall(r"[A-Za-z]+-$", out)
            head_len = len(head[0]) - 1 if head else 0
            nxt = re.match(r"[A-Za-z]+", t)
            nxt_len = len(nxt.group(0)) if nxt else 0
            out = out + t if (head_len >= 4 and nxt_len >= 6) else out[:-1] + t
        else:
            out += " " + t
    return out


@dataclass
class Element:
    kind: str  # paragraph|definition|worked_example|key_idea|summary|exercises|table|figure|formula|heading
    text: str
    page: int
    chapter: str
    section: str
    label: str = ""
    caption: str = ""
    pages: list[int] = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    y0: float = 0.0  # position on page, only used while extracting
    # where the element is printed: [[page, x0, y0, x1, y1], ...] in PDF points,
    # one box per page (used by the web page to highlight the cited passage)
    boxes: list = field(default_factory=list)


def _box(page_num, x0, y0, x1, y1) -> list:
    return [page_num, round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]


def _grow(rect, bbox):
    """Union of an [x0, y0, x1, y1] list with a line bbox (in place)."""
    if not rect:
        rect.extend(bbox)
    else:
        rect[0], rect[1] = min(rect[0], bbox[0]), min(rect[1], bbox[1])
        rect[2], rect[3] = max(rect[2], bbox[2]), max(rect[3], bbox[3])


# --------------------------------------------------------------------------- #
# Formula reconstruction
# --------------------------------------------------------------------------- #
def _spans_to_text(spans, base_size) -> str:
    """Concatenate spans in x order, turning raised smaller spans into ^(...)."""
    spans = sorted(spans, key=lambda s: s["bbox"][0])
    out, sup = "", ""
    base_y = max((s["origin"][1] for s in spans if s["size"] >= base_size * 0.9), default=None)
    for s in spans:
        raised = base_y is not None and s["size"] < base_size * 0.85 and s["origin"][1] < base_y - 1
        if raised:
            sup += s["text"]
        else:
            if sup:
                out += f"^({sup.strip()})"
                sup = ""
            out += s["text"]
    if sup:
        out += f"^({sup.strip()})"
    return re.sub(r"\s+", " ", out).strip()


def rebuild_formula(lines, bars) -> tuple[str, str]:
    """Return (formula_text, equation_number) for the lines of one display formula."""
    spans = [s for l in lines for s in l["spans"] if s["text"].strip()]
    eqno = ""
    for s in list(spans):
        m = re.fullmatch(r"\((\d+\.\d+\.\d+)\)", s["text"].strip())
        if m:
            eqno = m.group(1)
            spans.remove(s)
    base = max(s["size"] for s in spans)
    if not bars:
        return _spans_to_text(spans, base).rstrip(" ."), eqno
    bar = bars[0]
    left, right, num, den = [], [], [], []
    for s in spans:
        x0, y0, x1, y1 = s["bbox"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if cx < bar.x0:
            left.append(s)
        elif cx > bar.x1:
            right.append(s)
        elif cy < bar.y0:
            num.append(s)
        else:
            den.append(s)
    text = (
        f"{_spans_to_text(left, base)} ({_spans_to_text(num, base)}) / "
        f"({_spans_to_text(den, base)}) {_spans_to_text(right, base)}"
    )
    return re.sub(r"\s+", " ", text).strip().rstrip(" ."), eqno


# --------------------------------------------------------------------------- #
# Table reconstruction
# --------------------------------------------------------------------------- #
def _column_spans(words, gap_pt=5):
    """x-intervals covered by words; >= gap_pt of empty space separates columns."""
    lo, hi = int(min(w[0] for w in words)), int(max(w[2] for w in words)) + 1
    covered = [False] * (hi - lo + 1)
    for w in words:
        for x in range(int(w[0]) - lo, int(w[2]) - lo + 1):
            covered[x] = True
    cols, start, gap = [], None, 0
    for i, c in enumerate(covered + [False] * (gap_pt + 1)):
        if c:
            start = i if start is None else start
            gap = 0
        elif start is not None:
            gap += 1
            if gap >= gap_pt:
                cols.append((lo + start, lo + i - gap))
                start, gap = None, 0
    return cols


def rebuild_table(words, top_rule_y, mid_rule_y, x_min, x_max):
    """Rebuild a booktabs table (horizontal rules only) from word positions.

    1. Columns: project the body words onto the x axis; x ranges covered by
       no word in any body row are column gaps. (Header words are left out
       because a spanning header such as "Predicted" would hide a gap.)
    2. Lines: group words by baseline.
    3. Rows: a line starts a new row when its first column is filled and it
       fills at least half of the columns; otherwise it is a wrapped
       continuation of the row above (e.g. "Linear / logistic re-" + "gression").
    4. A column with an empty header that is filled in few rows is only the
       gap of a justified line ("Radial basis   func-") -> merge it left and
       rebuild.
    """
    words = [w for w in words if x_min - 2 <= w[0] and w[2] <= x_max + 2]
    if not words:
        return [], []
    words = sorted(words, key=lambda w: (round(w[3]), w[0]))
    lines = []
    for w in words:
        if lines and abs(lines[-1][0] - w[3]) < 3:
            lines[-1][1].append(w)
        else:
            lines.append([w[3], [w]])
    header_lines = [l for l in lines if l[0] < mid_rule_y]
    body_lines = [l for l in lines if l[0] >= mid_rule_y]
    body_words = [w for _, lw in body_lines for w in lw] or words
    cols = _column_spans(body_words)

    def build(cols):
        ncol = len(cols)

        def col_of(w):
            cx = (w[0] + w[2]) / 2
            return min(range(ncol), key=lambda c: 0 if cols[c][0] - 3 <= cx <= cols[c][1] + 3
                       else min(abs(cx - cols[c][0]), abs(cx - cols[c][1])))

        def cells_of(line_words):
            cells = [[] for _ in range(ncol)]
            for w in sorted(line_words, key=lambda w: w[0]):
                cells[col_of(w)].append(w[4])
            return [" ".join(c) for c in cells]

        rows = []
        for _, lw in body_lines:
            cells = cells_of(lw)
            filled = sum(1 for c in cells if c)
            if not rows or (cells[0] and filled >= max(2, (ncol + 1) // 2)):
                rows.append([[c] if c else [] for c in cells])
            else:
                for i, c in enumerate(cells):
                    if c:
                        rows[-1][i].append(c)
        body = [[join_cell(parts) for parts in r] for r in rows]

        def header_cells_of(line_words):
            """Header text is often wider than its column: group words into
            phrases (gap < 5pt) and give each phrase to the column it overlaps most."""
            phrases = []
            for w in sorted(line_words, key=lambda w: w[0]):
                if phrases and w[0] - phrases[-1][2] < 5:
                    phrases[-1] = [phrases[-1][0], phrases[-1][1], w[2], phrases[-1][3] + " " + w[4]]
                else:
                    phrases.append([w[0], w[1], w[2], w[4]])
            cells = [[] for _ in range(ncol)]
            for x0, _, x1, text in phrases:
                overlaps = [max(0, min(x1, c1) - max(x0, c0)) for c0, c1 in cols]
                if max(overlaps) > 0:
                    c = overlaps.index(max(overlaps))
                else:
                    c = max([i for i, (c0, _) in enumerate(cols) if c0 <= x0 + 3] or [0])
                cells[c].append(text)
            return [" ".join(c) for c in cells]

        header_parts = [[] for _ in range(ncol)]
        hl_cells = [header_cells_of(lw) for _, lw in header_lines]
        for k, cells in enumerate(hl_cells):
            filled = [i for i, c in enumerate(cells) if c]
            # a lone spanning label above several columns ("Predicted") -> prefix all of them
            if len(filled) == 1 and filled[0] > 0 and k + 1 < len(hl_cells):
                for i in range(1, ncol):
                    header_parts[i].append(cells[filled[0]])
                continue
            for i, c in enumerate(cells):
                if c:
                    header_parts[i].append(c)
        header = [join_cell(p) for p in header_parts]
        return header, body

    header, body = build(cols)
    for j in range(1, len(cols)):
        filled = sum(1 for r in body if r[j])
        if not header[j] and filled < max(1, len(body) / 2):
            merged = cols[: j - 1] + [(cols[j - 1][0], cols[j][1])] + cols[j + 1 :]
            return rebuild_table_with(words, header_lines, body_lines, merged, build)
    return header, body


def rebuild_table_with(words, header_lines, body_lines, cols, build):
    header, body = build(cols)
    return header, body


def table_to_text(label, caption, header, rows) -> str:
    """Markdown grid (for the LLM) + one sentence per row (for retrieval)."""
    hdr = [h if h else "(row)" for h in header]
    md = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for r in rows:
        md.append("| " + " | ".join(r) + " |")
    facts = []
    for r in rows:
        pairs = [f"{hdr[i]} = {r[i]}" for i in range(1, len(r)) if r[i]]
        if header and header[0]:
            facts.append(f"- {hdr[0]} = {r[0]}; " + "; ".join(pairs) + ".")
        else:
            facts.append(f"- {r[0]}: " + "; ".join(pairs) + ".")
    return f"{label}. {caption}\n\n" + "\n".join(md) + "\n\nRow by row:\n" + "\n".join(facts)


# --------------------------------------------------------------------------- #
# Main extraction
# --------------------------------------------------------------------------- #
def page_boxes(page):
    """Filled rectangles that are text boxes (definition, worked example, key idea, summary)."""
    boxes = []
    for d in page.get_drawings():
        r = d["rect"]
        if d.get("fill") and r.width > 250 and r.height > 18:
            boxes.append(r)
    # keep outermost boxes only
    out = []
    for r in sorted(boxes, key=lambda r: -r.get_area()):
        if not any(o.contains(r) or (abs(o.y0 - r.y0) < 3 and abs(o.y1 - r.y1) < 3) for o in out):
            out.append(r)
    return out


def hrules(page):
    return sorted(
        [d["rect"] for d in page.get_drawings() if d["rect"].height < 1.6 and d["rect"].width > 150],
        key=lambda r: r.y0,
    )


def extract(pdf_path: Path = config.PDF_PATH, render: bool = True) -> list[Element]:
    doc = pymupdf.open(pdf_path)
    if render:
        config.FIGURE_IMG_DIR.mkdir(parents=True, exist_ok=True)
        config.TABLE_IMG_DIR.mkdir(parents=True, exist_ok=True)

    elements: list[Element] = []
    chapter, section = "Preface", "Preface"

    for pno in range(len(doc)):
        page_num = pno + 1
        if page_num in SKIP_PAGES:
            continue
        page = doc[pno]
        H = page.rect.height
        raw = page.get_text("dict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)
        lines = []
        for b in raw["blocks"]:
            for l in b.get("lines", []):
                t = line_text(l)
                if not t:
                    continue
                y0, y1 = l["bbox"][1], l["bbox"][3]
                if y1 < 40 or y0 > H - 45:  # running header / page number
                    continue
                lines.append(l)
        lines.sort(key=lambda l: (round(l["bbox"][1]), l["bbox"][0]))
        consumed = set()
        page_elems: list[Element] = []
        rules = hrules(page)

        # ---- captions -> tables and figures ---------------------------------
        for i, l in enumerate(lines):
            t = line_text(l)
            m = CAPTION_RE.match(t)
            if not m or not is_bold(l["spans"][0]):
                continue
            kind, num = m.group(1), m.group(2)
            label = f"{kind} {num}"
            # caption = this line + following small-font lines directly below
            cap_lines, last = [l], l
            for l2 in lines[i + 1 :]:
                if l2["bbox"][1] - last["bbox"][3] < 4 and not is_body(l2):
                    cap_lines.append(l2)
                    last = l2
                else:
                    break
            caption = join_lines([line_text(c) for c in cap_lines])
            caption = caption[len(label) + 1 :].strip()
            cap_y0 = min(c["bbox"][1] for c in cap_lines)
            cap_y1 = max(c["bbox"][3] for c in cap_lines)
            for c in cap_lines:
                consumed.add(id(c))

            if kind == "Table":
                below = [r for r in rules if r.y0 > cap_y1]
                body_after = [x for x in lines if is_paragraph(x) and x["bbox"][1] > cap_y1 and id(x) not in consumed]
                limit = body_after[0]["bbox"][1] - 2 if body_after else H - 45
                trs = [r for r in below if r.y0 < limit]
                if not trs:
                    continue
                if len(trs) >= 2:  # booktabs: top rule, header rule, ..., bottom rule
                    top, bottom = trs[0], trs[-1]
                    mid = trs[1] if len(trs) >= 3 else trs[0]
                    region = pymupdf.Rect(top.x0 - 25, top.y0, top.x1 + 5, bottom.y1)
                else:  # single rule under the header (boxed matrix layout)
                    mid = trs[0]
                    region = pymupdf.Rect(mid.x0 - 60, cap_y1 + 1, mid.x1 + 60, limit)
                    top = pymupdf.Rect(region.x0, region.y0, region.x1, region.y0)
                words = [w for w in page.get_text("words") if region.contains(pymupdf.Rect(w[:4]))]
                rotated = [w for w in words if (w[3] - w[1]) > 1.5 * (w[2] - w[0]) and len(w[4]) > 2]
                words = [w for w in words if w not in rotated]
                for x in lines:
                    if region.intersects(pymupdf.Rect(x["bbox"])):
                        consumed.add(id(x))
                header, rows = rebuild_table(words, top.y0, mid.y0, region.x0, region.x1)
                if rotated and header:  # e.g. the rotated "Actual" label of a confusion matrix
                    header[0] = (" ".join(w[4] for w in rotated) + " " + header[0]).strip()
                text = table_to_text(label, caption, header, rows)
                if render:
                    clip = pymupdf.Rect(region.x0, cap_y0 - 2, region.x1, region.y1 + 2)
                    page.get_pixmap(clip=clip, dpi=150).save(config.TABLE_IMG_DIR / f"{label.replace(' ', '_')}.png")
                page_elems.append(Element("table", text, page_num, chapter, section, label, caption,
                                          extra={"header": header, "rows": rows}, y0=cap_y0,
                                          boxes=[_box(page_num, region.x0, cap_y0, region.x1, region.y1)]))
            else:  # Figure: drawing sits above the caption
                above_body = [x for x in lines if is_body(x) and x["bbox"][3] <= cap_y0 + 1 and id(x) not in consumed]
                top_y = max((x["bbox"][3] for x in above_body), default=40) + 1
                region = pymupdf.Rect(40, top_y, page.rect.width - 40, cap_y0 - 1)
                fig_words = []
                for x in lines:
                    if region.contains(pymupdf.Rect(x["bbox"]).irect) or region.intersects(pymupdf.Rect(x["bbox"])):
                        if id(x) not in consumed:
                            consumed.add(id(x))
                            fig_words.append(line_text(x))
                if render:
                    clip = pymupdf.Rect(region.x0, region.y0, region.x1, cap_y1 + 2)
                    page.get_pixmap(clip=clip, dpi=150).save(config.FIGURE_IMG_DIR / f"{label.replace(' ', '_')}.png")
                page_elems.append(Element("figure", "", page_num, chapter, section, label, caption,
                                          extra={"figure_text": fig_words}, y0=region.y0,
                                          boxes=[_box(page_num, region.x0, region.y0, region.x1, cap_y1)]))

        # ---- display formulas (lines carrying an equation number) ----------
        for l in lines:
            if id(l) in consumed:
                continue
            if EQNUM_RE.search(line_text(l)) and len(line_text(l)) < 12:
                y_mid = (l["bbox"][1] + l["bbox"][3]) / 2
                band = [x for x in lines if id(x) not in consumed and abs((x["bbox"][1] + x["bbox"][3]) / 2 - y_mid) < 14
                        and not (is_bold(x["spans"][0]) and len(line_text(x)) > 40)]
                # body lines of normal paragraphs are long and left-aligned: exclude them
                band = [x for x in band if x is l or x["bbox"][0] > 70]
                y0 = min(x["bbox"][1] for x in band)
                y1 = max(x["bbox"][3] for x in band)
                bars = [d["rect"] for d in page.get_drawings()
                        if d["rect"].height < 1.2 and 15 < d["rect"].width < 250 and y0 < d["rect"].y0 < y1]
                ftext, eqno = rebuild_formula(band, bars)
                for x in band:
                    consumed.add(id(x))
                page_elems.append(Element("formula", ftext, page_num, chapter, section,
                                          f"Equation {eqno}", y0=y0, extra={"eq": eqno},
                                          boxes=[_box(page_num, min(x["bbox"][0] for x in band), y0,
                                                      max(x["bbox"][2] for x in band), y1)]))

        # ---- headings and running text -------------------------------------
        boxes = page_boxes(page)

        def box_of(l):
            r = pymupdf.Rect(l["bbox"])
            for i, b in enumerate(boxes):
                if b.contains(pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)):
                    return i
            return None

        current, prev_line = None, None
        for l in lines:
            if id(l) in consumed:
                continue
            t = line_text(l)
            s0 = l["spans"][0]
            size = s0["size"]
            if size > 50:  # big chapter number
                continue
            if size > 20:  # chapter title (may wrap onto 2 lines)
                if current is not None and current.kind == "heading" and current.extra.get("level") == "chapter":
                    current.text += " " + t
                else:
                    num = next((line_text(x) for x in lines if x["spans"][0]["size"] > 50), "")
                    current = Element("heading", f"{num} {t}".strip(), page_num, chapter, section,
                                      extra={"level": "chapter"}, y0=l["bbox"][1])
                    page_elems.append(current)
                prev_line = l
                continue
            if size > 13:  # section heading
                if current is not None and current.kind == "heading" and abs(current.y0 - l["bbox"][1]) < 3:
                    current.text += " " + t
                    continue
                current = Element("heading", t, page_num, chapter, section, extra={"level": "section"}, y0=l["bbox"][1])
                page_elems.append(current)
                prev_line = l
                continue

            b = box_of(l)
            starts_bold = is_bold(s0) and len(s0["text"].strip()) > 1
            gap = l["bbox"][1] - prev_line["bbox"][3] if prev_line else 99
            new = (
                current is None
                or current.kind in ("heading", "formula", "table", "figure")
                or current.extra.get("box") != b
                or (b is None and (starts_bold or gap > 5.5))
                or (b is not None and starts_bold and t.startswith(("Definition", "Worked Example", "Key Idea")))
            )
            if new:
                kind = "paragraph"
                if b is not None:
                    if t.startswith("Definition"):
                        kind = "definition"
                    elif t.startswith("Worked Example"):
                        kind = "worked_example"
                    elif t.startswith("Chapter Summary"):
                        kind = "summary"
                    elif starts_bold:
                        kind = "key_idea"
                    else:
                        kind = "box_continuation"
                current = Element(kind, "", page_num, chapter, section, y0=l["bbox"][1],
                                  extra={"box": b, "lines": [], "rect": []})
                page_elems.append(current)
            current.extra["lines"].append(t)
            _grow(current.extra["rect"], l["bbox"])
            prev_line = l

        # ---- order everything on the page, attach headings -----------------
        page_elems.sort(key=lambda e: e.y0)
        for e in page_elems:
            if e.kind == "heading":
                if e.extra["level"] == "chapter":
                    chapter = section = re.sub(r"\s+", " ", e.text)
                else:
                    section = e.text if SECTION_RE.match(e.text) else f"{chapter.split()[0]} {e.text}"
            else:
                e.chapter, e.section = chapter, section
            if "lines" in e.extra:
                e.text = clean(join_lines(e.extra.pop("lines")))
            e.extra.pop("box", None)
            rect = e.extra.pop("rect", None)
            if rect:
                e.boxes = [_box(e.page, *rect)]
            e.pages = [e.page]
            elements.append(e)

    return postprocess(elements)


def postprocess(elements: list[Element]) -> list[Element]:
    """Merge pieces split by page breaks or display formulas; add figure text."""
    out: list[Element] = []
    for e in elements:
        prev = out[-1] if out else None
        if prev is not None and e.page == prev.page + 1 and prev.kind not in ("heading", "table", "figure"):
            # box (definition / summary) continued on the next page
            if e.kind == "box_continuation":
                prev.text += " " + e.text
                prev.pages.append(e.page)
                prev.boxes += e.boxes
                continue
        if e.kind == "box_continuation":
            e.kind = "paragraph"
        # paragraph that continues on the next page (possibly after a figure)
        if e.kind == "paragraph" and e.text[:1].islower():
            target = next((x for x in reversed(out) if x.kind in ("paragraph", "definition", "worked_example")), None)
            if target and target.section == e.section and not target.text.rstrip().endswith((".", ":", "?")):
                target.text += " " + e.text
                target.boxes += e.boxes
                if e.page not in target.pages:
                    target.pages.append(e.page)
                continue
        out.append(e)

    # Exercises sections: name them after the chapter, mark kind
    for e in out:
        if e.section.split(" ", 1)[-1] == "Exercises" and e.kind == "paragraph":
            e.kind = "exercises"
    return out


def save(elements: list[Element], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = []
    for e in elements:
        d = asdict(e)
        d.pop("y0")
        data.append(d)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    els = extract()
    save(els, config.PROCESSED_DIR / "elements.json")
    from collections import Counter

    print(Counter(e.kind for e in els))
