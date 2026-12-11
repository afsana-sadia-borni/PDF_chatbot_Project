"""Question -> answer pipeline.

    question
      -> hybrid retrieval (top-k chunks)               app/retriever.py
      -> off-topic gate (best similarity too low?)     -> "I don't know", no LLM call
      -> one LLM call in JSON mode with the chunks     app/llm.py
           {in_book, answer, calculations[], used[]}
      -> calculations evaluated in Python              app/calculator.py
      -> sources = the chunks the LLM says it used
"""
from __future__ import annotations

import re
import time

from app import calculator, config
from app.llm import LLMError, chat_json, describe_image
from app.retriever import get_retriever

SYSTEM = """You answer questions about ONE textbook, "Machine Learning Essentials", using ONLY the numbered excerpts you are given. You are strict and honest.

Rules:
1. Use only facts stated in the excerpts. Never add facts from your own knowledge, even if you know them. If the excerpts do not contain the answer, set "in_book": false.
2. If the question assumes something that the excerpts contradict, start the answer with "No" (or say the premise is wrong) and then state what the book actually says instead - including the alternative the book names when there is one (e.g. "No, X does not ...; according to the book, Y does").
3. Tables are given as a grid plus "Row by row" lines: read the exact row and column. Figures are given as a text description of the picture: use it as if you saw the figure.
4. Decision rules (e.g. a decision tree): check each condition against the numbers in the question, step by step.
5. CALCULATIONS: never do arithmetic in your head. If the answer needs a number that must be computed, take the formula or fitted model from the excerpts, plug in the numbers, and put it in "calculations" as a plain arithmetic expression (numbers, + - * / ** ( ), exp(), log(), sqrt() only - no variable names). In "answer" write {{c1}}, {{c2}} ... exactly where each computed result goes, and say which formula/model from the book you used.
6. Keep the answer short (1-5 sentences). Mention the table/figure/section you used.
7. "used": the numbers of the excerpts you actually relied on (usually 1-2).

Return only JSON:
{"in_book": true, "answer": "...", "calculations": [{"id": "c1", "what": "...", "expression": "..."}], "used": [1]}"""

MAX_WORDS_PER_CHUNK = 320


def _excerpts(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        words = c["text"].split(" ")
        text = c["text"] if len(words) <= MAX_WORDS_PER_CHUNK else " ".join(words[:MAX_WORDS_PER_CHUNK]) + " ..."
        tag = f"{c['label']} | " if c["label"] else ""
        parts.append(f"[{i}] ({tag}section {c['section']} | page {c['page']})\n{text}")
    return "\n\n".join(parts)


def _source(c: dict) -> dict:
    return {"section": c["section"], "page": c["page"], "type": c["type"], "label": c["label"]}


def _apply_calculations(answer: str, calcs: list) -> tuple[str, list[dict]]:
    done = []
    for n, calc in enumerate(calcs or [], 1):
        if not isinstance(calc, dict) or not calc.get("expression"):
            continue
        cid = str(calc.get("id") or f"c{n}")
        expr = str(calc["expression"])
        try:
            value = calculator.evaluate(expr)
            shown = calculator.fmt(value)
            done.append({"id": cid, "what": calc.get("what", ""), "expression": expr, "result": value})
        except calculator.CalcError as e:
            shown = "(could not be calculated)"
            done.append({"id": cid, "what": calc.get("what", ""), "expression": expr, "error": str(e)})
        answer = re.sub(r"\{\{\s*" + re.escape(cid) + r"\s*\}\}|\{\s*" + re.escape(cid) + r"\s*\}", shown, answer)
    if done:
        lines = []
        for d in done:
            pretty = d["expression"].replace("**", "^").replace("*", " × ")
            res = calculator.fmt(d["result"]) if "result" in d else "error: " + d["error"]
            lines.append(f"- {d['what'] or d['id']}: {pretty} = {res}")
        answer = answer.rstrip() + "\n\nWorking (arithmetic done in Python):\n" + "\n".join(lines)
    return answer, done


IMAGE_ONLY_QUESTION = "What does the book say about what is shown in this image?"


def answer_question(question: str, debug: bool = False, image: str | None = None) -> dict:
    t0 = time.perf_counter()
    retriever = get_retriever()

    # An attached image is first turned into text by the vision model; that text is
    # the user's input (not book evidence), so it only helps the search and the prompt.
    image_text, vision_usage, t_vision = "", None, 0.0
    if image:
        tv = time.perf_counter()
        image_text, vision_usage = describe_image(image, question)  # raises LLMError
        t_vision = time.perf_counter() - tv
    question = question or IMAGE_ONLY_QUESTION
    query = f"{question}\n{image_text}" if image_text else question

    tr = time.perf_counter()
    chunks, best = retriever.search(query, k=config.TOP_K)
    t_retrieve = time.perf_counter() - tr

    dbg = {
        "retrieved": [{k: c[k] for k in ("id", "type", "label", "section", "page", "dense", "bm25", "fused")} for c in chunks],
        "best_similarity": round(best, 4),
        "model": config.LLM_MODEL,
        "timings_ms": {"retrieval": round(t_retrieve * 1000)},
    }
    if image:
        dbg["image_description"] = image_text
        dbg["vision_model"] = config.VISION_MODEL
        dbg["vision_usage"] = vision_usage
        dbg["timings_ms"]["vision"] = round(t_vision * 1000)

    if best < config.MIN_SIMILARITY:
        out = {"answer": config.NOT_IN_BOOK, "sources": []}
        dbg["gate"] = "off-topic: best similarity below MIN_SIMILARITY, LLM not called"
        dbg["timings_ms"]["total"] = round((time.perf_counter() - t0) * 1000)
        return {**out, "debug": dbg} if debug else out

    attached = ""
    if image_text:
        attached = ("\n\nThe user attached an image. A vision model read it as follows. This is part of the "
                    "QUESTION, not a book excerpt: never cite it and never treat it as evidence; answer only "
                    f"from the excerpts.\n<image>\n{image_text}\n</image>")
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Excerpts from the book:\n\n{_excerpts(chunks)}\n\nQuestion: {question}{attached}\n\nReturn JSON only."},
    ]
    t1 = time.perf_counter()
    data, usage = chat_json(messages)  # raises LLMError, handled by the API layer
    dbg["timings_ms"]["llm"] = round((time.perf_counter() - t1) * 1000)
    dbg["usage"] = usage
    dbg["raw_llm"] = data

    in_book = data.get("in_book", True)
    if isinstance(in_book, str):
        in_book = in_book.strip().lower() not in ("false", "no", "0")
    answer = str(data.get("answer") or "").strip()
    # some models emit narrow no-break spaces / non-breaking hyphens; plain text is easier for API clients
    answer = answer.translate({0x202F: " ", 0x00A0: " ", 0x2009: " ", 0x2011: "-"})

    if not in_book or not answer:
        out = {"answer": config.NOT_IN_BOOK, "sources": []}
    else:
        answer, calcs = _apply_calculations(answer, data.get("calculations") or [])
        dbg["calculations"] = calcs
        used = []
        for u in data.get("used") or []:
            try:
                i = int(u)
            except (TypeError, ValueError):
                continue
            if 1 <= i <= len(chunks) and i not in used:
                used.append(i)
        if not used:  # the model forgot to cite: fall back to the best retrieved chunk
            used = [1]
        sources, boxes = [], []
        for i in used:
            s = _source(chunks[i - 1])
            if s not in sources:
                sources.append(s)
                boxes.append([])
            boxes[sources.index(s)] += chunks[i - 1].get("boxes", [])
        out = {"answer": answer, "sources": sources}
        # where each source is printed in the PDF, for the web page's highlights
        dbg["source_boxes"] = boxes

    dbg["timings_ms"]["total"] = round((time.perf_counter() - t0) * 1000)
    return {**out, "debug": dbg} if debug else out


__all__ = ["answer_question", "LLMError"]
