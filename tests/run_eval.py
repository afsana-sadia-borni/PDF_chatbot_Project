"""Run the evaluation set against the real pipeline (needs a working LLM).

    python -m tests.run_eval                 # all questions
    python -m tests.run_eval F1 C1           # only these ids

Automatic grading (then checked by hand in TEST_REPORT.md):
  * answer  : every group in "must" has at least one alternative in the answer
              (case-insensitive) and nothing from "must_not" appears;
              for not_in_book questions the answer must be the "I don't know"
              message and sources must be empty.
  * sources : at least one returned source has an expected page or label.
Results -> tests/eval_results.json
"""
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from app import config
from app.llm import LLMError
from app.qa import answer_question

HERE = Path(__file__).parent


def has(text: str, alt: str) -> bool:
    """Case-insensitive match; short words must match as whole words ("no" must not match "not")."""
    alt = alt.lower()
    if len(alt) <= 3 and alt.isalpha():
        return re.search(rf"\b{re.escape(alt)}\b", text) is not None
    return alt in text


def grade(q: dict, res: dict) -> tuple[bool, bool]:
    ans = res["answer"].lower()
    if ans.startswith("llm error"):
        return False, False
    if q.get("not_in_book"):
        ok = ans.startswith("i don't know") and not res["sources"]
        return ok, ok
    answer_ok = (not ans.startswith("i don't know")
                 and all(any(has(ans, alt) for alt in group) for group in q.get("must", []))
                 and not any(has(ans, bad) for bad in q.get("must_not", [])))
    pages, labels = set(q.get("pages", [])), set(q.get("labels", []))
    source_ok = any(s["page"] in pages or s["label"] in labels for s in res["sources"])
    return answer_ok, source_ok


def main(ids: list[str]) -> None:
    qs = json.loads((HERE / "eval_questions.json").read_text())
    if ids:
        qs = [q for q in qs if q["id"] in ids]
    out = []
    for q in qs:
        t = time.time()
        try:
            res = answer_question(q["question"], debug=True)
        except LLMError as e:
            res = {"answer": f"LLM ERROR: {e}", "sources": [], "debug": {}}
        a_ok, s_ok = grade(q, res)
        row = {
            "id": q["id"], "category": q["category"], "question": q["question"], "expected": q["expected"],
            "answer": res["answer"], "sources": res["sources"], "answer_ok": a_ok, "source_ok": s_ok,
            "seconds": round(time.time() - t, 1),
            "retrieved": [f"{r['label'] or r['type']} p{r['page']}" for r in res.get("debug", {}).get("retrieved", [])],
            "calculations": res.get("debug", {}).get("calculations"),
            "usage": res.get("debug", {}).get("usage"),
        }
        out.append(row)
        mark = "PASS" if a_ok and s_ok else ("ANSWER-OK/SOURCE-MISS" if a_ok else "FAIL")
        print(f"[{mark:20s}] {q['id']:3s} {q['question'][:70]}\n    -> {res['answer'][:220]!r}\n    sources={[(s['label'] or s['type'], s['page']) for s in res['sources']]}")

    by = defaultdict(lambda: [0, 0, 0])
    for r in out:
        by[r["category"]][0] += 1
        by[r["category"]][1] += r["answer_ok"]
        by[r["category"]][2] += r["answer_ok"] and r["source_ok"]
    print("\ncategory        n  answer-correct  answer+source-correct")
    for c, (n, a, s) in by.items():
        print(f"{c:14s} {n:2d}  {a:2d}/{n}            {s:2d}/{n}")
    tot = len(out)
    print(f"TOTAL          {tot:2d}  {sum(r['answer_ok'] for r in out):2d}/{tot}            "
          f"{sum(r['answer_ok'] and r['source_ok'] for r in out):2d}/{tot}   model={config.LLM_MODEL}")
    path = HERE / ("eval_results.json" if not ids else "eval_results_partial.json")
    path.write_text(json.dumps({"model": config.LLM_MODEL, "results": out}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1:])
