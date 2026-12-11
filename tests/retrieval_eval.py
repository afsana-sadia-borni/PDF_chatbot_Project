"""Retrieval-only evaluation (no LLM needed): is the right evidence in the top-k?

    python -m tests.retrieval_eval
"""
import json
from pathlib import Path

from app import config
from app.retriever import get_retriever

qs = json.loads((Path(__file__).parent / "eval_questions.json").read_text())
r = get_retriever()
hit1 = hitk = n = 0
for q in qs:
    res, best = r.search(q["question"], k=config.TOP_K)
    if q.get("not_in_book"):
        gate = "gated (LLM not called)" if best < config.MIN_SIMILARITY else "goes to LLM"
        print(f"{q['id']:3s} best_sim={best:.3f}  {gate:24s} {q['question'][:60]}")
        continue
    n += 1
    pages, labels = set(q.get("pages", [])), set(q.get("labels", []))
    ranks = [i for i, c in enumerate(res) if c["page"] in pages or c["label"] in labels]
    rank = ranks[0] + 1 if ranks else None
    hit1 += rank == 1
    hitk += rank is not None
    top = ", ".join(f"{c['label'] or c['kind']} p{c['page']}" for c in res[:3])
    print(f"{q['id']:3s} best_sim={best:.3f}  rank={rank}  top3=[{top}]")
print(f"\nin-book questions: {n}   hit@1 = {hit1}/{n}   hit@{config.TOP_K} = {hitk}/{n}")
