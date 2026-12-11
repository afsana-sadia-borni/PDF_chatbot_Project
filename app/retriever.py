"""Hybrid retrieval: dense (FAISS + MiniLM) + lexical (BM25), fused with RRF.

Why hybrid? Dense vectors are good at paraphrases ("slow to scale" ~ "scales
to big data: slow"), BM25 is good at exact tokens the embedding model blurs:
numbers, labels and rare words ("0.45", "Table 3.5.1", "lasso"). Reciprocal
Rank Fusion combines the two rankings without having to calibrate their very
different score scales.

Two cheap extras:
  * label lookup  - a question that names "Table 3.5.1" / "Figure 7.1.1" gets
                    that chunk directly;
  * cross-refs    - if a retrieved text chunk says "(Figure 7.1.1)", the
                    figure chunk is pulled in too, so the LLM sees it.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache

import faiss
import numpy as np

from app import config
from app.embedder import get_embedder

TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")
STOP = set("""a an the of to in on for and or is are was were be by with as at it its this that these those
what which who whom how why when where does do did can could would should will shall may might
than then there their from into about over under not no yes if so such any all each per i you we
""".split())
LABEL_Q = re.compile(r"\b(table|figure|fig\.?)\s*([a-z0-9]+\.\d+\.\d+)", re.I)


def tokenize(text: str) -> list[str]:
    out = []
    for t in TOKEN.findall(text.lower().replace("-", " ")):
        if t in STOP:
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]  # crude plural folding: "neighbours" -> "neighbour"
        out.append(t)
    return out


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75) - small enough to write out instead of importing."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.len.mean())
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(len(self.tf), dtype=np.float32)
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t)
                if f:
                    s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


class Retriever:
    def __init__(self):
        if not config.CHUNKS_PATH.exists() or not config.INDEX_PATH.exists():
            raise FileNotFoundError("Index not built. Run: python -m ingest.build_index")
        self.chunks: list[dict] = json.loads(config.CHUNKS_PATH.read_text())
        self.index = faiss.read_index(str(config.INDEX_PATH))
        self.owner = np.load(config.PROCESSED_DIR / "vector_owner.npy")
        self.bm25 = BM25([tokenize(f"{c['section']} {c['label']} {c['text']}") for c in self.chunks])
        self.by_label = {c["label"].lower(): c["id"] for c in self.chunks if c["type"] in ("table", "figure")}
        self.embedder = get_embedder()

    def search(self, question: str, k: int = config.TOP_K) -> tuple[list[dict], float]:
        """Return (top chunks with scores, best dense cosine similarity)."""
        n = len(self.chunks)
        qv = self.embedder.encode([question])
        sims, idx = self.index.search(qv, min(60, self.index.ntotal))
        dense = np.full(n, -1.0, dtype=np.float32)
        for s, i in zip(sims[0], idx[0]):
            cid = self.owner[i]
            dense[cid] = max(dense[cid], s)  # multi-vector: chunk score = best of its vectors
        lex = self.bm25.scores(tokenize(question))

        dense_rank = {cid: r for r, cid in enumerate(np.argsort(-dense))}
        lex_rank = {cid: r for r, cid in enumerate(np.argsort(-lex))}
        fused = np.array([1 / (60 + dense_rank[i]) + (1 / (60 + lex_rank[i]) if lex[i] > 0 else 0) for i in range(n)])

        order = list(np.argsort(-fused))
        for kind, num in LABEL_Q.findall(question):
            key = f"{'figure' if kind.lower().startswith('fig') else 'table'} {num}".lower()
            if key in self.by_label:
                cid = self.by_label[key]
                order.remove(cid)
                order.insert(0, cid)

        picked = order[:k]
        # pull in tables/figures that the top text chunks point to
        for cid in list(picked[:3]):
            for ref in self.chunks[cid]["refs"]:
                rid = self.by_label.get(ref.lower())
                if rid is not None and rid not in picked and len(picked) < k + 2:
                    picked.append(rid)

        results = []
        for cid in picked:
            c = dict(self.chunks[cid])
            c["dense"] = round(float(dense[cid]), 4)
            c["bm25"] = round(float(lex[cid]), 3)
            c["fused"] = round(float(fused[cid]), 5)
            results.append(c)
        return results, float(dense.max())


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()
