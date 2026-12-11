"""One command to go from PDF to a searchable index:

    python -m ingest.build_index

  1. extract  : PDF -> elements (text, tables, figures, formulas)  -> data/processed/elements.json
  2. chunk    : elements -> chunks                                    -> data/processed/chunks.json
  3. embed    : every chunk's search texts -> MiniLM vectors           -> data/processed/index.faiss
"""
import json
import sys
import time

import faiss
import numpy as np

from app import config
from app.embedder import get_embedder
from ingest import chunk, extract


def main() -> None:
    if not config.PDF_PATH.exists():
        sys.exit(f"PDF not found: {config.PDF_PATH}")
    t = time.time()
    try:
        elements = extract.extract(config.PDF_PATH)
    except Exception as e:  # corrupt / unreadable PDF
        sys.exit(f"Could not read the PDF {config.PDF_PATH}: {e}")
    extract.save(elements, config.PROCESSED_DIR / "elements.json")
    print(f"[1/3] extracted {len(elements)} elements in {time.time() - t:.1f}s")

    chunks = chunk.run()
    print(f"[2/3] built {len(chunks)} chunks")

    texts, owner = [], []
    for c in chunks:
        header = f"{c['section']}. "
        for s in c["search_texts"]:
            texts.append(header + s)
            owner.append(c["id"])
    t = time.time()
    vecs = get_embedder().encode(texts)
    index = faiss.IndexFlatIP(vecs.shape[1])  # vectors are L2-normalised -> inner product = cosine
    index.add(vecs)
    faiss.write_index(index, str(config.INDEX_PATH))
    np.save(config.PROCESSED_DIR / "vector_owner.npy", np.array(owner, dtype=np.int32))
    print(f"[3/3] embedded {len(texts)} search texts for {len(chunks)} chunks in {time.time() - t:.1f}s")
    (config.PROCESSED_DIR / "build_info.json").write_text(json.dumps({
        "pdf": config.PDF_PATH.name, "elements": len(elements), "chunks": len(chunks),
        "vectors": len(texts), "embed_model": config.EMBED_MODEL,
    }, indent=1))


if __name__ == "__main__":
    main()
