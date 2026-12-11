# Architecture

Two pipelines: an **offline** one that turns the PDF into a searchable index (run once, `python -m ingest.build_index`), and an **online** one that turns a question into an answer (`POST /ask`).

## 1. PDF → chunks → index (offline)

```
Machine_Learning_Essentials.pdf
        │
        │  PyMuPDF: words + positions + fonts, vector drawings (rules, boxes, fraction bars)
        ▼
┌──────────────────────── ingest/extract.py ────────────────────────┐
│ remove running header / page number, skip cover + contents         │
│                                                                    │
│ "Table X.Y.Z." caption ─► rules below it ─► grid from word x/y ──► table   (15)
│ "Figure X.Y.Z." caption ─► region above it ─► PNG + inner words ─► figure  (18)
│ line ending "(2.2.1)" ─► split at fraction bar, raise superscripts ► formula (4)
│ filled rectangle ─► one element (definition / worked example / key idea / summary)
│ remaining lines ─► paragraphs (new one at bold lead-in or big gap)  │
│ font size 24.8 / 14.3 ─► chapter / section headings                 │
│ merge pieces split by page breaks                                    │
└───────────────────────────────┬────────────────────────────────────┘
                                │ elements.json  (each: kind, text, page, section, label, caption)
                                ▼
┌──────────────────────── ingest/chunk.py ──────────────────────────┐
│ formula → glued to the sentence before it                          │
│ table, figure, worked example, summary → own chunk (never split)   │
│ figure text = caption + saved vision description + inner words    │
│              (data/figure_descriptions.json)                        │
│ paragraphs / definitions of one section → packed up to 180 words   │
│ search texts: table = header + one per row; long text = windows    │
└───────────────────────────────┬────────────────────────────────────┘
                                │ chunks.json (154 chunks)
                                ▼
┌──────────────────────── ingest/build_index.py ────────────────────┐
│ "section. search text" ─► all-MiniLM-L6-v2 (ONNX) ─► 384-d unit vector
│ 269 vectors ─► FAISS IndexFlatIP   + vector→chunk map                │
└────────────────────────────────────────────────────────────────────┘
```

## 2. Question → answer (online)

```
POST /ask {"question": "...", "image": "data:image/...;base64,..." (optional)}
        │  pydantic check: question or image given, ≤ 1000 chars,
        │  image = PNG/JPEG/WebP/GIF data URL ≤ 4 MB           ──► 422 if bad
        ▼
[only if an image is attached]
app/llm.py describe_image ─► vision model (Groq qwen/qwen3.8-27b) ──► 502 if it fails
   "transcribe text/formulas, describe the diagram, do not answer"
   ─► image text is appended to the search query, and passed to the answer
      prompt as part of the QUESTION (never as an excerpt or a source)
        ▼
app/retriever.py
   dense:  embed question ─► FAISS top 60 vectors ─► best score per chunk
   lexical: BM25 over chunk text
   fuse:   Reciprocal Rank Fusion  (+ direct hit if the question names "Table 3.5.1")
   expand: add tables/figures referenced by the top text chunks
        │  top 6 chunks, best similarity
        ▼
gate: best similarity < 0.20 ? ──yes──► "I don't know. The book does not cover this."  sources: []
        │ no
        ▼
app/qa.py  ─► LLM (Groq / Gemini / Ollama, JSON mode)                ──► 502 if LLM fails
   input : numbered excerpts "[1] (Table A.1.1 | section … | page 47) …" + question
   output: {"in_book": true,
            "answer": "… {{c1}} …",
            "calculations": [{"id": "c1", "expression": "40 + 2.1*70 - 1.5*5"}],
            "used": [1]}
        │
        ├─ in_book false ─► "I don't know …", sources: []
        ├─ calculations ─► app/calculator.py (safe AST evaluator) ─► fill {{c1}}, append "Working"
        └─ used [1] ─► sources [{"section", "page", "type", "label"}] of those excerpts
        ▼
{"answer": "...", "sources": [...]}
```

## Files

| File | Role |
|---|---|
| `ingest/extract.py` | layout-aware extraction (tables, figures, formulas, boxes, sections, pages); records where each element is printed, used for highlights |
| `ingest/chunk.py` | chunking rules and multi-vector search texts |
| `ingest/build_index.py` | runs extract → chunk → embed → FAISS |
| `ingest/describe_figures.py` | optional: regenerate figure descriptions with a vision model |
| `app/embedder.py` | MiniLM through ONNX Runtime (tokenize → transformer → mean-pool → normalise) |
| `app/retriever.py` | FAISS + BM25 + RRF, label lookup, cross-reference expansion |
| `app/qa.py` | prompt, gate, LLM call, calculations, sources |
| `app/calculator.py` | whitelist arithmetic evaluator |
| `app/llm.py` | OpenAI-compatible client (native API for Ollama), retries, `describe_image` for attached images |
| `app/main.py` | FastAPI routes, validation and error handling, static web page, book viewer endpoints (`/book/info`, `/book/page/N.png`, `/book/file`), chat history (`GET/PUT /chats`) |
| `app/models.py` | request/response models; question and image validation |
| `static/index.html` | web page: chat, book viewer (rendered pages, contents, highlights of cited passages), history sidebar (localStorage + server copy), light/dark switch, image attach/paste/drop |
