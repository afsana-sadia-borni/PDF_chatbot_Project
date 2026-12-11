# Machine Learning Essentials — PDF chatbot

A FastAPI chatbot that answers questions about the book *Machine_Learning_Essentials.pdf* (48 pages) **using only the book**. It reads tables row by row, can search figures, does the arithmetic in Python instead of the LLM, cites the section, page and table/figure it used, and says "I don't know" when the book has no answer.

```
POST /ask   {"question": "Loan tree: income above 40k, debt ratio 0.5. Approve?"}
→ {"answer": "No — reject. Income above 40k leads to 'Debt ratio above 0.45?'; 0.5 is above 0.45, so the tree says Reject.",
   "sources": [{"section": "7.1 Decision Trees", "page": 33, "type": "figure", "label": "Figure 7.1.1"}]}
```

## Contents
1. [What it does](#what-it-does)
2. [How it works (overview)](#how-it-works-overview)
3. [Tech stack](#tech-stack)
4. [Run it on your own computer](#run-it-on-your-own-computer)
5. [Using it](#using-it)
6. [Configuration](#configuration)
7. [Tests and evaluation](#tests-and-evaluation)
8. [Docker](#docker)
9. [Troubleshooting](#troubleshooting)
10. [Main choices (design details)](#main-choices)
11. [What does not work well yet](#what-does-not-work-well-yet)
12. [Project layout](#project-layout)

## What it does
* **Answers only from the book.** Each answer is built from passages retrieved from the PDF and lists them as sources (section, page, table/figure label).
* **Tables:** all 15 tables are rebuilt as real rows and columns, so a question like "which algorithm is slow to scale to big data?" finds the right row.
* **Figures:** the 18 figures (plots, trees, diagrams) have saved text descriptions, so facts that exist only in a figure, such as the loan decision tree or an AUC value, can be answered.
* **Calculations:** the LLM writes an expression, such as `40 + 2.1*70 - 1.5*5`, and Python computes the result. The answer shows the working.
* **"I don't know":** questions outside the book get a fixed "I don't know" with no sources, instead of an invented answer.
* **Web page:** chat, with the book in a side panel that opens when you want it. Clicking a source opens the page and highlights the passage. It also has saved chat history, a light/dark switch and image upload.
* **Image questions (optional):** attach a screenshot, for example of a figure. A vision model turns it into text, and the answer still comes only from the book.

## How it works (overview)
```
OFFLINE (once):  PDF ──► extract (tables, figures, formulas, boxes, sections, pages)
                     ──► chunks (154) ──► MiniLM embeddings ──► FAISS index (269 vectors)

ONLINE (/ask):   question ──► hybrid search: FAISS (meaning) + BM25 (exact words), fused with RRF
                          ──► top 6 chunks ──► too far from the book? ──► "I don't know" (no LLM call)
                          ──► LLM writes a JSON answer + which excerpts it used + any calculations
                          ──► Python does the maths ──► {"answer", "sources"}
```
The built index is committed in `data/processed/`, so you do **not** need to rebuild it to try the bot. Full diagrams are in [ARCHITECTURE.md](ARCHITECTURE.md), and the reasons for each choice are in [Main choices](#main-choices) below.

## Tech stack
| Part | Used |
|---|---|
| API server | FastAPI + Uvicorn, Pydantic validation |
| PDF reading | PyMuPDF (word positions, fonts and vector drawings, to rebuild tables, figures and formulas) |
| Embeddings | `all-MiniLM-L6-v2`, run with ONNX Runtime (no PyTorch needed) |
| Vector search | FAISS (`IndexFlatIP`, cosine on normalised vectors) |
| Keyword search | BM25 (written by hand in `app/retriever.py`), fused with FAISS by Reciprocal Rank Fusion |
| LLM | Any OpenAI-compatible endpoint. Default: Groq `openai/gpt-oss-120b` (free tier). Gemini and local Ollama also work |
| Vision (optional) | Groq `qwen/qwen3.8-27b`, only for images attached in the chat |
| Maths | Safe AST-based calculator (`app/calculator.py`), no `eval` |
| Front end | One HTML file (`static/index.html`), no build step, no external libraries |
| Tests | pytest (42 tests, no LLM needed) and an evaluation script with 30 questions |

## Run it on your own computer

### What you need
* **Python 3.10 or newer** (developed with 3.12). Check with `python3 --version`.
* **Git**.
* **An LLM API key.** The easiest is a free **Groq** key: sign up at https://console.groq.com, then go to *API Keys* → *Create API Key*. A Google Gemini key also works (https://aistudio.google.com/apikey). If you have a fast computer, you can use local Ollama instead, with no key.
* About 500 MB of disk space and an internet connection for the first start (to install packages and download the ~90 MB embedding model).

### Step 1: get the code
```bash
git clone <this-repo-url>
cd <repo-folder>
```

### Step 2: create a virtual environment and install packages
macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Windows (PowerShell):
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
If `pip install` is slow or times out, conda works too: `conda create -p ./.venv -c conda-forge python=3.12 pymupdf fastapi uvicorn faiss-cpu onnxruntime tokenizers numpy httpx python-dotenv pytest`, then `conda activate ./.venv`.

### Step 3: add your API key
```bash
cp .env.example .env          # Windows: copy .env.example .env
```
Open `.env` and replace `your-groq-key-here` with your key. Only these three lines are needed for Groq:
```
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=gsk_...your key...
LLM_MODEL=openai/gpt-oss-120b
```
To use Gemini or Ollama instead, comment these out and uncomment Option B or C in `.env`. `.env` is in `.gitignore`, so your key is never committed.

### Step 4 (optional): rebuild the index from the PDF
The index is already in the repo. Run this only if you change the extraction or chunking code, or want to check that the build works (~30 s):
```bash
python -m ingest.build_index
```

### Step 5: start the server
```bash
uvicorn app.main:app --port 8000
```
On the first start the embedding model is downloaded from Hugging Face into `data/models/`. After that it starts in a few seconds. Then:
* open **http://localhost:8000** in a browser for the web page, or
* check that it is healthy: http://localhost:8000/health should show `"index": "ok"` and your model name.

## Using it

### Web page
Open http://localhost:8000. Type a question or click one of the example questions. The answer appears with coloured source chips. The book stays closed until you open it with **Open book** (top right), or click a source chip, a chapter or the cover. Clicking a chip opens that page with the passage highlighted. The sun/moon button switches between light and dark.

**Chat history** is saved in the browser and on the server (`data/history/chats.json`, not committed). Opening the page at another address, such as `127.0.0.1:8000` instead of `localhost:8000`, or in another browser, still shows your chats. Use the attach button, paste, or drag and drop to attach an image (this needs `VISION_MODEL` set in `.env`).

### API
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Which algorithm is slow to scale to big data according to Table A.1.1?"}'
```
| Endpoint | What it does |
|---|---|
| `POST /ask` | `{"question": "..."}` (and optionally `"image": "data:image/png;base64,..."`) → `{"answer", "sources"}` |
| `POST /ask/debug` | Same, plus retrieved chunks, scores, calculations, timings and token usage |
| `GET /health` | Index status and configured models |
| `GET /chats`, `PUT /chats` | Load and save the web page's chat history |
| `GET /docs` | Interactive Swagger UI to try the API from the browser |
| `GET /book/info`, `/book/page/N.png`, `/book/file` | Used by the book viewer |

Example questions to try:
* "What is data leakage, and what classic example does the book give?" (text)
* "Which algorithms are slow to scale to big data?" (table)
* "Loan tree: income above 40k, debt ratio 0.5. Approve?" (figure)
* "House-price model: 70 m², 5 years old. Price?" (calculation)
* "What is the default learning rate of XGBoost?" (not in the book → "I don't know")

## Configuration
All settings are environment variables, read from `.env`. See `.env.example` for the full list.
| Variable | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | local Ollama | Which LLM answers the questions |
| `VISION_MODEL` | empty (off) | Model that reads attached images. Uses the same URL/key unless `VISION_BASE_URL` / `VISION_API_KEY` are set |
| `TOP_K` | 6 | Number of chunks given to the LLM |
| `MIN_SIMILARITY` | 0.20 | Below this, the answer is "I don't know" without calling the LLM |
| `LLM_TIMEOUT`, `LLM_RETRIES` | 300 s, 3 | Timeout and retries on HTTP 429/5xx |
| `PDF_PATH` | `data/Machine_Learning_Essentials.pdf` | The book to index |

## Tests and evaluation
```bash
pytest -q                      # 42 tests: extraction, chunking, retrieval, calculator, API errors, chat history. No LLM or key needed
python -m tests.retrieval_eval # how often the right chunk is retrieved (no LLM needed)
python -m tests.run_eval       # the 30 test questions through the full pipeline (needs the LLM key)
```
The results and a discussion of each failure are in [TEST_REPORT.md](TEST_REPORT.md).

## Docker
```bash
docker build -t ml-chatbot .
docker run -p 8000:8000 --env-file .env -v "$(pwd)/data/history:/app/data/history" ml-chatbot
```
The image installs the requirements, downloads the embedding model and builds the index during `docker build`. Then open http://localhost:8000. The API key is passed at run time with `--env-file`, so it is not stored in the image. The `-v` option keeps the chat history in `data/history/` on your computer, so it survives when the container is removed or rebuilt. Without it, the history is lost with the container. After changing the code, run `docker build` again: a running container still has the old code.

## Troubleshooting
| Problem | Fix |
|---|---|
| `502 llm_unavailable` | The LLM key is wrong or missing, or the free-tier rate limit was hit. Check `.env`, then wait a minute (Groq free tier allows about 3 questions per minute for this model). |
| `503 index_missing` | Run `python -m ingest.build_index`. |
| The first start hangs | The embedding model (~90 MB) is downloading. If Hugging Face is blocked, set `HF_ENDPOINT` to a mirror in `.env`. |
| Image upload gives an error | Set `VISION_MODEL` in `.env` (for example `qwen/qwen3.8-27b` on Groq, or `gemini-2.0-flash` on Gemini). |
| `ModuleNotFoundError` | The virtual environment is not active. Run `source .venv/bin/activate` (or the Windows command above). |
| Old chats are missing | Open the same address you used before (`localhost` and `127.0.0.1` are different to the browser). With Docker, use the `-v` option above. |
| Port 8000 is already in use | Start on another port: `uvicorn app.main:app --port 8001`. |

**Models used for the reported results:** LLM = Groq `openai/gpt-oss-120b`. Embeddings = `all-MiniLM-L6-v2` with ONNX Runtime. Figure descriptions were written once with a vision model and are committed in `data/figure_descriptions.json`, so **no vision model is needed for text questions**.

## Main choices

### 1. Extraction: read the layout, not just the text
`ingest/extract.py` uses PyMuPDF's word coordinates, fonts and vector drawings, because every failure in the brief is a layout problem:

| Content | Problem with plain text | What the extractor does |
|---|---|---|
| **Tables** (15) | Booktabs tables have only horizontal rules; cells wrap over several lines, so plain text mixes rows. | Finds the caption `Table X.Y.Z.`, takes the rules under it as the table region, then rebuilds the grid from word positions: **columns** = x-ranges where no body word sits (≥5 pt gaps); **rows** = a line starts a new row when its first column is filled and at least half the columns are filled, otherwise it is a wrapped continuation (`Linear / logistic re-` + `gression`). Header phrases go to the column they overlap most. A column with an empty header that is mostly empty is a justified-text gap and is merged (`Radial basis func-tion`). The confusion matrix (one short rule, rotated "Actual" label) has its own fallback. |
| **Figures** (18) | They are vector drawings; the "text" is tick numbers and scattered labels with no structure (the loan tree's yes/no branches are lost). | The region between the last body-text line and the `Figure X.Y.Z.` caption is cut out, so tick labels do not pollute the text. Its words are kept, the region is rendered to PNG, and a saved **vision-model description** is attached (see below). |
| **Formulas** (4 numbered) | Fractions are drawn with a bar, exponents are raised small text. | Lines with an equation number `(2.2.1)` are rebuilt: spans above/below the fraction bar become `(numerator) / (denominator)`, raised small spans become `^( )` → `sigmoid(z) = (1) / (1 + e^(−z))`. |
| **Boxes** | Definitions, worked examples, key ideas and summaries are filled rectangles; a page break can split one. | Lines inside the same rectangle form one element; a box continued on the next page is merged back. |
| **Page furniture** | Running headers and page numbers. | Removed by position. Cover and table of contents are skipped. |

Every element keeps **chapter, section and PDF page**. A table or figure gets its section from its own number (Figure 3.4.1 → "3.4 The Bias–Variance Trade-off"), because figures float to the next page.

I checked the output by printing all 15 tables, all formulas and all figure crops (`data/processed/elements.json`, `data/processed/figures/`, `data/processed/tables/`). `tests/test_api.py` locks in the important cases.

### 2. Figures become searchable text
For each figure the chunk text is: **caption + vision description + words printed inside the figure**. The descriptions (`data/figure_descriptions.json`) were written by a vision-capable model (Claude) looking at the rendered PNGs, with instructions to describe only what is visible: axis ranges, curve labels, values, and for diagrams every path as explicit rules. Example (Figure 7.1.1): *"(3) income > 40k AND debt ratio > 0.45 → Reject. (4) income > 40k AND debt ratio ≤ 0.45 → Approve."* This is what lets the bot answer questions whose facts exist only in a figure (AUC 0.95 vs 0.86, the fitted line ŷ = 1.91x + 3.43, early stop near epoch 76). `python -m ingest.describe_figures` regenerates them with any OpenAI-compatible vision model (e.g. Gemini).

### 3. Chunking — target 180 words, never split a unit
* **Atomic units are never cut:** each table, each figure, each worked example, each chapter summary, and a definition box together with its formula.
* A display formula is attached to the sentence that introduces it ("…the model is simply a straight line:" + Formula 3.1.1).
* Short paragraphs, definitions and key ideas of the **same section** are packed together up to **180 words**; chunks never cross a section.
* **Why 180 words:** the embedding model only reads 256 word-pieces (≈ 190 English words); longer text is silently cut off in the vector. 180 words is also about 2–4 definitions: small enough for a precise citation, big enough to keep a definition with its explanation.
* **Multi-vector chunks:** a long unit cannot be split, but its *vector* can. A table gets one vector for caption + header and **one per row** ("Table A.1.1: Algorithm = Kernel SVM; Scales to big data = slow; …"), all pointing to the same chunk. Long text chunks get overlapping 150-word windows. A chunk's score is the best score of its vectors.

Result: 154 chunks (93 text, 15 table, 18 figure, 10 worked examples, 9 summaries, 9 exercise sets), 269 vectors.

### 4. Search — hybrid dense + BM25
`app/retriever.py`: FAISS (cosine on normalised MiniLM vectors) **plus** BM25 (written out in ~30 lines), fused with Reciprocal Rank Fusion. Dense search handles paraphrase ("slow to scale to big data" ↔ "Scales to big data: slow"); BM25 handles exact tokens the embedding blurs: numbers, labels, rare words ("0.45", "lasso"). Two extras: a question that names "Table 3.5.1" gets that chunk directly, and if a top text chunk says "(Figure 7.1.1)" the figure chunk is added too. Retrieval alone puts the right evidence at rank 1 for 24/25 in-book test questions and in the top 6 for 25/25 (`python -m tests.retrieval_eval`).

### 5. Answering — one LLM call, JSON out
`app/qa.py` sends the top 6 chunks (numbered, each tagged with label, section and page) and asks for JSON `{in_book, answer, calculations[], used[]}`. The system prompt says: use only the excerpts; if the question assumes something false, say so and give what the book says; read table rows exactly; apply decision rules step by step; never do arithmetic. **Sources** are built from the excerpts the model says it `used`, so each answer cites only what it relied on.

### 6. Maths in Python, not in the LLM
For a calculation the LLM only writes an expression using the book's formula/model and puts `{{c1}}` in its answer, e.g. `40 + 2.1*70 - 1.5*5`. `app/calculator.py` evaluates it with a whitelist-based AST walker (numbers, + − × ÷ **, exp, log, sqrt; no names, no `eval`) and the result is put into the answer, followed by the working:

```
Working (arithmetic done in Python):
- predicted price ($1000): 40 + 2.1 × 70 - 1.5 × 5 = 179.5
```

### 7. "I don't know"
Two layers. (1) **Gate:** if even the best chunk is far from the question (cosine < 0.20, e.g. "capital of France" scores 0.12, real questions score 0.4+), the answer is `I don't know. The book does not cover this.` with empty sources and **no LLM call**. (2) **LLM:** ML questions the book does not cover (BERT, XGBoost defaults, who invented SVMs) are close in vector space, so the prompt makes the model set `in_book: false` when the excerpts don't contain the answer; the API then returns the same fixed message and `sources: []`.

### 8. API and errors
| Case | Response |
|---|---|
| Empty / whitespace / missing / >1000-char question, bad JSON | `422 {"error": "invalid_request", "detail": "question must not be empty"}` |
| LLM unreachable, timeout, bad key, non-JSON reply | `502 {"error": "llm_unavailable", ...}` (retries 429/5xx twice first) |
| Index missing or unreadable | `503 {"error": "index_missing" / "index_unreadable", ...}` — the server still starts |
| Image that is not a PNG/JPEG/WebP/GIF data URL, broken, or > 4 MB | `422 {"error": "invalid_request", "detail": "image is too large (max 4 MB)"}` |
| Vision model fails or is switched off (`VISION_MODEL` empty) | `502 {"error": "llm_unavailable", "detail": "The attached image could not be read ..."}` |
| PDF missing or unreadable at build time | `build_index` exits with a clear message |

### 9. Image questions (extra)
`/ask` also accepts an optional `"image"` (a base64 data URL), next to `"question"`; the required contract with only `{"question"}` is unchanged. The image is never treated as evidence. A vision model first turns it into text: it transcribes words, numbers and formulas, and describes the diagram. That text is added to the search query, and it goes into the prompt marked as *part of the question, not a book excerpt*. Answers and sources therefore still come only from the book. For example, a screenshot of the loan tree with "income 50k, debt ratio 0.5?" retrieves Figure 7.1.1 and answers Reject. An image with no text at all also works. The web page shrinks images to at most 1600 px before sending them.

### 10. Web page: chat next to the book
`static/index.html` is one file with no build step and no external libraries. Three panes:
* **Book viewer** (right). The server renders each PDF page to PNG with PyMuPDF (`GET /book/page/N.png`). Pages load lazily as you scroll. The viewer has page navigation, zoom, download, and a Contents panel built from the PDF outline (numbered from the extracted headings).
* **Highlights.** During extraction every element records where it is printed (`boxes`: page + rectangle in PDF points), and each chunk keeps the union per page. `/ask/debug` returns these boxes for the sources. The page then draws a coloured box, labelled e.g. "Figure 7.1.1", over the cited passage and scrolls to it. A new answer jumps there automatically. Clicking a source chip, or a "Table 3.5.1" / "page 33" mention in the answer text, does the same.
* **Chat** (centre). The welcome screen shows the cover, book statistics, example questions and the chapters. Answers are set in the book's serif font, with the Python working, coloured source chips, an "I don't know" style and image attach/paste/drop.
* **History** (left). Chats are saved in the browser's `localStorage` and copied to the server (`GET/PUT /chats`, `data/history/chats.json`), because `localStorage` belongs to one exact address. New chat, search, delete and grouping by date.
* The book panel is closed at start and opens only when the user asks. Light/dark switch (follows the system until changed), and a mobile layout (the book opens full screen).

## What does not work well yet
* **Groq free-tier rate limit.** The free tier allows 8 000 tokens/minute for `gpt-oss-120b`, and one question uses ~2 500, so only about 3 questions per minute. The client waits as long as Groq asks and retries (up to 3 times); beyond that `/ask` returns `502 llm_unavailable`. In my first evaluation run, before this retry logic existed, 12 of 30 questions failed with HTTP 429.
* **Local LLM on a slow machine.** I developed on a low-power dual-core laptop where Ollama ran at ~3 tokens/s, so one answer took more than 15 minutes. The tool therefore needs a hosted LLM (Groq/Gemini free tier) or a faster machine.
* **Figure understanding depends on the saved descriptions.** If a figure detail is not in its description (for example the exact y-value of a curve at some x), the bot cannot answer it. The descriptions were checked by eye, but values read off a plot are approximate ("about epoch 76").
* **Not-in-book questions near the book's topics** rely on the LLM's honesty (only clearly off-topic ones are caught by the gate). See TEST_REPORT.md for how often this works.
* **Table extraction is tuned to this book's layout** (booktabs rules, left-aligned cells). A PDF with ruled grids or multi-page tables would need more cases.
* **Hyphenation** at line ends is guessed: `long-term` in Table 1.3.1 comes out as `longterm`, `gradient-descent` as `gradientdescent`.
* Unnumbered inline maths (e.g. `R²` written as `R2`) is kept as plain text.
* No conversation memory in the answers: each `/ask` is independent, so a follow-up like "and for 6 years?" is not understood. Saved chats are only for showing history again.
* Image questions cost one more LLM call (~1.5 s), and how well they work depends on the vision model reading small text correctly.

## Project layout
```
app/        main.py (FastAPI) · qa.py (pipeline + prompt) · retriever.py (FAISS + BM25) ·
            embedder.py (MiniLM via ONNX) · calculator.py · llm.py · config.py · models.py
ingest/     extract.py (PDF → elements) · chunk.py · build_index.py · describe_figures.py
data/       the PDF · figure_descriptions.json · processed/ (elements, chunks, FAISS index, figure/table PNGs)
static/     index.html (web page: chat + book viewer with highlights + history sidebar)
tests/      test_api.py (pytest) · eval_questions.json · run_eval.py · retrieval_eval.py · eval_results.json
```
See ARCHITECTURE.md, TEST_REPORT.md and AI_USAGE.md.
