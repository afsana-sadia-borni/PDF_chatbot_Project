"""FastAPI app.

POST /ask          -> {"answer": str, "sources": [{section, page, type, label}]}   (the required contract)
                      body: {"question": str} plus an optional "image" (data URL) for image questions
POST /ask/debug    -> same + retrieved chunks, scores, calculations, timings, token usage
GET  /health       -> index / LLM configuration status
GET  /book/info    -> page count, page size, table of contents (for the web page's PDF viewer)
GET  /book/page/N.png?scale=1.5 -> page N rendered as an image
GET  /book/file    -> the PDF itself
GET  /chats        -> saved chat history of the web page
PUT  /chats        -> replace the saved chat history (the web page calls this after each change)
GET  /             -> small web page (static/index.html)
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from contextlib import asynccontextmanager

from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app import config
from app.llm import LLMError, VisionError
from app.models import AskDebugResponse, AskRequest, AskResponse
from app.qa import answer_question
from app.retriever import get_retriever

log = logging.getLogger("pdf-chatbot")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the index and the embedding model once, so the first question is fast
    and a missing/broken index is reported at start-up, not on the first request."""
    try:
        log.info("Index loaded: %d chunks", len(get_retriever().chunks))
    except Exception as e:  # keep the server up; /ask will return a clear 503
        log.error("Index not available: %s", e)
    yield


app = FastAPI(title="Machine Learning Essentials - PDF chatbot", version="1.0", lifespan=lifespan)

if config.FIGURE_IMG_DIR.exists():
    app.mount("/assets/figures", StaticFiles(directory=config.FIGURE_IMG_DIR), name="figures")
if config.TABLE_IMG_DIR.exists():
    app.mount("/assets/tables", StaticFiles(directory=config.TABLE_IMG_DIR), name="tables")


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    msgs = []
    for err in exc.errors():
        msg = err.get("msg", "invalid input")
        msgs.append(msg.removeprefix("Value error, "))
    return JSONResponse(status_code=422, content={"error": "invalid_request", "detail": "; ".join(msgs)})


def _llm_error_detail(e: LLMError) -> str:
    if isinstance(e, VisionError):
        if "switched off" in str(e):
            return str(e)
        return "The attached image could not be read right now. Please try again."
    return "The language model could not answer right now. Please try again."


def _ask(question: str, debug: bool, image: str | None = None):
    try:
        get_retriever()
    except FileNotFoundError as e:
        return JSONResponse(status_code=503, content={"error": "index_missing", "detail": str(e)})
    except Exception as e:  # corrupt index / unreadable files
        log.exception("index load failed")
        return JSONResponse(status_code=503, content={"error": "index_unreadable", "detail": str(e)})
    t = time.perf_counter()
    try:
        result = answer_question(question, debug=debug, image=image)
    except LLMError as e:
        log.error("LLM error: %s", e)
        return JSONResponse(status_code=502, content={
            "error": "llm_unavailable",
            "detail": _llm_error_detail(e),
            "reason": str(e)[:300],
        })
    log.info("answered in %.1fs: %r%s", time.perf_counter() - t, question[:80], " (+image)" if image else "")
    return result


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    return _ask(req.question, debug=False, image=req.image)


@app.post("/ask/debug", response_model=AskDebugResponse)
def ask_debug(req: AskRequest):
    return _ask(req.question, debug=True, image=req.image)


@app.get("/health")
def health():
    status = {"llm_model": config.LLM_MODEL, "llm_base_url": config.LLM_BASE_URL,
              "vision_model": config.VISION_MODEL or None}
    try:
        status["chunks"] = len(get_retriever().chunks)
        status["index"] = "ok"
    except Exception as e:
        status["index"] = f"error: {e}"
    return status


# ------------------------------------------------------------ PDF viewer
@lru_cache(maxsize=1)
def _book():
    import pymupdf
    if not config.PDF_PATH.exists():
        raise HTTPException(404, "PDF not found")
    return pymupdf.open(config.PDF_PATH)


@app.get("/book/info")
def book_info():
    doc = _book()
    rect = doc[0].rect
    # the PDF's outline has bare titles; take the numbered form ("7.1 Decision Trees") from the extracted headings
    numbered = {}
    try:
        for e in json.loads((config.PROCESSED_DIR / "elements.json").read_text()):
            if e["kind"] == "heading":
                full = " ".join(e["text"].split())
                m = re.match(r"^((?:\d+|[A-Z])(?:\.\d+)*) (.+)$", full)
                if m:
                    numbered.setdefault((m.group(2).lower(), e["page"]), full)
    except (OSError, ValueError, KeyError):
        pass
    toc = []
    for lvl, title, page in doc.get_toc():
        full = numbered.get((" ".join(title.split()).lower(), page), title)
        toc.append({"level": lvl, "title": full, "page": page})
    # where every table / figure / equation is printed, so labels in answers can be clicked
    labels, counts = {}, {"table": 0, "figure": 0, "formula": 0}
    try:
        for e in json.loads((config.PROCESSED_DIR / "elements.json").read_text()):
            if e["kind"] in counts and e.get("label") and e.get("boxes"):
                labels.setdefault(e["label"], e["boxes"][0])
                counts[e["kind"]] += 1
    except (OSError, ValueError, KeyError):
        pass
    return {"title": doc.metadata.get("title") or config.PDF_PATH.stem.replace("_", " "),
            "pages": len(doc), "width": rect.width, "height": rect.height, "toc": toc,
            "labels": labels, "counts": counts}


@lru_cache(maxsize=160)
def _render(n: int, scale: float) -> bytes:
    return _book()[n - 1].get_pixmap(matrix=__import__("pymupdf").Matrix(scale, scale)).tobytes("png")


@app.get("/book/page/{n}.png")
def book_page(n: int, scale: float = Query(1.5, ge=0.25, le=3.0)):
    if not 1 <= n <= len(_book()):
        raise HTTPException(404, "page out of range")
    png = _render(n, round(scale * 4) / 4)  # few distinct scales -> cache hits
    return Response(png, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/book/file")
def book_file():
    if not config.PDF_PATH.exists():
        raise HTTPException(404, "PDF not found")
    return FileResponse(config.PDF_PATH, media_type="application/pdf", filename=config.PDF_PATH.name)


# ------------------------------------------------------------ chat history
# The web page keeps its chats in localStorage, which is tied to one exact origin
# (localhost:8000 and 127.0.0.1:8000 are different stores). A copy on the server
# keeps the history when the page is opened from another address or browser.
_history_lock = threading.Lock()
MAX_HISTORY_BYTES = 25 * 1024 * 1024


@app.get("/chats", include_in_schema=False)
def get_chats():
    f = config.CHAT_HISTORY_FILE
    if not f.exists():
        return []
    try:
        data = json.loads(f.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        log.exception("chat history unreadable: %s", f)
        return []


@app.put("/chats", include_in_schema=False)
async def put_chats(request: Request):
    body = await request.body()
    if len(body) > MAX_HISTORY_BYTES:
        raise HTTPException(413, "chat history too large")
    try:
        data = json.loads(body)
    except ValueError:
        raise HTTPException(422, "body must be a JSON list of chats")
    if not isinstance(data, list) or not all(isinstance(c, dict) and isinstance(c.get("id"), str) for c in data):
        raise HTTPException(422, "body must be a JSON list of chats")
    f = config.CHAT_HISTORY_FILE
    with _history_lock:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, f)  # atomic: a crash never leaves half a file
    return {"saved": len(data)}


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(config.ROOT / "static" / "index.html")
