"""Unit/integration tests that need no LLM (the LLM call is mocked).

Run:  pytest -q
"""
import json

import pytest
from fastapi.testclient import TestClient

from app import calculator, config, qa
from app.llm import LLMError
from app.main import app

client = TestClient(app)


def fake_llm(payload):
    def _fake(messages):
        return payload, {"prompt_tokens": 10, "completion_tokens": 5}
    return _fake


# --------------------------------------------------------------- input checks
@pytest.mark.parametrize("body", [{"question": ""}, {"question": "   "}, {}, {"question": "x" * 1001}, {"q": "hi"}])
def test_bad_input_is_422(body):
    r = client.post("/ask", json=body)
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_request"


def test_non_json_body_is_422():
    r = client.post("/ask", content="not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


# ------------------------------------------------------------- error handling
def test_llm_error_returns_502(monkeypatch):
    def boom(messages):
        raise LLMError("connection refused")
    monkeypatch.setattr(qa, "chat_json", boom)
    r = client.post("/ask", json={"question": "What is ridge regression?"})
    assert r.status_code == 502
    assert r.json()["error"] == "llm_unavailable"


def test_missing_index_returns_503(monkeypatch):
    import app.main as main

    def missing():
        raise FileNotFoundError("Index not built. Run: python -m ingest.build_index")
    monkeypatch.setattr(main, "get_retriever", missing)
    r = client.post("/ask", json={"question": "What is ridge regression?"})
    assert r.status_code == 503
    assert r.json()["error"] == "index_missing"


def test_unreadable_pdf_is_reported(tmp_path, monkeypatch):
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"this is not a pdf")
    from ingest import extract
    with pytest.raises(Exception):
        extract.extract(bad, render=False)


# ------------------------------------------------------------ image questions
PNG = "data:image/png;base64," + __import__("base64").b64encode(
    (config.FIGURE_IMG_DIR / "Figure_7.1.1.png").read_bytes()).decode()


@pytest.mark.parametrize("image", ["not a data url", "data:text/plain;base64,aGVsbG8=", "data:image/png;base64,AAAA"])
def test_bad_image_is_422(image):
    r = client.post("/ask", json={"question": "What is this?", "image": image})
    assert r.status_code == 422


def test_too_large_image_is_422(monkeypatch):
    monkeypatch.setattr(config, "MAX_IMAGE_MB", 0.001)
    r = client.post("/ask", json={"question": "What is this?", "image": PNG})
    assert r.status_code == 422 and "too large" in r.json()["detail"]


def test_image_text_used_for_search_but_not_as_source(monkeypatch):
    seen = {}

    def fake_vision(data_url, question):
        assert data_url == PNG
        return "A decision tree: Income above 40k? then Debt ratio above 0.45? Approve / Reject.", {}

    def fake_chat(messages):
        seen["prompt"] = messages[1]["content"]
        return {"in_book": True, "answer": "Reject (Figure 7.1.1).", "calculations": [], "used": [1]}, {}
    monkeypatch.setattr(qa, "describe_image", fake_vision)
    monkeypatch.setattr(qa, "chat_json", fake_chat)
    r = client.post("/ask/debug", json={"question": "", "image": PNG})  # image only, no text
    assert r.status_code == 200
    body = r.json()
    assert body["debug"]["retrieved"][0]["label"] == "Figure 7.1.1"  # image text found the figure
    assert "<image>" in seen["prompt"] and "not a book excerpt" in seen["prompt"]
    assert body["sources"][0]["label"] == "Figure 7.1.1"


def test_vision_failure_is_502(monkeypatch):
    from app.llm import VisionError

    def boom(data_url, question):
        raise VisionError("vision model failed: HTTP 500")
    monkeypatch.setattr(qa, "describe_image", boom)
    r = client.post("/ask", json={"question": "What is this?", "image": PNG})
    assert r.status_code == 502 and "image" in r.json()["detail"]


def test_vision_switched_off(monkeypatch):
    monkeypatch.setattr(config, "VISION_MODEL", "")
    r = client.post("/ask", json={"question": "What is this?", "image": PNG})
    assert r.status_code == 502 and "switched off" in r.json()["detail"]


# -------------------------------------------------------------- answer logic
def test_off_topic_gate_skips_llm(monkeypatch):
    def must_not_be_called(messages):
        raise AssertionError("LLM should not be called for off-topic questions")
    monkeypatch.setattr(qa, "chat_json", must_not_be_called)
    r = client.post("/ask", json={"question": "What is the capital of France?"})
    assert r.status_code == 200
    assert r.json() == {"answer": config.NOT_IN_BOOK, "sources": []}


def test_not_in_book_has_empty_sources(monkeypatch):
    monkeypatch.setattr(qa, "chat_json", fake_llm({"in_book": False, "answer": "", "calculations": [], "used": []}))
    r = client.post("/ask", json={"question": "What is the default learning rate of XGBoost?"})
    assert r.json() == {"answer": config.NOT_IN_BOOK, "sources": []}


def test_calculation_is_done_in_python(monkeypatch):
    monkeypatch.setattr(qa, "chat_json", fake_llm({
        "in_book": True,
        "answer": "Using the fitted house-price model, the price is {{c1}} thousand dollars.",
        "calculations": [{"id": "c1", "what": "price ($1000)", "expression": "40 + 2.1*70 - 1.5*5"}],
        "used": [1],
    }))
    r = client.post("/ask", json={"question": "House-price model: 70 m2, 5 years old. Price?"})
    body = r.json()
    assert "179.5 thousand" in body["answer"]
    assert "Working (arithmetic done in Python)" in body["answer"]
    assert set(body["sources"][0]) == {"section", "page", "type", "label"}


def test_sources_follow_used_excerpts(monkeypatch):
    monkeypatch.setattr(qa, "chat_json", fake_llm({"in_book": True, "answer": "k-NN and kernel SVM.", "calculations": [], "used": [1]}))
    body = client.post("/ask", json={"question": "Which algorithms are slow to scale to big data?"}).json()
    assert body["sources"][0] == {"section": "A.1 Algorithm Selection Guide", "page": 47, "type": "table", "label": "Table A.1.1"}


def test_debug_endpoint_has_retrieval_info(monkeypatch):
    monkeypatch.setattr(qa, "chat_json", fake_llm({"in_book": True, "answer": "No.", "calculations": [], "used": [1]}))
    body = client.post("/ask/debug", json={"question": "Does ridge regression set weights to exactly zero?"}).json()
    assert body["debug"]["retrieved"][0]["label"] == "Table 3.5.1"
    assert "timings_ms" in body["debug"]


# --------------------------------------------------------------- calculator
@pytest.mark.parametrize("expr,value", [
    ("40 + 2.1*70 - 1.5*5", 179.5),
    ("40 + 2.1 × 70 − 1.5 × 5", 179.5),
    ("1/(1+exp(-2))", 0.8807970779778823),
    ("95/300", 0.31666666666666665),
    ("2^3", 8.0),
])
def test_calculator(expr, value):
    assert calculator.evaluate(expr) == pytest.approx(value)


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "open('x')", "a + 1", "9**9**9", "1/0"])
def test_calculator_rejects_unsafe_or_invalid(expr):
    with pytest.raises(calculator.CalcError):
        calculator.evaluate(expr)


# ----------------------------------------------------------- extraction quality
@pytest.fixture(scope="module")
def chunks():
    return json.loads(config.CHUNKS_PATH.read_text())


def test_all_tables_and_figures_found(chunks):
    assert len([c for c in chunks if c["type"] == "table"]) == 15
    assert len([c for c in chunks if c["type"] == "figure"]) == 18


def test_table_rows_and_columns_kept(chunks):
    t = next(c for c in chunks if c["label"] == "Table A.1.1")
    assert "| k-nearest neighbours | medium | yes | slow |" in t["text"]
    assert "| Kernel SVM | low | yes | slow |" in t["text"]
    assert t["page"] == 47


def test_figure_linked_to_caption_section_page(chunks):
    f = next(c for c in chunks if c["label"] == "Figure 7.1.1")
    assert f["page"] == 33 and f["section"] == "7.1 Decision Trees"
    assert "Debt ratio above 0.45" in f["text"]


def test_worked_example_not_split(chunks):
    we = [c for c in chunks if "Reading a fitted model" in c["text"]]
    assert len(we) == 1 and "residual is +15" in we[0]["text"]


def test_formula_rebuilt(chunks):
    sig = next(c for c in chunks if c["label"] == "Equation 4.1.1")
    assert "sigmoid(z) = (1) / (1 + e^(−z))" in sig["text"]


# ------------------------------------------------------------- PDF viewer API
def test_book_info():
    info = client.get("/book/info").json()
    assert info["pages"] == 48 and info["width"] > 0 and info["height"] > 0
    titles = [t["title"] for t in info["toc"]]
    assert "7.1 Decision Trees" in titles and "A.1 Algorithm Selection Guide" in titles
    assert info["counts"] == {"table": 15, "figure": 18, "formula": 4}
    assert info["labels"]["Figure 7.1.1"][0] == 33


def test_book_page_render_and_range():
    r = client.get("/book/page/33.png?scale=1")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"
    assert client.get("/book/page/0.png").status_code == 404
    assert client.get("/book/page/49.png").status_code == 404
    assert client.get("/book/page/1.png?scale=50").status_code == 422


def test_every_chunk_knows_where_it_is_printed(chunks):
    for c in chunks:
        assert c["boxes"], c["id"]
        assert sorted({b[0] for b in c["boxes"]}) == sorted(set(c["pages"]))
        for _, x0, y0, x1, y1 in c["boxes"]:
            assert 0 <= x0 < x1 <= 504 and 0 <= y0 < y1 <= 720


def test_debug_gives_highlight_boxes_for_sources(monkeypatch):
    monkeypatch.setattr(qa, "chat_json", fake_llm({"in_book": True, "answer": "Reject.", "calculations": [], "used": [1]}))
    r = client.post("/ask/debug", json={"question": "Figure 7.1.1 loan tree: income 50k, debt ratio 0.5?"}).json()
    assert r["sources"][0]["label"] == "Figure 7.1.1"
    assert r["debug"]["source_boxes"][0][0][0] == 33


# ---------------------------------------------------------------- chat history
def test_chat_history_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHAT_HISTORY_FILE", tmp_path / "history" / "chats.json")
    assert client.get("/chats").json() == []
    chats = [{"id": "abc", "title": "What is dropout?", "updated": 1, "turns": [{"q": "What is dropout?"}]}]
    r = client.put("/chats", json=chats)
    assert r.status_code == 200 and r.json() == {"saved": 1}
    assert client.get("/chats").json() == chats


def test_chat_history_rejects_bad_body(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHAT_HISTORY_FILE", tmp_path / "chats.json")
    assert client.put("/chats", json={"not": "a list"}).status_code == 422
    assert client.put("/chats", json=[{"title": "no id"}]).status_code == 422
    assert client.put("/chats", content=b"{broken").status_code == 422
    assert not (tmp_path / "chats.json").exists()
