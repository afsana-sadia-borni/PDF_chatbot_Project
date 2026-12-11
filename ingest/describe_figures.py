"""(Re)generate data/figure_descriptions.json with a vision model.

The committed descriptions were made once with a vision model and checked by
hand, so the project runs without one. To regenerate them, point the
VISION_* env vars at any OpenAI-compatible endpoint that accepts images,
for example Gemini:

    VISION_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai \
    VISION_API_KEY=... VISION_MODEL=gemini-2.0-flash \
    python -m ingest.describe_figures [--only "Figure 7.1.1"]

Each figure is sent as the PNG rendered during extraction (figure + caption),
together with the caption and the words found inside the figure, and the
model is asked for a factual, searchable description. After regenerating,
run `python -m ingest.build_index` again.
"""
import argparse
import base64
import json
import os

import httpx

from app import config

PROMPT = """You are describing a figure from a machine-learning textbook so that a text-only search system can answer questions about it.
Caption: {caption}
Words printed inside the figure: {words}

Write one factual paragraph (80-180 words) describing exactly what is visible: the type of chart or diagram, axes and their ranges, every labelled curve/box/node and its values, and the main message. For diagrams with decisions or flows, spell out every path as explicit rules (condition -> outcome). Use numbers you can read from the figure. Do not add knowledge that is not in the figure."""


def describe(label: str, caption: str, words: list[str]) -> str:
    png = config.FIGURE_IMG_DIR / f"{label.replace(' ', '_')}.png"
    b64 = base64.b64encode(png.read_bytes()).decode()
    payload = {
        "model": os.environ["VISION_MODEL"],
        "temperature": 0,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT.format(caption=caption, words=" / ".join(words))},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}],
    }
    r = httpx.post(os.environ["VISION_BASE_URL"].rstrip("/") + "/chat/completions", json=payload,
                   headers={"Authorization": f"Bearer {os.environ['VISION_API_KEY']}"}, timeout=120)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help='e.g. "Figure 7.1.1"')
    args = ap.parse_args()
    elements = json.loads((config.PROCESSED_DIR / "elements.json").read_text())
    current = json.loads(config.FIGURE_DESCRIPTIONS.read_text()) if config.FIGURE_DESCRIPTIONS.exists() else {}
    for e in elements:
        if e["kind"] != "figure" or (args.only and e["label"] != args.only):
            continue
        print("describing", e["label"], "...")
        current[e["label"]] = describe(e["label"], e["caption"], e["extra"]["figure_text"])
    config.FIGURE_DESCRIPTIONS.write_text(json.dumps(current, indent=2, ensure_ascii=False))
    print("saved", config.FIGURE_DESCRIPTIONS)


if __name__ == "__main__":
    main()
