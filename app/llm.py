"""Tiny LLM client.

* Any OpenAI-compatible /chat/completions endpoint (Groq, Gemini's OpenAI
  endpoint, OpenAI, ...) - one code path, only env vars change.
* Ollama is called through its native /api/chat instead, because its
  OpenAI-compatible endpoint uses a small default context window and silently
  cuts long prompts; the native API lets us set num_ctx explicitly.
"""
import json
import re
import time

import httpx

from app import config


class LLMError(RuntimeError):
    """Raised when the LLM cannot be reached or returns something unusable."""


class VisionError(LLMError):
    """Raised when an attached image cannot be read (no vision model, or it failed)."""


def _is_ollama() -> bool:
    return config.LLM_PROVIDER == "ollama" or (
        config.LLM_PROVIDER == "auto" and ":11434" in config.LLM_BASE_URL
    )


def _retry_after(r: httpx.Response, attempt: int) -> float:
    """Seconds to wait before retrying: Retry-After header, or Groq's
    'Please try again in 7.5s' message, else exponential back-off."""
    try:
        return min(float(r.headers.get("retry-after", "")), 60.0)
    except ValueError:
        pass
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", r.text)
    if m:
        return min(int(m.group(1) or 0) * 60 + float(m.group(2)) + 0.5, 60.0)
    return 2.0 * (2 ** attempt)


def _post(url: str, payload: dict, headers: dict) -> dict:
    last = None
    for attempt in range(config.LLM_RETRIES + 1):  # retry rate limits / transient 5xx
        try:
            r = httpx.post(url, json=payload, headers=headers, timeout=config.LLM_TIMEOUT)
        except httpx.HTTPError as e:
            raise LLMError(f"Could not reach the LLM at {url}: {e}") from e
        if r.status_code == 200:
            try:
                return r.json()
            except ValueError as e:
                raise LLMError(f"LLM returned non-JSON: {r.text[:200]}") from e
        last = r
        if r.status_code in (429, 500, 502, 503, 504) and attempt < config.LLM_RETRIES:
            time.sleep(_retry_after(r, attempt))
            continue
        break
    raise LLMError(f"LLM returned HTTP {last.status_code}: {last.text[:300]}")


def chat(messages: list[dict], json_mode: bool = False, temperature: float = 0.0) -> tuple[str, dict]:
    """Return (content, usage) where usage has prompt/completion token counts."""
    base = config.LLM_BASE_URL.rstrip("/")
    if _is_ollama():
        root = re.sub(r"/v1$", "", base)
        payload = {
            "model": config.LLM_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": config.OLLAMA_NUM_CTX},
        }
        if json_mode:
            payload["format"] = "json"
        data = _post(root + "/api/chat", payload, {})
        try:
            content = data["message"]["content"]
        except (KeyError, TypeError) as e:
            raise LLMError(f"Unexpected Ollama response: {str(data)[:300]}") from e
        usage = {"prompt_tokens": data.get("prompt_eval_count", 0), "completion_tokens": data.get("eval_count", 0)}
        return content, usage

    payload = {"model": config.LLM_MODEL, "messages": messages, "temperature": temperature}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    data = _post(base + "/chat/completions", payload, {"Authorization": f"Bearer {config.LLM_API_KEY}"})
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMError(f"Unexpected LLM response: {str(data)[:300]}") from e
    return content, data.get("usage", {})


VISION_PROMPT = """A user attached this image to a question about a machine-learning textbook.
Their question: {question}

Write down what the image contains so it can be searched in the book:
- transcribe all text, numbers and formulas exactly (write formulas in plain text);
- if it is a chart, diagram, tree or table, describe its structure, labels and values;
- if it is a photo or screenshot of a question, write the question out in full.
Be factual and concise (at most 200 words). Do NOT answer the question."""


def describe_image(data_url: str, question: str) -> tuple[str, dict]:
    """Turn an attached image (a data: URL) into text with the vision model.
    Returns (text, usage). Raises LLMError if no vision model is configured or it fails."""
    if not config.VISION_MODEL:
        raise VisionError("Image questions are switched off on this server (VISION_MODEL is not set).")
    try:
        return _describe(data_url, question)
    except VisionError:
        raise
    except LLMError as e:
        raise VisionError(f"vision model failed: {e}") from e


def _describe(data_url: str, question: str) -> tuple[str, dict]:
    prompt = VISION_PROMPT.format(question=question or "(no text, only the image)")
    base = config.VISION_BASE_URL.rstrip("/")
    if ":11434" in base:  # Ollama native API takes raw base64 images
        payload = {
            "model": config.VISION_MODEL, "stream": False, "options": {"temperature": 0},
            "messages": [{"role": "user", "content": prompt, "images": [data_url.split(",", 1)[1]]}],
        }
        data = _post(re.sub(r"/v1$", "", base) + "/api/chat", payload, {})
        text = (data.get("message") or {}).get("content", "")
        usage = {"prompt_tokens": data.get("prompt_eval_count", 0), "completion_tokens": data.get("eval_count", 0)}
    else:
        payload = {
            "model": config.VISION_MODEL, "temperature": 0, "max_tokens": 600,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]}],
        }
        data = _post(base + "/chat/completions", payload, {"Authorization": f"Bearer {config.VISION_API_KEY}"})
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise VisionError(f"Unexpected vision-model response: {str(data)[:300]}") from e
        usage = data.get("usage", {})
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # reasoning models
    if not text:
        raise VisionError("The vision model returned an empty description.")
    return text, usage


def chat_json(messages: list[dict]) -> tuple[dict, dict]:
    """Ask for JSON and parse it, tolerating code fences or stray text around it."""
    raw, usage = chat(messages, json_mode=True)
    try:
        return json.loads(raw), usage
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                return json.loads(m.group(0)), usage
            except json.JSONDecodeError:
                pass
    raise LLMError(f"LLM did not return valid JSON: {raw[:300]}")
