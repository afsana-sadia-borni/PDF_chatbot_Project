"""Sentence embeddings with all-MiniLM-L6-v2, run through ONNX Runtime.

Why not sentence-transformers? It pulls in PyTorch (~700 MB, and no recent
wheels for Intel Macs). The same model exported to ONNX gives identical
vectors with a ~15 MB runtime. Pipeline = tokenize -> transformer -> mean
pooling over real tokens -> L2 normalise (exactly what sentence-transformers
does for this model). Normalised vectors mean inner product == cosine.
"""
import os
from functools import lru_cache
from pathlib import Path

import httpx
import numpy as np

from app import config

MODEL_DIR = config.DATA_DIR / "models" / "all-MiniLM-L6-v2"
HF = os.getenv("HF_ENDPOINT", "https://huggingface.co")
FILES = {
    "tokenizer.json": "tokenizer.json",
    "model.onnx": "onnx/model.onnx",
}
MAX_TOKENS = 256  # the model was trained with 256-token inputs


def _download_if_missing() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for local, remote in FILES.items():
        path = MODEL_DIR / local
        if path.exists() and path.stat().st_size > 0:
            continue
        url = f"{HF}/sentence-transformers/all-MiniLM-L6-v2/resolve/main/{remote}"
        print(f"Downloading {url} ...")
        tmp = path.with_suffix(".part")
        with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        tmp.rename(path)


class Embedder:
    def __init__(self, model_dir: Path = MODEL_DIR):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        _download_if_missing()
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(MAX_TOKENS)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.sess = ort.InferenceSession(
            str(model_dir / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.sess.get_inputs()}

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok.encode_batch(texts[i : i + batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.zeros_like(ids)
            hidden = self.sess.run(None, feeds)[0]  # (batch, tokens, 384)
            m = mask[..., None].astype(np.float32)
            pooled = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            pooled /= np.linalg.norm(pooled, axis=1, keepdims=True)
            out.append(pooled.astype(np.float32))
        return np.vstack(out)


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()
