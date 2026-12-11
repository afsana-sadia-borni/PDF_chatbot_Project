"""Central configuration. Everything can be overridden with environment variables (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

PDF_PATH = Path(os.getenv("PDF_PATH", ROOT / "data" / "Machine_Learning_Essentials.pdf"))
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURE_DESCRIPTIONS = DATA_DIR / "figure_descriptions.json"
# chat history of the web page (kept on the server so it survives a new browser, port or host name)
CHAT_HISTORY_FILE = Path(os.getenv("CHAT_HISTORY_FILE", DATA_DIR / "history" / "chats.json"))
FIGURE_IMG_DIR = PROCESSED_DIR / "figures"
TABLE_IMG_DIR = PROCESSED_DIR / "tables"
CHUNKS_PATH = PROCESSED_DIR / "chunks.json"
INDEX_PATH = PROCESSED_DIR / "index.faiss"

# Embeddings: small, fast, runs on CPU, good enough for a 48-page book.
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# LLM: any OpenAI-compatible chat endpoint (Groq, Gemini, OpenAI, Ollama ...).
# Default is a local Ollama model so the project runs with no key at all.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "300"))
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "auto")  # auto | ollama | openai
LLM_RETRIES = int(os.getenv("LLM_RETRIES", "3"))  # on 429 / 5xx, waiting as long as the provider asks
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))

# Vision model, only used when the user attaches an image to a question: it turns
# the image into text (transcription + description) that then goes through the
# normal book search. Leave VISION_MODEL empty to switch image questions off.
VISION_BASE_URL = os.getenv("VISION_BASE_URL", LLM_BASE_URL)
VISION_API_KEY = os.getenv("VISION_API_KEY", LLM_API_KEY)
VISION_MODEL = os.getenv("VISION_MODEL", "")
MAX_IMAGE_MB = float(os.getenv("MAX_IMAGE_MB", "4"))

# Retrieval
TOP_K = int(os.getenv("TOP_K", "6"))
# If even the best chunk has a dense cosine similarity below this, the question
# is clearly off-topic (e.g. "capital of France" scores ~0.12, real questions
# about the book score 0.4+), so we answer "I don't know" without calling the LLM.
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.20"))

NOT_IN_BOOK = "I don't know. The book does not cover this."
