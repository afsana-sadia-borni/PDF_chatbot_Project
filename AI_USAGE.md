# How I used AI

## Tools
| Tool | Used for |
|---|---|
| **Claude Code** (Anthropic, model Claude Opus 5.5) in VS Code | Planning the design, writing almost all of the code, inspecting the PDF extraction output, debugging, writing the test questions, and drafting the documents. |
| **Claude as a vision model** | Writing the 18 figure descriptions in `data/figure_descriptions.json` from the rendered figure PNGs. |
| **Groq `openai/gpt-oss-120b`** | The LLM inside the chatbot, which writes the answers at run time. |
| **Groq `qwen/qwen3.8-27b`** | Optional vision model at run time: reads an image the user attaches in the chat and turns it into text before the book search. |

## Who wrote what
Being direct: **the AI wrote most of the code and the first drafts of all documents.** I gave it the task PDF and the book, and steered it with instructions. Most of my own work was reviewing and checking.

* **Mostly AI-written:** `ingest/extract.py` (table/figure/formula reconstruction), `ingest/chunk.py`, `app/retriever.py` (including the hand-written BM25), `app/embedder.py`, `app/qa.py` (prompt), `app/calculator.py`, `app/main.py`, `static/index.html`, the tests, and the first drafts of README / ARCHITECTURE / TEST_REPORT.
* **Mine:**
  * **Direction and decisions.** I set the order of the work: extraction first, checked page by page, before any search or LLM code. I chose which AI suggestions to keep. I turned down PyTorch / sentence-transformers in favour of ONNX Runtime. I switched from local Ollama to Groq after measuring how slow the laptop was. I removed the worked example from the loan-tree description so the test would not pass by copying it (both explained below).
  * **Checking the output.** I compared the extracted tables, formulas and figure crops with the PDF. This is how the broken tables described below were found. I also read the chatbot's answers to the 30 test questions and marked each one right or wrong for TEST_REPORT.md.
  * **Setup and running.** I created the Groq key and `.env`, ran the server, tried the web page and image upload in the browser, and ran the tests and the evaluation. I also built and ran the Docker image to check that it works.
  * **Understanding the code.** I did not rewrite the code by hand. I read through each step (extraction → chunking → hybrid search → prompt → calculator) so that I can explain how it works and why each choice was made.

## How the work was checked
The tips say "look at what your tool extracts from each page before you build the rest", so extraction was checked before any search or LLM code was written:
* all 15 tables were printed as grids and compared with the PDF;
* all 4 numbered formulas were printed;
* all 18 figure crops were rendered to PNG and looked at, to make sure the crop holds the whole figure and nothing else;
* retrieval was tested on its own (`tests/retrieval_eval.py`) before the LLM was added.

## One AI idea I did not accept
**Using `sentence-transformers` (PyTorch) for embeddings.** That was the first plan. It pulls in PyTorch (~700 MB), and recent PyTorch builds have no wheels for Intel Macs like the one I developed on. Instead the same model (all-MiniLM-L6-v2) runs through **ONNX Runtime** with ~40 lines of code (tokenize → transformer → mean pooling → normalise). The vectors are the same, the install is much smaller, and I now understand what an embedding model does at each step instead of calling `model.encode()`.

A second idea I changed: the AI's first figure description for the loan tree (Figure 7.1.1) ended with a worked example, *"income above 40k with debt ratio 0.5 → Reject"*. That is exactly the hiring team's test question. Keeping it would make the test pass without the system reasoning over the tree, so I removed it. The description now holds only the four general rules, and the LLM must apply them to the numbers in the question.

## One mistake the AI made, and how I found it
**The first table extractor silently broke some tables**, which I found by printing every table and comparing it with the PDF:
* **Table 7.3.1** came out with a phantom column and the cell `Radial basis tion func-`. The cell "Radial basis func-/tion" is justified, so the wide gap inside it looked like a column gap. Fix: a column with an empty header that is mostly empty is merged into its left neighbour *before* cells are built.
* **Table 1.2.1 and Table 5.3.1 were missing completely** (13 tables found instead of 15). Table 1.2.1 uses 10 pt text, which the code took for body text, so the region ended before the first rule. The confusion matrix has only one short rule and a rotated "Actual" label. Both needed separate handling.
* The header of Table A.1.1 came out as `Scales big data | to Best suited for`, because header words were placed by their centre point. Fix: header words are grouped into phrases and each phrase goes to the column it overlaps most.

**Another mistake (found by measuring):** the AI first called Ollama through its OpenAI-compatible endpoint. That endpoint uses a small default context window and **cuts long prompts without any error**, so the model would have seen only part of the excerpts. The client now uses Ollama's native API with an explicit `num_ctx`. The same test also showed that this laptop runs a 7B model at ~3 tokens/s, which is why the tool uses Groq.
