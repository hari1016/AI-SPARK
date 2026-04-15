# AI SPARK Workshop — University of Arizona

Two self-contained demos for the workshop. Run them independently.

---

## Demo 1 — LLM Internals: Reasoning vs Standard

**File:** `LLM_demo_workshop.py`

A Gradio web app that loads two models side by side and lets you watch what's happening inside them.

**What it shows:**
- **Reasoning model** (Qwen3-8B) vs **standard model** (Llama-3-8B-Instruct) answering the same question
- **Tokenization** — how the standard model splits text into tokens
- **Logit Lens** — top-5 next-token predictions at every generation step (final layer)
- **Attention heatmap** — which tokens the model attends to when generating each word

**Requirements:** Two A100 GPUs recommended (both models load in bfloat16, ~16 GB VRAM each)

**Setup:**
```bash
pip install --upgrade "tokenizers>=0.21" "transformers>=4.51" accelerate gradio plotly torch
python LLM_demo_workshop.py
# Open http://localhost:7860
```

**Usage:**
- Click **Run Reasoning** to generate with Qwen3-8B and populate the *Compare Answers* tab
- Click **Run Standard** to generate with Llama-3-8B and populate all other tabs
- Try the default question: *"How many r's are in the word strawberry?"*

---

## Demo 2 — RAG from Scratch with LlamaIndex

**File:** `rag_app/aispark_llamaindex_demo.ipynb`

A step-by-step Jupyter notebook where attendees build a RAG pipeline cell by cell, ending with a live Gradio app.

**What it shows:**
- How documents are chunked, embedded, and stored in a vector index
- How retrieval works — inspecting raw retrieved chunks before the LLM sees them
- RAG vs raw LLM side-by-side to demonstrate hallucination
- Multi-turn chat backed by a document index
- Live document upload and re-indexing in the final Gradio app

**Stack:** Groq (free LLM API) · HuggingFace embeddings (local) · LlamaIndex · Gradio

**Setup:**
```bash
cd rag_app
# Get a free Groq API key at https://console.groq.com
export GROQ_API_KEY=gsk_...
jupyter notebook aispark_llamaindex_demo.ipynb
```

Run each cell in order — the notebook is the demo.

> The `rag_app/` directory contains additional standalone scripts (`app.py`, `rag_engine.py`) with their own `README.md`. Those are not needed for the workshop.
