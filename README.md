 # AI SPARK Workshop — University of Arizona

## RAG from Scratch with LlamaIndex

**File:** `rag_app/aispark_llamaindex_demo.ipynb`

A step-by-step Jupyter notebook where attendees build a Retrieval-Augmented Generation (RAG) pipeline cell by cell, ending with a live Gradio web app.

### What you'll build

An AI that answers questions about UofA ECE courses using only your own documents — no fine-tuning required.

```
Your Question
    │
    ▼
Embed query ──► Search index ──► Top-k relevant chunks
                                        │
                                        ▼
                             LLM reads chunks + answers
```

### Stack (all free)

| Component | Tool |
|-----------|------|
| LLM | [Groq](https://console.groq.com) — fast, free cloud API |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` — runs locally, no API key |
| Vector store | LlamaIndex in-memory |
| App UI | Gradio |

### What each section covers

1. **Install** — one pip command with pinned versions
2. **API Key** — set your free Groq key
3. **Configure LLM + Embeddings** — wire up Groq and a local embedding model
4. **Load Documents** — parse PDFs and CSVs with identity-aware chunking
5. **Build the Index** — chunk, embed, and store in a vector index
6. **Peek Inside** — inspect raw retrieved chunks before the LLM sees them
7. **Ask Questions** — query the index end-to-end
8. **See the Sources** — trace every answer back to its source document
9. **RAG vs Raw LLM** — same question both ways; watch the raw model hallucinate
10. **Chat Mode** — multi-turn conversation backed by the index
11. **Custom System Prompt** — change the model's persona and constraints
12. **Gradio App** — live web app with file upload, RAG vs Raw comparison, and chat

### Setup

**1. Get a free Groq API key**

Sign up at [console.groq.com](https://console.groq.com) → API Keys → Create.

**2. Install dependencies**

```bash
pip install "llama-index-core>=0.14.3,<0.15" "llama-index-llms-groq>=0.5.0,<0.6" \
    "llama-index-embeddings-huggingface>=0.7.0,<0.8" \
    "llama-index-llms-openai-like>=0.5.2,<0.6" \
    "pdfplumber>=0.11" "openpyxl>=3.1" "gradio>=5.0,<6.0" "pandas>=2.0"
```

**3. Launch**

```bash
cd rag_app
export GROQ_API_KEY=gsk_...
jupyter notebook aispark_llamaindex_demo.ipynb
```

Run each cell in order — the notebook is the demo.

### Sample data

`rag_app/data/` includes two ECE course documents to get started:
- `ElectricalandComputerEngineering25-26.pdf` — degree requirements and course sequence
- `Syllabus-ECE274A-SP25-DigitalLogic 1.pdf` — course syllabus

You can upload additional documents directly in the final Gradio app cell.
