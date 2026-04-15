# 🎓 UofA Academic Advisor RAG

A complete Retrieval-Augmented Generation (RAG) tool for answering questions about University of Arizona engineering courses, degree plans, and academic advising. Built for the **AI SPARK Workshop**.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Gradio](https://img.shields.io/badge/UI-Gradio-orange)
![Groq](https://img.shields.io/badge/LLM-Groq_Free-green)

## Architecture

```
User Question
     │
     ▼
┌──────────────┐     ┌────────────────────┐
│  Gradio UI   │────▶│  Document Parser   │
│  (chat +     │     │  PDF / CSV / XLSX  │
│   uploads)   │     │  TXT / MD / JSON   │
└──────┬───────┘     └────────┬───────────┘
       │                      │
       │                      ▼
       │             ┌────────────────────┐
       │             │  Chunking Engine   │
       │             │  (sentence-aware,  │
       │             │   overlapping)     │
       │             └────────┬───────────┘
       │                      │
       │                      ▼
       │             ┌────────────────────┐
       │             │  Sentence          │
       │             │  Transformers      │
       │             │  (all-MiniLM-L6)   │
       │             └────────┬───────────┘
       │                      │
       │                      ▼
       │             ┌────────────────────┐
       │             │  ChromaDB          │
       │             │  (vector store)    │
       │             └────────┬───────────┘
       │                      │
       ▼                      ▼
┌─────────────────────────────────────────┐
│  RAG Engine                             │
│  1. Embed query                         │
│  2. Retrieve top-k chunks               │
│  3. Build prompt with context           │
│  4. Stream response from Groq LLM       │
└─────────────────────────────────────────┘
```

## Quick Start

### 1. Clone and install

```bash
git clone <your-repo-url>
cd rag_app

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

### 2. Get a free Groq API key

1. Go to [https://console.groq.com](https://console.groq.com)
2. Sign up (free)
3. Create an API key
4. Set it as an environment variable:

```bash
export GROQ_API_KEY="gsk_your_key_here"
```

Or paste it into the sidebar in the app UI.

### 3. (Optional) Pre-load documents

Place your files in the `data/` folder before launching:

```bash
mkdir -p data
# Copy your course catalogs, degree plans, etc. into data/
cp ~/Downloads/course_catalog.pdf data/
cp ~/Downloads/ee_degree_plan.xlsx data/
cp ~/Downloads/cse_courses.csv data/
```

### 4. Launch

```bash
python app.py
```

Open [http://localhost:7860](http://localhost:7860) in your browser.

For a **public URL** (useful during workshops):
```bash
# Option A: Gradio share link (temporary, free)
# Change share=True in app.py, then:
python app.py

# Option B: ngrok (more stable)
ngrok http 7860
```

## File Format Support

| Format | Extension | Parser | Notes |
|--------|-----------|--------|-------|
| PDF | `.pdf` | pdfplumber | Handles text + tables |
| CSV | `.csv` | csv module | Auto-detects delimiter |
| Excel | `.xlsx`, `.xls` | openpyxl | Multi-sheet support |
| Text | `.txt` | built-in | UTF-8 with fallback |
| Markdown | `.md` | built-in | Preserves structure |
| JSON | `.json` | json module | Arrays & nested objects |

## Suggested Data to Collect

For the best workshop experience, gather these documents:

### Must-Have
- **Course catalog** (PDF or CSV) — course codes, titles, descriptions, credits, prerequisites
- **4-year degree plans** (PDF/Excel) — one per engineering major (EE, CE, ME, CSC, etc.)

### Nice-to-Have
- **Prerequisite flowcharts** — the visual flowcharts converted to text/CSV
- **Course schedule** — which courses are offered in which semesters
- **Faculty directory** — who teaches what (CSV or JSON)
- **Advising FAQ** — common questions and answers (text/markdown)
- **Minor/certificate requirements** — for popular add-ons like CS minor, math minor
- **GE requirements** — general education categories and approved courses

### Data Formatting Tips

For CSVs, structure like this:

```csv
course_code,title,credits,prerequisites,description,semesters_offered
ECE 274,Digital Logic,3,"ECE 175",Introduction to digital logic design...,Fall/Spring
ECE 275,Computer Architecture,3,"ECE 274",Computer organization and design...,Fall/Spring
```

For degree plans in Excel, use one sheet per major with columns like:
```
Year | Semester | Course Code | Course Title | Credits | Category
```

## Configuration

All settings can be configured via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | (none) | Your Groq API key |
| `GROQ_MODEL` | `llama-3.1-70b-versatile` | Groq model to use |
| `RAG_DATA_DIR` | `./data` | Pre-loaded documents folder |
| `RAG_CHROMA_DIR` | `./chroma_db` | ChromaDB persistence folder |
| `RAG_CHUNK_SIZE` | `500` | Words per chunk |
| `RAG_CHUNK_OVERLAP` | `50` | Overlap words between chunks |
| `RAG_TOP_K` | `5` | Number of chunks to retrieve |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer model |

## Workshop Usage

### For the Instructor

1. Pre-load the course catalog and degree plans into `data/`
2. Launch with `share=True` for a public URL
3. Share the Groq API key or have students create their own
4. Walk through the code file-by-file:
   - `doc_parser.py` — how documents become text
   - `rag_engine.py` — chunking, embedding, retrieval, generation
   - `app.py` — Gradio UI wiring

### For Students

1. Open the shared URL
2. Enter the provided Groq API key
3. Try the example questions
4. Upload their own documents (syllabi, notes, etc.)
5. Explore modifying the code:
   - Change `chunk_size` → see how retrieval quality changes
   - Change `top_k` → see how more/fewer sources affect answers
   - Edit the system prompt → customize the advisor personality
   - Swap the embedding model → compare quality vs speed

## Project Structure

```
rag_app/
├── app.py              # Gradio UI + app entry point
├── rag_engine.py       # Core RAG: ingest, retrieve, query
├── doc_parser.py       # Multi-format document parser
├── requirements.txt    # Python dependencies
├── README.md           # This file
├── data/               # Pre-loaded documents (create this)
└── chroma_db/          # Vector store (auto-created)
```

## Troubleshooting

**"No module named 'groq'"** → `pip install groq`

**ChromaDB version conflict** → `pip install chromadb==0.4.22`

**Slow first query** → The embedding model downloads on first run (~90MB). Subsequent runs use cache.

**PDF extraction is poor** → Some PDFs are scanned images. Try OCR with `pip install pytesseract` and modify `doc_parser.py`.

**Groq rate limit** → Free tier has limits. Space out requests or use multiple API keys for workshops.
