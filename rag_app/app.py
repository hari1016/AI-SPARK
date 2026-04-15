"""
app.py — UofA Academic Advisor RAG Demo
=========================================
AI SPARK Workshop · University of Arizona

Demonstrates Retrieval-Augmented Generation (RAG) vs a raw LLM using
UofA Engineering course documents (PDFs and CSVs).

Layout
------
┌──────────────────────────────────────┬──────────────────────┐
│  Main area                           │  Sidebar             │
│  ┌─────────────────────────────────┐ │  • API key           │
│  │ Tab 1: 🆚 RAG vs Raw LLM       │ │  • Upload files      │
│  │   side-by-side streaming +      │ │  • Index stats       │
│  │   retrieved-chunks panel        │ │  • Clear index       │
│  ├─────────────────────────────────┤ │                      │
│  │ Tab 2: 💬 Chat with Documents  │ │                      │
│  │   multi-turn chat + sources     │ │                      │
│  └─────────────────────────────────┘ │                      │
└──────────────────────────────────────┴──────────────────────┘

Running
-------
    python app.py
    open http://localhost:7860

Environment variables (optional overrides)
------------------------------------------
    GROQ_API_KEY   — default Groq API key (free at https://console.groq.com)
    GROQ_MODEL     — model name (default: llama-3.1-8b-instant)
    RAG_DATA_DIR   — directory to auto-index on startup  (default: ./data)
    RAG_CHROMA_DIR — ChromaDB persistence path           (default: ./chroma_db)
"""

import os
import gradio as gr
from pathlib import Path
from rag_engine import RAGEngine

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR        = os.environ.get("RAG_DATA_DIR",    "./data")
CHROMA_DIR      = os.environ.get("RAG_CHROMA_DIR",  "./chroma_db")
GROQ_API_KEY    = os.environ.get("GROQ_API_KEY",    "")
GROQ_MODEL      = os.environ.get("GROQ_MODEL",      "llama-3.1-8b-instant")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
TOP_K           = int(os.environ.get("RAG_TOP_K",   "5"))

SUPPORTED_TYPES = [".pdf", ".csv", ".xlsx", ".xls", ".txt", ".md", ".json"]

# ── Initialize RAG Engine ─────────────────────────────────────────────────────
engine = RAGEngine(
    chroma_dir      = CHROMA_DIR,
    embedding_model = EMBEDDING_MODEL,
    groq_api_key    = GROQ_API_KEY,
    groq_model      = GROQ_MODEL,
    top_k           = TOP_K,
)

# Auto-index any files already sitting in DATA_DIR at startup
_startup_files = [
    str(f)
    for f in Path(DATA_DIR).rglob("*")
    if f.is_file() and f.suffix.lower() in SUPPORTED_TYPES
] if Path(DATA_DIR).is_dir() else []

if _startup_files:
    print(f"[startup] Auto-indexing {len(_startup_files)} file(s) from {DATA_DIR} …")
    engine.ingest_files(_startup_files)
    print(f"[startup] Done. Index has {engine.doc_count()} chunks.")


# ── Gradio event handlers ─────────────────────────────────────────────────────

def get_stats() -> str:
    """Return a Markdown summary of what is currently indexed."""
    count   = engine.doc_count()
    sources = engine.list_sources()
    if count == 0:
        return "📊 **Index is empty.** Upload documents to get started."
    lines = [f"📊 **{count}** chunks from **{len(sources)}** file(s):"]
    for s in sources[:20]:
        lines.append(f"  - {s}")
    if len(sources) > 20:
        lines.append(f"  - … and {len(sources) - 20} more")
    return "\n".join(lines)


def handle_upload(files, api_key: str, progress=gr.Progress()):
    """Parse, chunk, embed, and store uploaded documents."""
    key = api_key.strip()
    if key:
        engine.groq_api_key = key
    if not files:
        return "⚠️ No files selected.", get_stats()
    paths = [f if isinstance(f, str) else f.name for f in files]
    progress(0, desc="Starting …")
    count = engine.ingest_files(paths, progress_cb=progress)
    progress(1.0, desc="Done!")
    return f"✅ Indexed **{count}** chunks from **{len(paths)}** file(s).", get_stats()


def handle_clear():
    engine.clear()
    return "🗑️ Index cleared.", get_stats()


def compare_stream(question: str, api_key: str):
    """
    Run the same question through BOTH paths and stream results.

    Yields (raw_text, rag_text, chunks_html) progressively so Gradio
    updates the UI token-by-token.

    Sequence:
      1. Retrieve chunks (fast — local embedding + ChromaDB)
      2. Stream raw LLM response into left panel
      3. Stream RAG LLM response into right panel
      4. Show retrieved chunks accordion

    Workshop teaching point:
      The raw LLM often invents prerequisites or course codes.
      The RAG model is constrained to what's in the documents.
    """
    key = api_key.strip() or GROQ_API_KEY
    if not key:
        yield ("⚠️ Enter your Groq API key in the sidebar.",
               "⚠️ Enter your Groq API key in the sidebar.",
               "")
        return

    engine.groq_api_key = key

    if not question.strip():
        yield "Please enter a question.", "", ""
        return

    # Pre-fetch the chunks we'll inject into RAG (also used for display)
    retrieved   = engine.retrieve(question)
    chunks_html = engine.format_retrieved_chunks(retrieved)

    # ── Stream raw LLM (no context) ───────────────────────────────────────
    raw_text = ""
    for token in engine.query_raw_stream(question):
        raw_text += token
        yield raw_text, "_Waiting for RAG response…_", chunks_html

    # ── Stream RAG LLM (with context) ─────────────────────────────────────
    # Pass the already-retrieved chunks directly so we don't query ChromaDB again
    rag_text = ""
    for token in _rag_stream_from_retrieved(question, retrieved):
        rag_text += token
        yield raw_text, rag_text, chunks_html


def _rag_stream_from_retrieved(question: str, retrieved: list[dict]):
    """
    Build and stream a RAG response from pre-retrieved chunks.
    Avoids re-querying ChromaDB (already done in compare_stream).
    """
    if not retrieved:
        yield "⚠️ No documents indexed yet. Upload files first."
        return

    context_parts = []
    sources_used: set[str] = set()
    for r in retrieved:
        context_parts.append(
            f"[Source: {r['source']} | Relevance: {r['relevance']:.2f}]\n{r['text']}"
        )
        sources_used.add(r["source"])

    context_block = "\n\n---\n\n".join(context_parts)

    system_prompt = (
        "You are the UofA Academic Advisor AI, helping University of Arizona "
        "engineering students with courses, degree plans, prerequisites, and "
        "academic policies.\n\n"
        "RULES:\n"
        "1. Answer ONLY from the provided context. "
        "   If the answer isn't there, say so clearly.\n"
        "2. Always include the course code (e.g. ECE 274) and title.\n"
        "3. Be specific and actionable.\n\n"
        "CONTEXT:\n"
        "─────────────────────────────────────────────\n"
        f"{context_block}\n"
        "─────────────────────────────────────────────"
    )

    from groq import Groq
    try:
        stream = Groq(api_key=engine.groq_api_key).chat.completions.create(
            model=engine.groq_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": question},
            ],
            temperature=0.2,
            max_tokens=2048,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content
        yield "\n\n---\n📚 **Sources:** " + ", ".join(sorted(sources_used))
    except Exception as e:
        yield f"\n\n⚠️ LLM error: {e}"


def chat_respond(message: str, history: list[dict], api_key: str):
    """
    Stream a RAG response for multi-turn chat.
    The model has access to the last 6 conversation turns for context.
    """
    key = api_key.strip() or GROQ_API_KEY
    if not key:
        yield history + [
            {"role": "user",      "content": message},
            {"role": "assistant", "content":
             "⚠️ Please enter your Groq API key in the sidebar."},
        ]
        return

    engine.groq_api_key = key

    if engine.doc_count() == 0:
        yield history + [
            {"role": "user",      "content": message},
            {"role": "assistant", "content":
             "⚠️ No documents indexed yet. Upload files using the sidebar first."},
        ]
        return

    new_history = history + [
        {"role": "user",      "content": message},
        {"role": "assistant", "content": ""},
    ]
    for token in engine.query_rag_stream(message, chat_history=history):
        new_history[-1]["content"] += token
        yield new_history


# ── CSS ───────────────────────────────────────────────────────────────────────

CSS = """
/* Highlight the comparison answer boxes */
#raw-box .prose { border: 2px solid #ef4444 !important; border-radius: 8px; padding: 12px; min-height: 160px; }
#rag-box .prose { border: 2px solid #22c55e !important; border-radius: 8px; padding: 12px; min-height: 160px; }

/* Softer sidebar background */
.sidebar-col { background: var(--background-fill-secondary); border-radius: 12px; padding: 14px; }

footer { display: none !important; }
"""

EXAMPLE_QUESTIONS = [
    "What are the prerequisites for ECE 274A?",
    "What math courses should an ECE freshman take?",
    "Which technical electives are available for ECE seniors?",
    "What is the course description for ECE 429?",
    "How many units is ECE 572?",
]

# ── Build Gradio UI ───────────────────────────────────────────────────────────
# All components are created first; event handlers are wired at the end
# so every component reference is guaranteed to exist.

with gr.Blocks(
    title="UofA Academic Advisor RAG",
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="sky"),
    css=CSS,
) as demo:

    # ── Banner ────────────────────────────────────────────────────────────────
    gr.Markdown(
        """
        # 🎓 UofA Academic Advisor — RAG Demo
        **AI SPARK Workshop · University of Arizona**

        Upload course documents (PDF / CSV), then ask questions.
        Compare how a **raw LLM hallucinates** vs how **RAG grounds the answer**
        in your actual documents.
        """
    )

    with gr.Row():

        # ══════════════════════════════════════════════════════════════════════
        # MAIN AREA
        # ══════════════════════════════════════════════════════════════════════
        with gr.Column(scale=3):

            with gr.Tabs():

                # ── Tab 1: RAG vs Raw ─────────────────────────────────────────
                with gr.TabItem("🆚  RAG vs Raw LLM"):
                    gr.Markdown(
                        """
                        ### The core idea of RAG
                        Ask the **same question** to both systems.
                        - **Left (red):** raw LLM answers from training memory — often confidently wrong on domain-specific details.
                        - **Right (green):** RAG retrieves relevant document chunks first, then answers with grounded evidence.
                        """
                    )

                    compare_q = gr.Textbox(
                        label="Your question",
                        value="What are the prerequisites for ECE 274A?",
                        lines=2,
                    )
                    compare_btn = gr.Button("⚡ Run Both", variant="primary")

                    gr.Examples(
                        examples=EXAMPLE_QUESTIONS,
                        inputs=compare_q,
                        label="Example questions",
                    )

                    # Side-by-side answer panels
                    with gr.Row(equal_height=False):
                        with gr.Column():
                            gr.HTML(
                                "<div style='background:#ef444422;border:1px solid #ef4444;"
                                "border-radius:8px;padding:8px 14px;margin-bottom:8px;'>"
                                "<b style='color:#ef4444;'>🤔 Raw LLM (no documents)</b>"
                                "<span style='color:#aaa;font-size:12px;margin-left:8px;'>"
                                "answers from training memory only — may hallucinate"
                                "</span></div>"
                            )
                            raw_out = gr.Markdown(value="", elem_id="raw-box")

                        with gr.Column():
                            gr.HTML(
                                "<div style='background:#22c55e22;border:1px solid #22c55e;"
                                "border-radius:8px;padding:8px 14px;margin-bottom:8px;'>"
                                "<b style='color:#22c55e;'>📚 RAG + LLM (with documents)</b>"
                                "<span style='color:#aaa;font-size:12px;margin-left:8px;'>"
                                "grounded in your uploaded documents"
                                "</span></div>"
                            )
                            rag_out = gr.Markdown(value="", elem_id="rag-box")

                    # Retrieved chunks — collapsed so the UI doesn't feel overwhelming
                    with gr.Accordion(
                        "🔍 What did RAG retrieve? (click to expand)",
                        open=False,
                    ):
                        gr.Markdown(
                            "_These are the exact document excerpts found by semantic search "
                            "and injected into the RAG prompt. The LLM can only answer from "
                            "these — nothing else._"
                        )
                        chunks_html_out = gr.HTML("")

                # ── Tab 2: Multi-turn Chat ────────────────────────────────────
                with gr.TabItem("💬  Chat with Documents"):
                    gr.Markdown(
                        "### RAG-powered multi-turn chat\n"
                        "The model remembers the conversation. "
                        "Every answer cites its source documents."
                    )
                    chatbot = gr.Chatbot(
                        height=460,
                        show_label=False,
                        type="messages",
                        placeholder=(
                            "Upload documents in the sidebar, "
                            "then ask me anything about UofA engineering programs!"
                        ),
                    )
                    with gr.Row():
                        chat_input = gr.Textbox(
                            placeholder="Ask about courses, prerequisites, degree plans …",
                            show_label=False,
                            scale=8,
                            container=False,
                        )
                        send_btn = gr.Button("Send", variant="primary", scale=1)

                    gr.Examples(
                        examples=EXAMPLE_QUESTIONS,
                        inputs=chat_input,
                        label="Example questions",
                    )

        # ══════════════════════════════════════════════════════════════════════
        # SIDEBAR
        # ══════════════════════════════════════════════════════════════════════
        with gr.Column(scale=1, elem_classes="sidebar-col"):

            gr.Markdown("### ⚙️ Settings")
            api_key_box = gr.Textbox(
                label="Groq API Key",
                placeholder="gsk_…",
                type="password",
                value=GROQ_API_KEY,
                info="Free at https://console.groq.com",
            )

            gr.Markdown("### 📁 Documents")
            gr.Markdown(
                "_Upload PDFs or CSVs with your course data. "
                "The system parses, chunks, and indexes them instantly._"
            )
            file_upload = gr.File(
                label="Upload Files",
                file_count="multiple",
                file_types=SUPPORTED_TYPES,
                type="filepath",
            )
            index_btn     = gr.Button("📥 Index Files", variant="primary", size="sm")
            upload_status = gr.Markdown("")

            gr.Markdown("---")
            stats_display = gr.Markdown(get_stats())
            with gr.Row():
                refresh_btn = gr.Button("🔄 Refresh", size="sm")
                clear_btn   = gr.Button("🗑️ Clear Index", variant="stop", size="sm")

            gr.Markdown(
                """
                ---
                ### 📖 How RAG works
                1. **Upload** — documents are parsed and split into chunks
                2. **Embed** — each chunk gets a vector (all-MiniLM-L6-v2)
                3. **Retrieve** — your question is embedded; the closest
                   chunks are found by cosine similarity
                4. **Generate** — the LLM answers *only* from those chunks

                The key insight: the LLM doesn't need to memorise your
                documents — it just needs to **read** the right ones at
                query time.
                """
            )

    # ── Event wiring ──────────────────────────────────────────────────────────
    # All wired here (after every component is defined) so references are safe.

    # Sync API key to engine whenever the user edits the text box
    def _sync_api_key(k: str):
        engine.groq_api_key = k.strip()

    api_key_box.change(fn=_sync_api_key, inputs=[api_key_box], outputs=[])

    # Tab 1: comparison run
    compare_btn.click(
        fn=compare_stream,
        inputs=[compare_q, api_key_box],
        outputs=[raw_out, rag_out, chunks_html_out],
    )

    # Tab 2: chat (Enter key or Send button)
    _chat_args = dict(
        fn=chat_respond,
        inputs=[chat_input, chatbot, api_key_box],
        outputs=[chatbot],
    )
    chat_input.submit(**_chat_args).then(lambda: "", outputs=[chat_input])
    send_btn.click(**_chat_args).then(lambda: "", outputs=[chat_input])

    # Sidebar: upload, clear, refresh
    index_btn.click(
        fn=handle_upload,
        inputs=[file_upload, api_key_box],
        outputs=[upload_status, stats_display],
    )
    clear_btn.click(fn=handle_clear, outputs=[upload_status, stats_display])
    refresh_btn.click(fn=lambda: get_stats(), outputs=[stats_display])


# ── Launch ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,     # set True during workshop for a public Gradio URL
        show_error=True,
    )
