"""
rag_engine.py — Core RAG pipeline
===================================
Handles: parsing → chunking → embedding → vector storage → retrieval → LLM.

Two query modes (for workshop demo):
  • query_raw_stream()  — sends question directly to LLM, NO document context.
                          Shows hallucination on domain-specific questions.
  • query_rag_stream()  — retrieves relevant chunks first, then answers with
                          grounded context. Shows RAG fixing hallucination.

Document ingestion:
  • CSV  → one chunk per row (see doc_parser.parse_csv_rows for why)
  • PDF  → chunked at page boundaries, then by word count within each page
  • Other → sentence-level chunking with overlap
"""

import hashlib
import re
from pathlib import Path
from typing import Generator

import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq

from doc_parser import parse_file, parse_csv_rows


# ── Text Chunking ─────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 400, chunk_overlap: int = 50) -> list[str]:
    """
    Split text into overlapping chunks at sentence/paragraph boundaries.
    Tries to respect sentence endings for better retrieval coherence.
    """
    # Split at sentence endings or double newlines (paragraph breaks)
    sentences = re.split(r'(?<=[.!?])\s+|\n{2,}', text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sent in sentences:
        sent_len = len(sent.split())

        if current_len + sent_len > chunk_size and current:
            chunks.append(" ".join(current))

            # Keep a small overlap so context isn't lost at chunk boundaries
            overlap: list[str] = []
            overlap_len = 0
            for s in reversed(current):
                s_len = len(s.split())
                if overlap_len + s_len > chunk_overlap:
                    break
                overlap.insert(0, s)
                overlap_len += s_len

            current = overlap
            current_len = overlap_len

        current.append(sent)
        current_len += sent_len

    if current:
        chunks.append(" ".join(current))

    return chunks


def chunk_pdf_pages(text: str, max_words: int = 400, overlap: int = 50) -> list[str]:
    """
    PDF-aware chunking: split first at [Page N] boundaries, then by word
    count within each page if the page is long.

    Keeping page boundaries coherent matters for PDFs like degree plans
    where a page is a logical unit (e.g., one semester's courses).
    """
    # Split into pages using the [Page N] markers from parse_pdf()
    pages = re.split(r'(?=\[Page \d+\])', text)
    pages = [p.strip() for p in pages if p.strip()]

    chunks: list[str] = []
    for page in pages:
        words = page.split()
        if len(words) <= max_words:
            chunks.append(page)
        else:
            # Page is long — sub-chunk it with overlap, keeping page marker
            page_marker = re.match(r'\[Page \d+\]', page)
            marker_txt = page_marker.group(0) + " " if page_marker else ""
            sub_chunks = chunk_text(page, chunk_size=max_words, chunk_overlap=overlap)
            # Prepend the page marker to every sub-chunk for traceability
            chunks.extend(marker_txt + c for c in sub_chunks)

    return chunks


# ── RAG Engine ────────────────────────────────────────────────────────────────

class RAGEngine:
    """
    End-to-end RAG pipeline.

    Workflow
    --------
    ingest_files()        → parse → chunk → embed → store in ChromaDB
    retrieve()            → embed query → cosine search → top-k chunks
    query_rag_stream()    → retrieve + build prompt + stream Groq LLM
    query_raw_stream()    → stream Groq LLM with NO retrieved context
                            (for demonstrating hallucination)
    """

    def __init__(
        self,
        chroma_dir: str = "./chroma_db",
        embedding_model: str = "all-MiniLM-L6-v2",
        groq_api_key: str = "",
        groq_model: str = "llama-3.1-8b-instant",
        chunk_size: int = 400,
        chunk_overlap: int = 50,
        top_k: int = 5,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.groq_api_key = groq_api_key
        self.groq_model = groq_model

        # Local embedding model — runs on CPU, no API key needed
        print(f"[rag] Loading embedding model: {embedding_model}")
        self.embedder = SentenceTransformer(embedding_model)

        # ChromaDB persists to disk so the index survives restarts
        self.chroma_dir = chroma_dir
        self.chroma_client = chromadb.PersistentClient(path=chroma_dir)
        self.collection = self.chroma_client.get_or_create_collection(
            name="uofa_docs",
            metadata={"hnsw:space": "cosine"},
        )
        print(f"[rag] ChromaDB ready. Existing chunks: {self.collection.count()}")

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def ingest_files(self, file_paths: list[str], progress_cb=None) -> int:
        """
        Parse, chunk, embed, and store documents. Returns number of new chunks.

        CSV files are treated specially:
          Each row → its own chunk (parse_csv_rows in doc_parser.py leads
          each row with identifying fields so embeddings are meaningful).

        PDF files:
          Chunked at page boundaries first, then by word count within long
          pages.  This keeps logically related content together.

        All other files:
          Standard sentence-level chunking with overlap.
        """
        all_chunks: list[str] = []
        all_metas: list[dict] = []
        all_ids: list[str] = []

        for i, fpath in enumerate(file_paths):
            if progress_cb:
                progress_cb(i / len(file_paths),
                            desc=f"Parsing {Path(fpath).name} …")

            suffix = Path(fpath).suffix.lower()
            source_name = Path(fpath).name

            try:
                # ── CSV: one chunk per row ──────────────────────────────
                if suffix == ".csv":
                    rows = parse_csv_rows(fpath)
                    if not rows:
                        print(f"[rag] {source_name}: no rows parsed")
                        continue

                    for j, row_text in enumerate(rows):
                        chunk_id = hashlib.md5(
                            f"{fpath}:{j}:{row_text[:120]}".encode()
                        ).hexdigest()
                        all_chunks.append(row_text)
                        all_metas.append({
                            "source": source_name,
                            "file_type": "csv",
                            "chunk_index": j,
                            "total_chunks": len(rows),
                        })
                        all_ids.append(chunk_id)

                    print(f"[rag] {source_name}: {len(rows)} row-chunks")

                # ── PDF: page-aware chunking ────────────────────────────
                elif suffix == ".pdf":
                    text, _ = parse_file(fpath)
                    if not text.strip():
                        print(f"[rag] {source_name}: empty after parsing")
                        continue

                    chunks = chunk_pdf_pages(
                        text,
                        max_words=self.chunk_size,
                        overlap=self.chunk_overlap,
                    )
                    for j, chunk in enumerate(chunks):
                        chunk_id = hashlib.md5(
                            f"{fpath}:{j}:{chunk[:120]}".encode()
                        ).hexdigest()
                        all_chunks.append(chunk)
                        all_metas.append({
                            "source": source_name,
                            "file_type": "pdf",
                            "chunk_index": j,
                            "total_chunks": len(chunks),
                        })
                        all_ids.append(chunk_id)

                    print(f"[rag] {source_name}: {len(chunks)} page-chunks")

                # ── Everything else: sentence-level chunking ────────────
                else:
                    text, metadata = parse_file(fpath)
                    if not text or len(text.strip()) < 20:
                        print(f"[rag] {source_name}: too short, skipping")
                        continue

                    chunks = chunk_text(text, self.chunk_size, self.chunk_overlap)
                    for j, chunk in enumerate(chunks):
                        chunk_id = hashlib.md5(
                            f"{fpath}:{j}:{chunk[:120]}".encode()
                        ).hexdigest()
                        all_chunks.append(chunk)
                        all_metas.append({
                            "source": source_name,
                            "file_type": metadata.get("file_type", "unknown"),
                            "chunk_index": j,
                            "total_chunks": len(chunks),
                        })
                        all_ids.append(chunk_id)

                    print(f"[rag] {source_name}: {len(chunks)} chunks")

            except Exception as e:
                print(f"[rag] Failed to process {source_name}: {e}")
                continue

        if not all_chunks:
            return 0

        # Embed in batches to avoid memory issues
        BATCH = 64
        for start in range(0, len(all_chunks), BATCH):
            end = min(start + BATCH, len(all_chunks))
            if progress_cb:
                progress_cb(
                    0.5 + 0.5 * start / len(all_chunks),
                    desc=f"Embedding chunks {start + 1}–{end} …",
                )
            embeddings = self.embedder.encode(all_chunks[start:end]).tolist()
            # upsert = insert or overwrite (dedup by deterministic ID)
            self.collection.upsert(
                ids=all_ids[start:end],
                documents=all_chunks[start:end],
                metadatas=all_metas[start:end],
                embeddings=embeddings,
            )

        return len(all_chunks)

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        """
        Embed the query and return the top-k most similar chunks.
        Each result dict has: text, source, file_type, relevance (0–1).
        """
        k = top_k or self.top_k
        if self.collection.count() == 0:
            return []

        q_emb = self.embedder.encode([query]).tolist()
        results = self.collection.query(
            query_embeddings=q_emb,
            n_results=min(k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        retrieved = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            retrieved.append({
                "text":      doc,
                "source":    meta.get("source", "unknown"),
                "file_type": meta.get("file_type", "unknown"),
                "distance":  dist,
                # Cosine distance ∈ [0,1] → similarity = 1 - distance
                "relevance": round(1.0 - dist, 3),
            })

        return retrieved

    # ── LLM Calls ─────────────────────────────────────────────────────────────

    def _groq_client(self) -> Groq:
        if not self.groq_api_key:
            raise ValueError("Groq API key is not set.")
        return Groq(api_key=self.groq_api_key)

    def query_raw_stream(self, question: str) -> Generator[str, None, None]:
        """
        Ask the LLM the question with NO document context.

        Purpose: demonstrate hallucination.
        The LLM will answer from its training data alone — which may be
        outdated, incorrect, or completely fabricated for domain-specific
        questions like UofA course details.
        """
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful academic advisor. "
                    "Answer the user's question from your general knowledge. "
                    "Be honest if you don't know something specific."
                ),
            },
            {"role": "user", "content": question},
        ]

        try:
            stream = self._groq_client().chat.completions.create(
                model=self.groq_model,
                messages=messages,
                temperature=0.7,   # slightly higher = more likely to hallucinate
                max_tokens=1024,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content
        except Exception as e:
            yield f"⚠️ LLM error: {e}"

    def query_rag_stream(
        self,
        question: str,
        chat_history: list[dict] | None = None,
    ) -> Generator[str, None, None]:
        """
        Full RAG pipeline: retrieve → build grounded prompt → stream answer.

        Yields text tokens as they arrive from the LLM, then appends a
        📚 Sources block at the end so attendees can verify every claim.
        """
        # 1. Retrieve the most relevant chunks from ChromaDB
        retrieved = self.retrieve(question)

        if not retrieved:
            yield (
                "⚠️ No documents are indexed yet. "
                "Please upload files using the sidebar first."
            )
            return

        # 2. Build a context block from retrieved chunks
        context_parts = []
        sources_used: set[str] = set()
        for r in retrieved:
            context_parts.append(
                f"[Source: {r['source']} | Relevance: {r['relevance']:.2f}]\n"
                f"{r['text']}"
            )
            sources_used.add(r["source"])
        context_block = "\n\n---\n\n".join(context_parts)

        # 3. Build the message list (system prompt + optional history + question)
        system_prompt = (
            "You are the UofA Academic Advisor AI, helping University of Arizona "
            "engineering students with courses, degree plans, prerequisites, and "
            "academic policies.\n\n"
            "RULES:\n"
            "1. Answer ONLY from the provided context below. "
            "   If the context does not contain the answer, say so clearly.\n"
            "2. When referencing courses, include the course code (e.g. ECE 274) "
            "   and title.\n"
            "3. Be specific and actionable — students need concrete answers.\n"
            "4. State your assumptions if the question is ambiguous.\n\n"
            "CONTEXT FROM DOCUMENTS:\n"
            "─────────────────────────────────────────────\n"
            f"{context_block}\n"
            "─────────────────────────────────────────────"
        )

        messages: list[dict] = [{"role": "system", "content": system_prompt}]

        # Include recent conversation turns for multi-turn support (last 6 turns)
        if chat_history:
            for msg in chat_history[-6:]:
                if msg.get("role") in ("user", "assistant"):
                    messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append({"role": "user", "content": question})

        # 4. Stream the LLM response
        try:
            stream = self._groq_client().chat.completions.create(
                model=self.groq_model,
                messages=messages,
                temperature=0.2,   # low = stick to facts from context
                max_tokens=2048,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content

            # Append source attribution at the end
            yield "\n\n---\n📚 **Sources:** " + ", ".join(sorted(sources_used))

        except Exception as e:
            yield f"\n\n⚠️ LLM error: {e}"

    # ── Utilities ─────────────────────────────────────────────────────────────

    def doc_count(self) -> int:
        """Total number of chunks in the index."""
        return self.collection.count()

    def list_sources(self) -> list[str]:
        """Unique source file names currently in the index."""
        if self.collection.count() == 0:
            return []
        results = self.collection.get(include=["metadatas"])
        return sorted({m.get("source", "unknown") for m in results["metadatas"]})

    def format_retrieved_chunks(self, retrieved: list[dict]) -> str:
        """
        Build a human-readable HTML block showing retrieved chunks.
        Used in the Gradio app to let workshop attendees see exactly
        what context the LLM received.
        """
        if not retrieved:
            return "<p style='color:#888;'>No chunks retrieved.</p>"

        html_parts = []
        for i, r in enumerate(retrieved, start=1):
            score = r["relevance"]
            # Colour-code the relevance badge
            if score >= 0.6:
                badge_col = "#22c55e"   # green  — highly relevant
            elif score >= 0.35:
                badge_col = "#f59e0b"   # amber  — partially relevant
            else:
                badge_col = "#ef4444"   # red    — low relevance

            preview = r["text"][:300].replace("<", "&lt;").replace(">", "&gt;")
            if len(r["text"]) > 300:
                preview += "…"

            html_parts.append(
                f"<div style='border:1px solid #333;border-radius:8px;"
                f"padding:10px 14px;margin-bottom:10px;background:#12122a;'>"
                f"<div style='display:flex;justify-content:space-between;"
                f"align-items:center;margin-bottom:6px;'>"
                f"<span style='color:#aaa;font-size:13px;font-weight:600;'>"
                f"Chunk {i} · 📄 {r['source']}</span>"
                f"<span style='background:{badge_col}22;color:{badge_col};"
                f"border:1px solid {badge_col}55;border-radius:4px;"
                f"padding:2px 8px;font-size:12px;font-weight:700;'>"
                f"relevance {score:.2f}</span>"
                f"</div>"
                f"<p style='color:#ddd;font-size:13px;font-family:monospace;"
                f"line-height:1.5;margin:0;'>{preview}</p>"
                f"</div>"
            )

        return "".join(html_parts)

    def clear(self):
        """Delete all documents and reset the collection."""
        self.chroma_client.delete_collection("uofa_docs")
        self.collection = self.chroma_client.get_or_create_collection(
            name="uofa_docs",
            metadata={"hnsw:space": "cosine"},
        )
        print("[rag] Index cleared.")
