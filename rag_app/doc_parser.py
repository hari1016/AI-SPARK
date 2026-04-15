"""
doc_parser.py — Document parsing for RAG ingestion
====================================================
Supported formats: PDF, CSV, XLSX/XLS, TXT, Markdown, JSON

Key design choices:
  • CSV  → parse_csv_rows() returns ONE string per row, not one big blob.
           Each row string leads with the most identifying fields (title,
           subject, catalog number) so the embedding captures course identity.
           This is critical — a chunk like "Min Units: 3 | Repeatable: No"
           is semantically useless without its course name.

  • PDF  → parse_pdf() preserves [Page N] markers so downstream chunking
           can split at page boundaries, keeping context coherent.

  • Other → parse_file() returns (text, metadata) for standard chunking.
"""

import os
import csv
import json
from pathlib import Path


# ── Helpers ───────────────────────────────────────────────────────────────────

def _detect_encoding(file_path: str) -> str:
    """Try UTF-8 first, fall back to latin-1 (covers most Western CSVs)."""
    try:
        with open(file_path, encoding="utf-8") as f:
            f.read(4096)
        return "utf-8"
    except UnicodeDecodeError:
        return "latin-1"


def _sniff_dialect(file_path: str, encoding: str) -> csv.Dialect:
    """Detect CSV delimiter (comma, tab, semicolon, etc.)."""
    with open(file_path, encoding=encoding, newline="") as f:
        sample = f.read(4096)
    try:
        return csv.Sniffer().sniff(sample)
    except csv.Error:
        return csv.excel  # default to comma-delimited


# ── Main entry point ─────────────────────────────────────────────────────────

def parse_file(file_path: str) -> tuple[str, dict]:
    """
    Parse a file and return (text_content, metadata).
    For CSV files prefer parse_csv_rows() for per-row RAG ingestion.
    Supported: .pdf, .csv, .xlsx, .xls, .txt, .md, .json
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    metadata = {
        "source": path.name,
        "file_type": suffix.lstrip("."),
        "file_size": os.path.getsize(file_path),
    }

    if suffix == ".pdf":
        text = parse_pdf(file_path)
    elif suffix == ".csv":
        # Single-blob fallback — use parse_csv_rows() for RAG instead
        text = "\n".join(parse_csv_rows(file_path))
    elif suffix in (".xlsx", ".xls"):
        text = parse_excel(file_path)
    elif suffix in (".txt", ".md"):
        text = parse_text(file_path)
    elif suffix == ".json":
        text = parse_json(file_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    return text, metadata


# ── PDF ───────────────────────────────────────────────────────────────────────

def parse_pdf(file_path: str) -> str:
    """
    Extract text from a PDF using pdfplumber (handles tables well).
    Each page is prefixed with [Page N] so downstream code can split
    at page boundaries for coherent chunks.
    Falls back to PyPDF2 if pdfplumber is not installed.
    """
    try:
        import pdfplumber

        pages = []
        with pdfplumber.open(file_path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text() or ""

                # Extract tables and append as pipe-separated rows
                table_blocks = []
                for table in (page.extract_tables() or []):
                    if not table:
                        continue
                    rows = [
                        " | ".join(str(cell) if cell else "" for cell in row)
                        for row in table
                    ]
                    table_blocks.append("\n".join(rows))

                combined = page_text
                if table_blocks:
                    combined += "\n\n[TABLE]\n" + "\n\n".join(table_blocks)

                if combined.strip():
                    pages.append(f"[Page {i}]\n{combined.strip()}")

        return "\n\n".join(pages)

    except ImportError:
        pass  # fall through to PyPDF2

    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(file_path)
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"[Page {i}]\n{text}")
        return "\n\n".join(pages)

    except ImportError:
        raise ImportError(
            "PDF parsing requires pdfplumber or PyPDF2.\n"
            "Install with: pip install pdfplumber"
        )


# ── CSV — per-row (primary API for RAG) ──────────────────────────────────────

# Column names (lowercase) that carry course/document identity.
# These are written first so the embedding captures WHAT the row is about.
_IDENTITY_KEYWORDS = {
    "title", "name", "subject", "catalog", "code", "id",
    "number", "course", "description", "department",
}


def parse_csv_rows(file_path: str) -> list[str]:
    """
    Return one rich text string per CSV row for per-row RAG indexing.

    Why per-row instead of one blob?
    ─────────────────────────────────
    A row that only says "Min Units: 3 | Repeatable: No" embeds poorly —
    there is nothing to search for semantically. By leading each row with
    the identifying fields (course title, subject code, catalog number) the
    embedding captures WHAT the row is about, not just its attributes.

    Column ordering:
      1. Identity columns (title, name, subject, catalog, …)
      2. All other columns
    Empty cells are skipped to keep the text compact.
    """
    encoding = _detect_encoding(file_path)
    dialect = _sniff_dialect(file_path, encoding)
    rows_text = []

    with open(file_path, encoding=encoding, newline="") as f:
        reader = csv.DictReader(f, dialect=dialect)
        headers = list(reader.fieldnames or [])

        # Separate identity columns from attribute columns
        id_cols = [h for h in headers
                   if any(kw in h.lower() for kw in _IDENTITY_KEYWORDS)]
        attr_cols = [h for h in headers if h not in id_cols]

        for row in reader:
            # Build identity prefix (most important for embedding quality).
            # Use (row.get(h) or "") to safely handle None cells.
            id_parts = [
                f"{h}: {(row.get(h) or '').strip()}"
                for h in id_cols
                if (row.get(h) or "").strip()
            ]
            # Build attribute fields
            attr_parts = [
                f"{h}: {(row.get(h) or '').strip()}"
                for h in attr_cols
                if (row.get(h) or "").strip()
            ]

            all_parts = id_parts + attr_parts
            if all_parts:
                rows_text.append(" | ".join(all_parts))

    return rows_text


# ── CSV — single blob (kept for non-RAG uses) ─────────────────────────────────

def parse_csv(file_path: str) -> str:
    """
    Convert a CSV to one text blob (header line + one line per row).
    Prefer parse_csv_rows() for RAG indexing.
    """
    rows = parse_csv_rows(file_path)
    encoding = _detect_encoding(file_path)
    dialect = _sniff_dialect(file_path, encoding)

    with open(file_path, encoding=encoding, newline="") as f:
        reader = csv.DictReader(f, dialect=dialect)
        headers = list(reader.fieldnames or [])

    header_line = "Columns: " + ", ".join(headers)
    return header_line + "\n\n" + "\n".join(rows)


# ── Excel ─────────────────────────────────────────────────────────────────────

def parse_excel(file_path: str) -> str:
    """Convert an Excel workbook to text, one section per sheet."""
    try:
        import openpyxl
    except ImportError:
        raise ImportError("Install openpyxl: pip install openpyxl")

    wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
    sections = []

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue

        headers = [str(h) if h is not None else f"Col{i}"
                   for i, h in enumerate(rows[0])]
        lines = [f"[Sheet: {sheet_name}]", "Columns: " + ", ".join(headers)]

        for i, row in enumerate(rows[1:], start=2):
            parts = [
                f"{h}: {val}"
                for h, val in zip(headers, row)
                if val is not None and str(val).strip()
            ]
            if parts:
                lines.append(f"[Row {i}] " + " | ".join(parts))

        sections.append("\n".join(lines))

    wb.close()
    return "\n\n".join(sections)


# ── Plain text / Markdown ─────────────────────────────────────────────────────

def parse_text(file_path: str) -> str:
    """Read a plain text or Markdown file."""
    encoding = _detect_encoding(file_path)
    with open(file_path, encoding=encoding) as f:
        return f.read()


# ── JSON ──────────────────────────────────────────────────────────────────────

def parse_json(file_path: str) -> str:
    """
    Convert JSON to readable text.
    Arrays of objects → one line per item (like CSV rows).
    Nested dicts → indented JSON string.
    """
    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        lines = []
        for i, item in enumerate(data, start=1):
            if isinstance(item, dict):
                parts = [f"{k}: {v}" for k, v in item.items() if v]
                lines.append(f"[Item {i}] " + " | ".join(parts))
            else:
                lines.append(f"[Item {i}] {item}")
        return "\n".join(lines)

    if isinstance(data, dict):
        return json.dumps(data, indent=2, ensure_ascii=False)

    return str(data)
