"""
Document processing pipeline.

Converts uploaded files into structured context that can be injected
into the LLM conversation. Each processor returns a dict that
format_document_for_context() renders as XML-tagged context blocks —
following the Anthropic recommendation to use XML tags to clearly
delineate document content from conversation content.

Supported types:
  - CSV / Excel  → schema, stats, sample rows
  - PDF          → extracted text (up to MAX_PDF_PAGES)
  - .py          → source code
  - .sql         → source code
  - .ipynb       → extracted cell sources (code + markdown)
"""
from __future__ import annotations

import io
import json
from pathlib import Path

MAX_TEXT_CHARS = 50_000  # safety cap on injected text
MAX_PDF_PAGES = 30
MAX_SAMPLE_ROWS = 10


def process_csv_excel(content: bytes, filename: str) -> dict:
    """Parse tabular files and extract schema + quality summary."""
    try:
        import pandas as pd

        if filename.lower().endswith(".csv"):
            df = pd.read_csv(io.BytesIO(content))
        else:
            df = pd.read_excel(io.BytesIO(content))

        numeric_cols = df.select_dtypes(include="number")
        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)

        return {
            "type": "tabular",
            "filename": filename,
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "columns": list(df.columns),
            "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
            "missing": {
                col: {"count": int(missing[col]), "pct": float(missing_pct[col])}
                for col in df.columns
                if missing[col] > 0
            },
            "sample": df.head(MAX_SAMPLE_ROWS).to_string(index=False),
            "numeric_summary": (
                numeric_cols.describe().to_string() if not numeric_cols.empty else None
            ),
            "duplicate_rows": int(df.duplicated().sum()),
        }
    except Exception as exc:  # noqa: BLE001
        return {"type": "error", "filename": filename, "error": str(exc)}


def process_pdf(content: bytes, filename: str) -> dict:
    """Extract text from PDF using pdfplumber."""
    try:
        import pdfplumber

        pages_text: list[str] = []
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            total_pages = len(pdf.pages)
            for page in pdf.pages[:MAX_PDF_PAGES]:
                text = page.extract_text()
                if text:
                    pages_text.append(text)

        full_text = "\n\n".join(pages_text)
        truncated = len(full_text) > MAX_TEXT_CHARS
        return {
            "type": "pdf",
            "filename": filename,
            "total_pages": total_pages,
            "extracted_pages": min(total_pages, MAX_PDF_PAGES),
            "truncated": truncated,
            "text": full_text[:MAX_TEXT_CHARS],
        }
    except Exception as exc:  # noqa: BLE001
        return {"type": "error", "filename": filename, "error": str(exc)}


def process_code_file(content: bytes, filename: str) -> dict:
    """Parse Python, SQL, or Jupyter notebook files."""
    ext = Path(filename).suffix.lower()
    try:
        if ext == ".ipynb":
            nb = json.loads(content.decode("utf-8"))
            cells: list[str] = []
            for i, cell in enumerate(nb.get("cells", []), 1):
                cell_type = cell.get("cell_type", "code")
                source = "".join(cell.get("source", []))
                if source.strip():
                    cells.append(f"### Cell {i} [{cell_type}]\n{source}")
            text = "\n\n".join(cells)
            language = "python"
        else:
            text = content.decode("utf-8", errors="replace")
            language = "sql" if ext == ".sql" else "python"

        truncated = len(text) > MAX_TEXT_CHARS
        return {
            "type": "code",
            "filename": filename,
            "language": language,
            "line_count": text.count("\n") + 1,
            "truncated": truncated,
            "content": text[:MAX_TEXT_CHARS],
        }
    except Exception as exc:  # noqa: BLE001
        return {"type": "error", "filename": filename, "error": str(exc)}


def format_document_for_context(doc: dict) -> str:
    """
    Render a processed document as an XML-tagged context block.

    Using XML tags (per Anthropic best practice) makes it unambiguous to
    the model where document content begins and ends, preventing the model
    from confusing injected content with user instructions.
    """
    if doc["type"] == "error":
        return (
            f'<document filename="{doc["filename"]}" status="error">\n'
            f'Error processing file: {doc["error"]}\n'
            f"</document>"
        )

    if doc["type"] == "tabular":
        missing_str = ""
        if doc["missing"]:
            missing_str = "\nMissing values:\n" + "\n".join(
                f"  {col}: {v['count']} rows ({v['pct']}%)"
                for col, v in doc["missing"].items()
            )

        return (
            f'<document filename="{doc["filename"]}" type="csv_excel" '
            f'rows="{doc["rows"]}" cols="{doc["cols"]}">\n'
            f"Columns: {', '.join(doc['columns'])}\n"
            f"Data types: {json.dumps(doc['dtypes'], indent=2)}\n"
            f"Duplicate rows: {doc['duplicate_rows']}"
            f"{missing_str}\n\n"
            f"Sample ({min(MAX_SAMPLE_ROWS, doc['rows'])} rows):\n{doc['sample']}\n"
            + (f"\nNumeric summary:\n{doc['numeric_summary']}\n" if doc.get("numeric_summary") else "")
            + "</document>"
        )

    if doc["type"] == "pdf":
        truncation_note = (
            f"\n[Note: Document truncated at {MAX_TEXT_CHARS} characters. "
            f"Only {doc['extracted_pages']} of {doc['total_pages']} pages shown.]\n"
            if doc.get("truncated")
            else ""
        )
        return (
            f'<document filename="{doc["filename"]}" type="pdf" '
            f'pages="{doc["total_pages"]}">\n'
            f"{truncation_note}"
            f"{doc['text']}\n"
            f"</document>"
        )

    if doc["type"] == "code":
        truncation_note = (
            f"\n[Note: File truncated at {MAX_TEXT_CHARS} characters.]\n"
            if doc.get("truncated")
            else ""
        )
        return (
            f'<document filename="{doc["filename"]}" type="code" '
            f'language="{doc["language"]}" lines="{doc["line_count"]}">\n'
            f"{truncation_note}"
            f"```{doc['language']}\n{doc['content']}\n```\n"
            f"</document>"
        )

    return f"<document>{json.dumps(doc)}</document>"
