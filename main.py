"""
CodeMind — Python/SQL/Data Analysis Chatbot
FastAPI application serving both the API and the static frontend.

Architecture:
  Single service → simple Railway deployment, no CORS headaches.

Security measures (open-access deployment):
  - IP-based rate limiting (in-memory, sufficient for single-instance Railway)
  - File size and type validation
  - Filename sanitization
  - Security response headers
  - Input length limits via Pydantic
  - No arbitrary code execution
"""
from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from config import get_settings
from deepseek_client import SYSTEM_PROMPT, stream_response
from document_processor import format_document_for_context, process_code_file, process_csv_excel, process_pdf
from models import ChatRequest, DocumentUploadResponse, SessionResponse
from session_manager import SessionManager

settings = get_settings()

session_manager = SessionManager(
    max_messages=settings.max_context_messages,
    session_ttl_hours=settings.session_ttl_hours,
)

# ---------------------------------------------------------------------------
# Simple in-memory rate limiter
# For multi-instance deployments, replace with Redis + lua scripting.
# ---------------------------------------------------------------------------

_rate_buckets: dict[str, list[float]] = defaultdict(list)


def _check_rate_limit(ip: str) -> bool:
    """Return True if request is allowed, False if rate-limited."""
    now = time.monotonic()
    window_start = now - 60.0
    bucket = _rate_buckets[ip]
    # Evict timestamps outside the window
    _rate_buckets[ip] = [t for t in bucket if t > window_start]
    if len(_rate_buckets[ip]) >= settings.rate_limit_per_minute:
        return False
    _rate_buckets[ip].append(now)
    return True


# ---------------------------------------------------------------------------
# Allowed file extensions and their processor functions
# ---------------------------------------------------------------------------

ALLOWED_EXTENSIONS: dict[str, str] = {
    ".csv": "tabular",
    ".xlsx": "tabular",
    ".xls": "tabular",
    ".pdf": "pdf",
    ".py": "code",
    ".sql": "code",
    ".ipynb": "code",
}


def _get_client_ip(request: Request) -> str:
    """Extract real IP, respecting Railway's X-Forwarded-For."""
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ANN001
    # Nothing to initialize synchronously for now.
    # Add DB connections, background tasks here if needed later.
    yield
    # Cleanup on shutdown
    session_manager.cleanup_expired()


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="CodeMind",
    description="AI coding assistant for Python, SQL, and data analysis",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url=None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)


@app.middleware("http")
async def security_headers(request: Request, call_next):  # noqa: ANN001
    """Add security headers to every response."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-Accel-Buffering"] = "no"  # critical for SSE through nginx
    return response


# ---------------------------------------------------------------------------
# Static files & frontend
# ---------------------------------------------------------------------------

static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index():
    html_file = static_dir / "index.html"
    if html_file.exists():
        return HTMLResponse(content=html_file.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>CodeMind running — frontend not found.</h1>", status_code=200)


# ---------------------------------------------------------------------------
# Session endpoints
# ---------------------------------------------------------------------------

@app.post("/api/session", response_model=SessionResponse, tags=["session"])
async def create_session():
    """Create a new conversation session."""
    session = session_manager.create_session()
    return SessionResponse(session_id=session.session_id, created_at=session.created_at)


@app.delete("/api/session/{session_id}", tags=["session"])
async def delete_session(session_id: str):
    """Clear a session and its documents."""
    deleted = session_manager.delete_session(session_id)
    if not deleted:
        raise HTTPException(404, "Session not found")
    return {"status": "deleted"}


# ---------------------------------------------------------------------------
# Document endpoints
# ---------------------------------------------------------------------------

@app.post("/api/session/{session_id}/documents", response_model=DocumentUploadResponse, tags=["documents"])
async def upload_document(
    request: Request,
    session_id: str,
    file: UploadFile = File(...),
):
    """Upload and process a document for use in chat context."""
    ip = _get_client_ip(request)
    if not _check_rate_limit(ip):
        raise HTTPException(429, "Rate limit exceeded. Try again in a minute.")

    # File size check
    content = await file.read()
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise HTTPException(413, f"File too large. Maximum size is {settings.max_file_size_mb} MB.")

    filename = Path(file.filename or "unknown").name  # strip any path components
    ext = Path(filename).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            f"Unsupported file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    # Process the file
    file_category = ALLOWED_EXTENSIONS[ext]
    if file_category == "tabular":
        doc_data = process_csv_excel(content, filename)
    elif file_category == "pdf":
        doc_data = process_pdf(content, filename)
    else:
        doc_data = process_code_file(content, filename)

    if doc_data.get("type") == "error":
        raise HTTPException(422, f"Failed to process file: {doc_data.get('error', 'unknown error')}")

    # Store in session
    session = session_manager.get_or_create(session_id)
    if len(session.documents) >= settings.max_files_per_session:
        raise HTTPException(
            400, f"Session document limit reached ({settings.max_files_per_session} files). Delete one first."
        )

    doc_id = str(uuid.uuid4())
    session.add_document(doc_id, doc_data)

    # Build response details (strip large text fields from response)
    details = {k: v for k, v in doc_data.items() if k not in ("content", "text", "sample", "numeric_summary")}

    return DocumentUploadResponse(
        document_id=doc_id,
        filename=filename,
        file_type=doc_data["type"],
        details=details,
    )


@app.get("/api/session/{session_id}/documents", tags=["documents"])
async def list_documents(session_id: str):
    """List all documents attached to a session."""
    session = session_manager.get_session(session_id)
    if not session:
        return {"documents": []}
    return {
        "documents": [
            {
                "id": doc_id,
                "filename": doc["filename"],
                "type": doc["type"],
                "rows": doc.get("rows"),
                "cols": doc.get("cols"),
                "pages": doc.get("total_pages"),
                "lines": doc.get("line_count"),
                "language": doc.get("language"),
            }
            for doc_id, doc in session.documents.items()
        ]
    }


@app.delete("/api/session/{session_id}/documents/{doc_id}", tags=["documents"])
async def delete_document(session_id: str, doc_id: str):
    """Remove a document from the session context."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    if not session.remove_document(doc_id):
        raise HTTPException(404, "Document not found")
    return {"status": "deleted"}


# ---------------------------------------------------------------------------
# Chat endpoint (SSE streaming)
# ---------------------------------------------------------------------------

@app.post("/api/chat", tags=["chat"])
async def chat(request: Request, body: ChatRequest):
    """
    Send a message and stream the response as Server-Sent Events.

    SSE event format:
      data: {"type": "thinking", "content": "..."}\n\n   (R1 only)
      data: {"type": "content",  "content": "..."}\n\n
      data: {"type": "done"}\n\n
      data: {"type": "error",   "content": "..."}\n\n
    """
    ip = _get_client_ip(request)
    if not _check_rate_limit(ip):
        raise HTTPException(429, "Rate limit exceeded. Try again in a minute.")

    session = session_manager.get_or_create(body.session_id)

    # -----------------------------------------------------------------------
    # Build the user message — inject any requested document contexts
    # using XML tags (Anthropic Academy: use delimiters to separate content)
    # -----------------------------------------------------------------------
    user_message_for_api = body.message
    if body.document_ids:
        doc_blocks: list[str] = []
        for doc_id in body.document_ids:
            if doc_id in session.documents:
                doc_blocks.append(format_document_for_context(session.documents[doc_id]))
        if doc_blocks:
            docs_xml = "\n".join(doc_blocks)
            user_message_for_api = (
                f"<documents>\n{docs_xml}\n</documents>\n\n"
                f"Using the document(s) above as context, please answer:\n\n"
                f"{body.message}"
            )

    # Store the clean user message in history (without the injected XML blob)
    session.add_message("user", body.message)

    # Build full API message list: system prompt + conversation history
    api_messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *session.get_api_messages()[:-1],  # history without the message we just added
        {"role": "user", "content": user_message_for_api},  # enriched version
    ]

    # Accumulators — captured by the closure below
    thinking_parts: list[str] = []
    content_parts: list[str] = []

    def generate():
        for event_type, chunk in stream_response(api_messages, model=body.model):
            if event_type == "thinking":
                thinking_parts.append(chunk)
                yield f"data: {json.dumps({'type': 'thinking', 'content': chunk})}\n\n"

            elif event_type == "content":
                content_parts.append(chunk)
                yield f"data: {json.dumps({'type': 'content', 'content': chunk})}\n\n"

            elif event_type == "done":
                # Persist assistant response to session history
                full_content = "".join(content_parts)
                full_thinking = "".join(thinking_parts) if thinking_parts else None
                if full_content:
                    session.add_message("assistant", full_content, thinking=full_thinking)
                yield f"data: {json.dumps({'type': 'done'})}\n\n"

            elif event_type == "error":
                yield f"data: {json.dumps({'type': 'error', 'content': chunk})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Health check (Railway uses this to verify the service is alive)
# ---------------------------------------------------------------------------

@app.get("/health", tags=["ops"])
async def health():
    return {
        "status": "ok",
        "active_sessions": session_manager.active_session_count(),
    }
