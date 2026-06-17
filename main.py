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

import asyncio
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
from deepseek_client import KEEPALIVE_INTERVAL, SYSTEM_PROMPT, stream_response
from document_processor import (
    format_document_for_context,
    process_code_file,
    process_csv_excel,
    process_pdf,
)
from models import ChatRequest, DocumentUploadResponse, SessionResponse
from session_manager import SessionManager

settings = get_settings()

session_manager = SessionManager(
    max_messages=settings.max_context_messages,
    session_ttl_hours=settings.session_ttl_hours,
)

# ---------------------------------------------------------------------------
# In-memory rate limiter
# ---------------------------------------------------------------------------

_rate_buckets: dict[str, list[float]] = defaultdict(list)


def _check_rate_limit(ip: str) -> bool:
    now = time.monotonic()
    window_start = now - 60.0
    _rate_buckets[ip] = [t for t in _rate_buckets[ip] if t > window_start]
    if len(_rate_buckets[ip]) >= settings.rate_limit_per_minute:
        return False
    _rate_buckets[ip].append(now)
    return True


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
    forwarded = request.headers.get("X-Forwarded-For")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ANN001
    yield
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
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-Accel-Buffering"] = "no"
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
    session = session_manager.create_session()
    return SessionResponse(session_id=session.session_id, created_at=session.created_at)


@app.delete("/api/session/{session_id}", tags=["session"])
async def delete_session(session_id: str):
    if not session_manager.delete_session(session_id):
        raise HTTPException(404, "Session not found")
    return {"status": "deleted"}


# ---------------------------------------------------------------------------
# Document endpoints
# ---------------------------------------------------------------------------

@app.post("/api/session/{session_id}/documents", response_model=DocumentUploadResponse, tags=["documents"])
async def upload_document(request: Request, session_id: str, file: UploadFile = File(...)):
    ip = _get_client_ip(request)
    if not _check_rate_limit(ip):
        raise HTTPException(429, "Rate limit exceeded. Try again in a minute.")

    content = await file.read()
    if len(content) > settings.max_file_size_mb * 1024 * 1024:
        raise HTTPException(413, f"File too large. Maximum size is {settings.max_file_size_mb} MB.")

    filename = Path(file.filename or "unknown").name
    ext = Path(filename).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}")

    file_category = ALLOWED_EXTENSIONS[ext]
    if file_category == "tabular":
        doc_data = process_csv_excel(content, filename)
    elif file_category == "pdf":
        doc_data = process_pdf(content, filename)
    else:
        doc_data = process_code_file(content, filename)

    if doc_data.get("type") == "error":
        raise HTTPException(422, f"Failed to process file: {doc_data.get('error', 'unknown error')}")

    session = session_manager.get_or_create(session_id)
    if len(session.documents) >= settings.max_files_per_session:
        raise HTTPException(400, f"Session document limit reached ({settings.max_files_per_session} files).")

    doc_id = str(uuid.uuid4())
    session.add_document(doc_id, doc_data)
    details = {k: v for k, v in doc_data.items() if k not in ("content", "text", "sample", "numeric_summary")}

    return DocumentUploadResponse(
        document_id=doc_id,
        filename=filename,
        file_type=doc_data["type"],
        details=details,
    )


@app.get("/api/session/{session_id}/documents", tags=["documents"])
async def list_documents(session_id: str):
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
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(404, "Session not found")
    if not session.remove_document(doc_id):
        raise HTTPException(404, "Document not found")
    return {"status": "deleted"}


# ---------------------------------------------------------------------------
# Chat endpoint — async SSE streaming with keep-alive
# ---------------------------------------------------------------------------

@app.post("/api/chat", tags=["chat"])
async def chat(request: Request, body: ChatRequest):
    """
    Stream a response as Server-Sent Events.

    Key fix over v1: generate() is now an async generator.
    This lets us use a queue + asyncio.wait_for() to inject SSE keep-alive
    comment lines (': ping') whenever DeepSeek pauses for more than
    KEEPALIVE_INTERVAL seconds — preventing Railway's nginx proxy from
    closing the connection on an idle timeout.

    SSE event format:
      data: {"type": "thinking", "content": "..."}  (R1 only)
      data: {"type": "content",  "content": "..."}
      data: {"type": "done"}
      data: {"type": "error",   "content": "..."}
      : ping                                         (keep-alive, ignored by browser)
    """
    ip = _get_client_ip(request)
    if not _check_rate_limit(ip):
        raise HTTPException(429, "Rate limit exceeded. Try again in a minute.")

    session = session_manager.get_or_create(body.session_id)

    # Build enriched user message with any attached document context
    user_message_for_api = body.message
    if body.document_ids:
        doc_blocks = [
            format_document_for_context(session.documents[doc_id])
            for doc_id in body.document_ids
            if doc_id in session.documents
        ]
        if doc_blocks:
            user_message_for_api = (
                f"<documents>\n{''.join(doc_blocks)}\n</documents>\n\n"
                f"Using the document(s) above as context, please answer:\n\n"
                f"{body.message}"
            )

    # Store clean message in history (no injected XML)
    session.add_message("user", body.message)

    api_messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *session.get_api_messages()[:-1],
        {"role": "user", "content": user_message_for_api},
    ]

    thinking_parts: list[str] = []
    content_parts: list[str] = []

    async def generate():
        """
        Async generator with queue-based keep-alive.

        A producer task pushes chunks from DeepSeek into a queue.
        The generator pulls from the queue with a timeout. If no chunk
        arrives within KEEPALIVE_INTERVAL seconds, it yields an SSE comment
        line. This keeps the HTTP connection alive through any proxy idle
        timeout without requiring any change to the frontend (comment lines
        are ignored by the browser's SSE parser).
        """
        queue: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()

        async def producer() -> None:
            try:
                async for event_type, chunk in stream_response(api_messages, model=body.model):
                    await queue.put((event_type, chunk))
            except Exception as exc:  # noqa: BLE001
                await queue.put(("error", str(exc)))
            finally:
                await queue.put(None)  # sentinel — stream is done

        task = asyncio.create_task(producer())

        try:
            while True:
                try:
                    item = await asyncio.wait_for(
                        queue.get(),
                        timeout=float(KEEPALIVE_INTERVAL),
                    )
                except asyncio.TimeoutError:
                    # No chunk arrived — send a keep-alive ping and wait again
                    yield ": ping\n\n"
                    continue

                if item is None:
                    break  # producer finished

                event_type, chunk = item

                if event_type == "thinking":
                    thinking_parts.append(chunk)
                    yield f"data: {json.dumps({'type': 'thinking', 'content': chunk})}\n\n"

                elif event_type == "content":
                    content_parts.append(chunk)
                    yield f"data: {json.dumps({'type': 'content', 'content': chunk})}\n\n"

                elif event_type == "done":
                    full_content = "".join(content_parts)
                    full_thinking = "".join(thinking_parts) if thinking_parts else None
                    if full_content:
                        session.add_message("assistant", full_content, thinking=full_thinking)
                    yield f"data: {json.dumps({'type': 'done'})}\n\n"

                elif event_type == "error":
                    yield f"data: {json.dumps({'type': 'error', 'content': chunk})}\n\n"

        finally:
            # Always cancel the producer if the client disconnects early
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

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
# Health check
# ---------------------------------------------------------------------------

@app.get("/health", tags=["ops"])
async def health():
    return {
        "status": "ok",
        "active_sessions": session_manager.active_session_count(),
    }
