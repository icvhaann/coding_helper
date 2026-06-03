# CodeMind — Python · SQL · Data Analysis Chatbot

A production-grade AI coding assistant powered by **DeepSeek V3 / R1**, deployable on Railway in minutes. Specializes in Python, SQL, and data analysis with full document upload support.

---

## Features

| Feature | Detail |
|---|---|
| Models | DeepSeek V3 (fast) and R1 (chain-of-thought reasoning), toggleable in UI |
| Streaming | Server-Sent Events — responses appear token-by-token |
| Document upload | CSV, Excel, PDF, .py, .sql, .ipynb — processed and injected as context |
| R1 reasoning panel | Collapsible thinking trace showing R1's reasoning steps |
| Rate limiting | Per-IP, in-memory, configurable |
| Context management | Sliding-window conversation history (configurable N messages) |
| Security headers | X-Content-Type-Options, X-Frame-Options, Referrer-Policy on every response |

---

## Architecture

```
chatbot/
├── main.py                # FastAPI app — routes, middleware, SSE streaming
├── config.py              # pydantic-settings configuration
├── models.py              # Pydantic request/response models
├── session_manager.py     # In-memory session store + sliding window context
├── document_processor.py  # CSV/Excel/PDF/code file parsers
├── deepseek_client.py     # DeepSeek streaming client + system prompt
├── static/
│   └── index.html         # Complete frontend (no build step)
├── requirements.txt
├── railway.toml           # Railway deployment config
├── Procfile               # Fallback start command
└── .env.example
```

Single service: FastAPI serves both the API and the static frontend. No separate frontend build, no CORS issues, one Railway service.

---

## Anthropic Academy Best Practices Implemented

Even though this uses DeepSeek (not Claude), the same API design principles apply:

1. **Structured system prompt with XML tags** — `<expertise>`, `<code_standards>`, `<constraints>` etc. help the model attend to each section without confusion between them.

2. **Sliding-window context management** — `MAX_CONTEXT_MESSAGES` caps the conversation history. When it fills, the oldest messages are dropped. The system prompt is always re-injected at the top of every API call (never slides out).

3. **Document context via XML tags** — uploaded documents are wrapped in `<document filename="..." type="...">` tags. This clearly delineates document content from conversation content, preventing the model from confusing injected context with user instructions.

4. **SSE streaming** — responses are streamed token-by-token over Server-Sent Events. The frontend uses `fetch()` + `ReadableStream` (not `EventSource`) so it can POST request bodies.

5. **Exponential backoff retry** — `deepseek_client.py` retries on 5xx and connection errors with 1s/2s/4s backoff. Client errors (4xx) are not retried.

6. **Temperature calibration** — V3 uses `temperature=0.1` for deterministic code generation. R1 uses the model default (the reasoning model needs exploration headroom).

7. **Input validation via Pydantic** — message length, session ID format, model enum, and document ID list size are all validated before reaching business logic.

8. **Role separation** — `user` content stored in session history is always the clean version (no injected XML), but the API call receives the enriched version. This prevents history from ballooning with repeated document dumps.

9. **Behavioral specificity** — the system prompt specifies not just what the model knows, but *how* it should respond (show before/after for bug fixes, use `type hints`, use CTEs over subqueries, etc.).

10. **Explicit constraints** — the system prompt ends with a `<constraints>` block that explicitly prohibits fabricating package names, guessing library behavior, and executing code.

---

## Local Development

```bash
# Clone / download the project
cd chatbot

# Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env and add your DEEPSEEK_API_KEY

# Run
uvicorn main:app --reload --port 8000

# Open
open http://localhost:8000
```

---

## Railway Deployment

### 1. Push to GitHub
```bash
git init
git add .
# Create a .gitignore that excludes .env
echo ".env" >> .gitignore
git commit -m "Initial commit"
git remote add origin https://github.com/your-username/codemind.git
git push -u origin main
```

### 2. Create Railway service
1. Go to [railway.app](https://railway.app) → New Project → Deploy from GitHub repo
2. Select your repository
3. Railway auto-detects Python via `requirements.txt`

### 3. Set environment variables
In Railway → your service → **Variables** tab, add:
```
DEEPSEEK_API_KEY = your_key_here
```
All other variables have sensible defaults.

### 4. Deploy
Railway deploys automatically on push. Check **Deployments** tab for logs.

The `/health` endpoint is used by Railway's health check.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DEEPSEEK_API_KEY` | **required** | Your DeepSeek API key |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | API base URL |
| `MAX_CONTEXT_MESSAGES` | `40` | Sliding window size |
| `MAX_RESPONSE_TOKENS` | `4096` | Max tokens per response |
| `MAX_FILE_SIZE_MB` | `15` | Upload size limit |
| `MAX_FILES_PER_SESSION` | `5` | Files per session |
| `RATE_LIMIT_PER_MINUTE` | `20` | Requests per IP per minute |
| `SESSION_TTL_HOURS` | `24` | Session expiry |

---

## API Reference

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/session` | Create new session |
| `DELETE` | `/api/session/{id}` | Delete session |
| `POST` | `/api/session/{id}/documents` | Upload document |
| `GET` | `/api/session/{id}/documents` | List documents |
| `DELETE` | `/api/session/{id}/documents/{doc_id}` | Delete document |
| `POST` | `/api/chat` | Send message (SSE stream) |
| `GET` | `/health` | Health check |

Interactive docs: `/api/docs`

---

## Known Limitations & Production Recommendations

**In-memory sessions**: Sessions are lost on Railway restart. Acceptable for an open-access tool; for production, replace `SessionManager` with Redis.

**Single worker**: `--workers 1` is intentional — in-memory rate limiting and sessions would diverge across workers. For horizontal scale, move both to Redis.

**Open access**: Anyone with the URL can use your DeepSeek API quota. Add authentication (e.g. HTTP Basic Auth via Railway's built-in protection, or a simple token check) before sharing publicly at scale.

**File processing**: Files are processed in-memory and never written to disk. The processed text (not the raw file) is stored in the session dict. This is safe but means large files use RAM.
