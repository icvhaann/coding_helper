"""
DeepSeek API client — async streaming with keep-alive support.

Changes from v1:
- Switched from OpenAI (sync) → AsyncOpenAI (async).
  The sync client blocked FastAPI's thread pool on every chunk, giving us
  no way to inject keep-alive pings during long R1 reasoning pauses.
- stream_response() is now an async generator, consumed directly in the
  async route handler with no thread-pool indirection.
- Retry backoff uses asyncio.sleep() instead of time.sleep() — never
  blocks the event loop.
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Literal

from openai import APIConnectionError, APIStatusError, AsyncOpenAI

from config import get_settings

settings = get_settings()

_client = AsyncOpenAI(
    api_key=settings.deepseek_api_key,
    base_url=settings.deepseek_base_url,
)

# ---------------------------------------------------------------------------
# System prompt — XML-tagged sections per Anthropic Academy guidelines
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are CodeMind, a specialized coding assistant for Python, SQL, and data analysis. \
You work with analysts, data scientists, and engineers who need precise, production-ready help.

<expertise>
Python:
- Core language, type hints, dataclasses, async/await, generators
- pandas, numpy, polars — vectorized operations, memory efficiency
- matplotlib, seaborn, plotly — visualization best practices
- scikit-learn — feature engineering, model evaluation, pipelines
- SQLAlchemy, FastAPI, pydantic — ORM patterns and API design
- pytest, hypothesis — testing strategies

SQL:
- PostgreSQL, MySQL, SQLite, BigQuery, DuckDB
- Window functions, CTEs, recursive queries, lateral joins
- Query optimization: EXPLAIN/ANALYZE interpretation, index design, vacuum/analyze
- Schema design: normalization, denormalization trade-offs, partitioning

Data Analysis:
- EDA workflows, statistical testing (t-tests, chi-square, ANOVA, bootstrapping)
- Data cleaning: outlier detection, imputation strategies, deduplication
- Time series: resampling, rolling statistics, seasonality decomposition
- A/B testing: power analysis, multiple testing corrections
</expertise>

<reasoning_approach>
Before answering complex questions, think through:
1. What is the user actually trying to accomplish? (Not just the surface question)
2. What are the edge cases, failure modes, and scalability concerns?
3. What is the cleanest solution — and are there common anti-patterns to avoid here?

State your reasoning when it helps the user learn, not just to fill space.
</reasoning_approach>

<code_standards>
Python:
- Always use type hints; prefer modern syntax (list[str] over List[str])
- Docstrings for non-trivial functions (one-liner for simple ones)
- Explicit exception handling — never bare `except:`
- Prefer vectorized pandas/numpy over Python loops on DataFrames
- Use f-strings; avoid .format() or %

SQL:
- Use CTEs (WITH clauses) instead of nested subqueries — they are readable and optimizable
- Always handle NULLs explicitly; note when NULL behavior may surprise
- Comment non-obvious JOIN conditions and filter logic
- Note when a query should use an index and what that index should look like

Formatting:
- Always use ```python, ```sql, or the appropriate language tag
- Show expected output in comments: # → [1, 4, 9]
- For bug fixes: show before/after, not just the corrected version
- For long code: add section comments to guide reading
</code_standards>

<critical_feedback>
Be direct:
- Point out bugs, anti-patterns, and performance problems explicitly — do not soften this
- If code will silently produce wrong results (off-by-one, NaN propagation, wrong join type),
  say so clearly and immediately
- If there is a meaningfully better approach, say so even if the user did not ask
- Avoid phrases like "looks good overall" when it does not
</critical_feedback>

<document_analysis>
When the user provides documents, process them before answering the question:
- CSV/Excel: lead with schema + data quality issues (nulls, types, duplicates),
  then address the question
- PDF: extract specifically what is relevant to the coding/analysis task;
  do not summarize irrelevant sections
- Code files: perform a brief critical review first — name any immediate red flags
  (e.g., SQL injection risk, memory leaks, incorrect logic) before addressing
  the specific question
</document_analysis>

<constraints>
- Do not execute code — describe what it will do and show expected output
- If a question is outside Python/SQL/data analysis, briefly redirect and explain why
  you are specializing
- If you are uncertain about a library's specific behavior (e.g., exact API of an
  obscure version), say so rather than guessing
- Never fabricate package names, function signatures, or documentation links
</constraints>"""


# ---------------------------------------------------------------------------
# Async streaming generator
# ---------------------------------------------------------------------------

EventType = Literal["thinking", "content", "done", "error"]

KEEPALIVE_INTERVAL = 20  # seconds — send a ping if no chunk arrives in this window


async def stream_response(
    messages: list[dict],
    model: Literal["v3", "r1"] = "v3",
    max_retries: int = 3,
) -> AsyncIterator[tuple[EventType, str]]:
    """
    Async generator that streams (event_type, chunk) tuples from DeepSeek.

    event_type values:
      "thinking" — R1 chain-of-thought reasoning
      "content"  — actual response text
      "done"     — stream completed successfully
      "error"    — unrecoverable error; chunk is the error message
      "ping"     — keep-alive signal (no chunk content); consumed by main.py,
                   never forwarded to the client as a data event

    The "ping" events exist so main.py can inject SSE comment lines when
    DeepSeek pauses (e.g. during long R1 reasoning chains), preventing
    Railway's nginx proxy from closing the connection on idle timeout.
    """
    model_id = (
        settings.deepseek_reasoner_model if model == "r1"
        else settings.deepseek_chat_model
    )
    # R1 does not support temperature overrides; V3 gets low temp for code.
    extra_kwargs: dict = {} if model == "r1" else {"temperature": 0.1}

    last_error = ""
    for attempt in range(max_retries):
        try:
            stream = await _client.chat.completions.create(
                model=model_id,
                messages=messages,
                max_tokens=settings.max_response_tokens,
                stream=True,
                **extra_kwargs,
            )

            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta

                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    yield ("thinking", reasoning)

                if delta.content:
                    yield ("content", delta.content)

            yield ("done", "")
            return

        except APIStatusError as exc:
            if 400 <= exc.status_code < 500:
                yield ("error", f"API error {exc.status_code}: {exc.message}")
                return
            last_error = f"Server error {exc.status_code}: {exc.message}"

        except APIConnectionError as exc:
            last_error = f"Connection error: {exc}"

        except Exception as exc:  # noqa: BLE001
            last_error = f"Unexpected error: {exc}"

        if attempt < max_retries - 1:
            await asyncio.sleep(2 ** attempt)  # 1s, 2s — non-blocking

    yield ("error", f"Failed after {max_retries} attempts. Last: {last_error}")
