from __future__ import annotations
from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=36, max_length=36)
    message: str = Field(..., min_length=1, max_length=32_000)
    model: Literal["v3", "r1"] = "v3"
    document_ids: list[str] = Field(default_factory=list, max_length=5)

class SessionResponse(BaseModel):
    session_id: str
    created_at: datetime

class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    details: dict