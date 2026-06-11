"""Pydantic request/response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, EmailStr, Field


# ── Auth ──────────────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email: EmailStr
    username: str = Field(..., min_length=3, max_length=50)
    password: str = Field(..., min_length=6)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    username: str


class UserResponse(BaseModel):
    model_config = {"from_attributes": True}

    id: str
    email: str
    username: str
    created_at: datetime


# ── Exam ──────────────────────────────────────────────────────────────────────

class StartExamRequest(BaseModel):
    topic: str | None = Field(None, description="Subiectul testului; dacă lipsește, se alege aleatoriu")


class ExamMetaResponse(BaseModel):
    model_config = {"from_attributes": True}

    id: str
    topic: str
    generated_at: datetime
    completed_at: datetime | None
    score: float | None


class ExamResponse(BaseModel):
    id: str
    topic: str
    generated_at: datetime
    completed_at: datetime | None
    score: float | None
    themes: list[dict[str, Any]]


# ── Submit & Results ──────────────────────────────────────────────────────────

class AnswerItem(BaseModel):
    ref: str = Field(..., description="Referința sub-itemului, ex: '1a', '2b'")
    answer: str


class SubmitRequest(BaseModel):
    answers: list[AnswerItem]


class GradedAnswer(BaseModel):
    ref: str
    grade: str
    feedback: str
    user_answer: str
    correct_answer: str


class ResultsResponse(BaseModel):
    exam_id: str
    score: float
    answers: list[GradedAnswer]
