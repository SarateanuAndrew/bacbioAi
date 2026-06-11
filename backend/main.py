"""
FastAPI entry point.
Run: python -m uvicorn backend.main:app --reload --port 8000
"""

from __future__ import annotations

from datetime import datetime

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend import rag
from backend.auth import create_token, get_current_user, hash_password, verify_password
from backend.database import Exam, ExamAnswer, User, get_db, init_db
from backend.grading import grade_exam
from backend.schemas import (
    AnswerItem,
    ExamMetaResponse,
    ExamResponse,
    GradedAnswer,
    LoginRequest,
    RegisterRequest,
    ResultsResponse,
    StartExamRequest,
    SubmitRequest,
    TokenResponse,
    UserResponse,
)

app = FastAPI(title="BAC Biologie AI", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    init_db()


# ── Auth ──────────────────────────────────────────────────────────────────────

@app.post("/auth/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
def register(req: RegisterRequest, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == req.email).first():
        raise HTTPException(status_code=400, detail="Email deja înregistrat.")
    if db.query(User).filter(User.username == req.username).first():
        raise HTTPException(status_code=400, detail="Username deja folosit.")

    user = User(
        email=req.email,
        username=req.username,
        password_hash=hash_password(req.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    return TokenResponse(
        access_token=create_token(user.id),
        user_id=user.id,
        username=user.username,
    )


@app.post("/auth/login", response_model=TokenResponse)
def login(req: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Email sau parolă incorectă.")

    return TokenResponse(
        access_token=create_token(user.id),
        user_id=user.id,
        username=user.username,
    )


@app.get("/auth/me", response_model=UserResponse)
def me(current_user: User = Depends(get_current_user)):
    return current_user


# ── Exams ─────────────────────────────────────────────────────────────────────

@app.post("/exams/start", response_model=ExamResponse, status_code=status.HTTP_201_CREATED)
def start_exam(
    req: StartExamRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    try:
        structure, topic_label = rag.generate_exam(topic=req.topic)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    exam = Exam(
        user_id=current_user.id,
        topic=topic_label,
        structure=structure,
    )
    db.add(exam)
    db.commit()
    db.refresh(exam)

    return ExamResponse(
        id=exam.id,
        topic=exam.topic,
        generated_at=exam.generated_at,
        completed_at=exam.completed_at,
        score=exam.score,
        themes=rag.strip_answers(rag.exam_themes(structure)),
    )


@app.get("/exams/", response_model=list[ExamMetaResponse])
def list_exams(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    exams = db.query(Exam).filter(Exam.user_id == current_user.id).order_by(Exam.generated_at.desc()).all()
    return exams


@app.get("/exams/{exam_id}", response_model=ExamResponse)
def get_exam(
    exam_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    exam = db.query(Exam).filter(Exam.id == exam_id, Exam.user_id == current_user.id).first()
    if not exam:
        raise HTTPException(status_code=404, detail="Testul nu a fost găsit.")

    return ExamResponse(
        id=exam.id,
        topic=exam.topic,
        generated_at=exam.generated_at,
        completed_at=exam.completed_at,
        score=exam.score,
        themes=rag.strip_answers(rag.exam_themes(exam.structure)),
    )


@app.post("/exams/{exam_id}/submit", response_model=ResultsResponse)
def submit_exam(
    exam_id: str,
    req: SubmitRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    exam = db.query(Exam).filter(Exam.id == exam_id, Exam.user_id == current_user.id).first()
    if not exam:
        raise HTTPException(status_code=404, detail="Testul nu a fost găsit.")
    if exam.completed_at is not None:
        raise HTTPException(status_code=400, detail="Testul a fost deja trimis.")

    answers_dicts = [{"ref": a.ref, "answer": a.answer} for a in req.answers]
    score, graded = grade_exam(exam.structure, answers_dicts)

    # Persist answers
    for g in graded:
        db.add(ExamAnswer(
            exam_id=exam.id,
            item_ref=g["ref"],
            user_answer=g["user_answer"],
            grade=g["grade"],
            feedback=g["feedback"],
        ))

    exam.score = score
    exam.completed_at = datetime.utcnow()
    db.commit()

    return ResultsResponse(
        exam_id=exam.id,
        score=score,
        answers=[GradedAnswer(**g) for g in graded],
    )


@app.get("/exams/{exam_id}/results", response_model=ResultsResponse)
def get_results(
    exam_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    exam = db.query(Exam).filter(Exam.id == exam_id, Exam.user_id == current_user.id).first()
    if not exam:
        raise HTTPException(status_code=404, detail="Testul nu a fost găsit.")
    if exam.completed_at is None:
        raise HTTPException(status_code=400, detail="Testul nu a fost încă trimis.")

    stored = db.query(ExamAnswer).filter(ExamAnswer.exam_id == exam_id).all()

    from backend.grading import collect_sub_items
    sub_items = collect_sub_items(rag.exam_themes(exam.structure))

    answers = [
        GradedAnswer(
            ref=a.item_ref,
            grade=a.grade or "incorrect",
            feedback=a.feedback or "",
            user_answer=a.user_answer,
            correct_answer=sub_items.get(a.item_ref, {}).get("answer", ""),
        )
        for a in stored
    ]

    return ResultsResponse(exam_id=exam.id, score=exam.score or 0.0, answers=answers)


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "gemma3:4b",
        "books_indexed": rag.is_books_indexed(),
        "exams_indexed": rag.is_exams_indexed(),
    }


# ── Legacy endpoints (flat question format) ───────────────────────────────────

class GenerateRequest(BaseModel):
    topic: str = Field(..., min_length=1)
    count: int = Field(5, ge=1, le=20)


class GenerateFromTextRequest(BaseModel):
    text: str = Field(..., min_length=1)
    count: int = Field(5, ge=1, le=20)


@app.post("/generate")
def generate(req: GenerateRequest):
    try:
        questions = rag.generate_questions(topic=req.topic, count=req.count)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"topic": req.topic, "questions": questions}


@app.post("/generate-from-text")
def generate_from_text(req: GenerateFromTextRequest):
    try:
        questions = rag.generate_from_text(text=req.text, count=req.count)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"questions": questions}
