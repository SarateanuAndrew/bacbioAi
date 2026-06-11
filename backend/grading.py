"""Answer grading via LLM semantic comparison."""

from __future__ import annotations

import json
import os
import re

from llama_index.llms.ollama import Ollama

from backend import rag

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

_llm: Ollama | None = None


def _get_llm() -> Ollama:
    global _llm
    if _llm is None:
        _llm = Ollama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, request_timeout=60.0)
    return _llm


def _parse_grade_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r'\{[^}]+\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    lower = text.lower()
    if "correct" in lower and "partial" not in lower:
        grade = "correct"
    elif "partial" in lower:
        grade = "partial"
    else:
        grade = "incorrect"
    return {"grade": grade, "feedback": text[:200]}


def grade_answer(question_text: str, correct_answer: str, user_answer: str) -> dict:
    """Grade one answer. Returns {"grade": ..., "feedback": ...}."""
    if not user_answer.strip():
        return {"grade": "incorrect", "feedback": "Niciun răspuns furnizat."}

    prompt = f"""Ești un profesor de biologie. Evaluează răspunsul elevului.

Întrebare: {question_text}
Răspuns corect: {correct_answer}
Răspuns elev: {user_answer}

Evaluează ca:
- "correct" — răspuns complet și corect
- "partial" — parțial corect sau incomplet
- "incorrect" — greșit sau irelevant

Răspunde DOAR cu JSON valid:
{{"grade": "correct|partial|incorrect", "feedback": "explicație scurtă în română"}}"""

    raw = str(_get_llm().complete(prompt))
    return _parse_grade_json(raw)


def collect_sub_items(themes: list[dict]) -> dict[str, dict]:
    """Return a flat map of ref -> sub_item for the whole exam."""
    result = {}
    for theme in themes:
        for item in theme.get("items", []):
            for sub in item.get("sub_items", []):
                ref = sub.get("ref", "")
                if ref:
                    result[ref] = sub
    return result


def grade_exam(exam_structure: dict, answers: list[dict]) -> tuple[float, list[dict]]:
    """
    Grade all submitted answers.
    Returns (score_percent 0-100, list of graded answer dicts).
    """
    sub_items = collect_sub_items(rag.exam_themes(exam_structure))
    answer_map = {a["ref"]: a["answer"] for a in answers}

    graded = []
    correct_count = 0
    partial_count = 0
    total = len(sub_items)

    for ref, sub in sub_items.items():
        user_ans = answer_map.get(ref, "")
        result = grade_answer(sub.get("text", ""), sub.get("answer", ""), user_ans)
        grade = result.get("grade", "incorrect")

        if grade == "correct":
            correct_count += 1
        elif grade == "partial":
            partial_count += 1

        graded.append({
            "ref": ref,
            "grade": grade,
            "feedback": result.get("feedback", ""),
            "user_answer": user_ans,
            "correct_answer": sub.get("answer", ""),
        })

    score = 0.0 if total == 0 else round((correct_count + partial_count * 0.5) / total * 100, 1)
    return score, graded
