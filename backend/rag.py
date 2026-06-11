"""
RAG module: retrieval + LLM-based exam generation.
"""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

import chromadb
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from backend.images import get_all_images_for_nodes

CHROMA_PATH = Path("data/index")

# Standard Romanian BAC Biology chapters
BAC_CHAPTERS = [
    "Celula - structura și ultrastructura",
    "Membrana celulară și transportul prin membrană",
    "Nucleul celular și materialul genetic",
    "Diviziunea celulară - mitoza și meioza",
    "Metabolismul celular - respirația celulară",
    "Fotosinteza",
    "Sinteza proteinelor - transcripția și translația",
    "Genetica - legile lui Mendel",
    "Genetica - mutații și variabilitate",
    "Sistemul nervos",
    "Sistemul endocrin",
    "Sistemul cardiovascular",
    "Sistemul respirator",
    "Sistemul digestiv",
    "Sistemul excretor",
    "Sistemul reproducător și reproducerea",
    "Sistemul imunitar",
    "Sistemul locomotor - oase și mușchi",
    "Evoluția și selecția naturală",
    "Ecologia - ecosisteme și lanțuri trofice",
    "Biotehnologia și ingineria genetică",
    "Embriologia și dezvoltarea organismelor",
]
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_TIMEOUT = 180.0

_IMAGE_TYPES = {"completare_tabel", "asociere"}

_embed_model: HuggingFaceEmbedding | None = None
_llm: Ollama | None = None
_books_retriever: VectorIndexRetriever | None = None
_exams_retriever: VectorIndexRetriever | None = None


# ── Singletons ────────────────────────────────────────────────────────────────

def _get_embed_model() -> HuggingFaceEmbedding:
    global _embed_model
    if _embed_model is None:
        _embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
    return _embed_model


def _get_llm() -> Ollama:
    global _llm
    if _llm is None:
        _llm = Ollama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, request_timeout=OLLAMA_TIMEOUT)
    return _llm


def _build_retriever(collection_name: str, top_k: int = 5) -> VectorIndexRetriever | None:
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    try:
        chroma_collection = chroma_client.get_collection(collection_name)
    except Exception:
        return None
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(
        vector_store, storage_context=storage_context, embed_model=_get_embed_model()
    )
    return index.as_retriever(similarity_top_k=top_k)


def _get_books_retriever() -> VectorIndexRetriever | None:
    global _books_retriever
    if _books_retriever is None:
        _books_retriever = _build_retriever("books", top_k=8)
    return _books_retriever


def _get_exams_retriever() -> VectorIndexRetriever | None:
    global _exams_retriever
    if _exams_retriever is None:
        _exams_retriever = _build_retriever("exams", top_k=5)
    return _exams_retriever


def _retrieve(retriever: VectorIndexRetriever | None, query: str) -> tuple[list, str]:
    if retriever is None:
        return [], "(colecția nu este disponibilă)"
    nodes = retriever.retrieve(query)
    text = "\n\n---\n\n".join(n.get_content() for n in nodes) or "(fără rezultate)"
    return nodes, text


def is_books_indexed() -> bool:
    return _build_retriever("books", top_k=1) is not None


def is_exams_indexed() -> bool:
    return _build_retriever("exams", top_k=1) is not None


# ── JSON helpers ──────────────────────────────────────────────────────────────

def _extract_json_array(text: str) -> list:
    stripped = text.strip()
    try:
        data = json.loads(stripped)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped)
    if match:
        try:
            data = json.loads(match.group(1).strip())
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass
    start, end = stripped.find("["), stripped.rfind("]")
    if start != -1 and end > start:
        try:
            data = json.loads(stripped[start:end + 1])
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass
    return []


# ── Images ────────────────────────────────────────────────────────────────────

def _attach_images_to_exam(exam: dict, theme_node_groups: list[list]) -> dict:
    """Distribute retrieved images across qualifying sub_items, scoped per theme.

    Each theme covers a different chapter, so images must be drawn only from
    that theme's own retrieved nodes — pooling all chapters together caused
    e.g. muscle-anatomy images to illustrate genetics questions.
    """
    themes = exam.get("themes", [])
    for i, theme in enumerate(themes):
        nodes = theme_node_groups[i] if i < len(theme_node_groups) else []
        images = get_all_images_for_nodes(nodes)

        qualifying = []
        for item in theme.get("items", []):
            for sub in item.get("sub_items", []):
                if sub.get("type") in _IMAGE_TYPES:
                    qualifying.append(sub)
                else:
                    sub.setdefault("images", [])

        if qualifying and images:
            n = len(qualifying)
            base, remainder = divmod(len(images), n)
            idx = 0
            for j, sub in enumerate(qualifying):
                count = base + (1 if j < remainder else 0)
                sub["images"] = images[idx: idx + count]
                idx += count
        else:
            for sub in qualifying:
                sub.setdefault("images", [])

    return exam


def exam_themes(structure: dict) -> list[dict]:
    """Read the theme list, falling back to the legacy 'sections' key.

    Exams generated before the schema rename were persisted with a top-level
    "sections" key — keep them readable rather than orphaning that history.
    """
    return structure.get("themes") or structure.get("sections", [])


def strip_answers(themes: list[dict]) -> list[dict]:
    """Return a deep copy of themes with correct answers removed."""
    import copy
    result = copy.deepcopy(themes)
    for theme in result:
        for item in theme.get("items", []):
            for sub in item.get("sub_items", []):
                sub.pop("answer", None)
    return result


# ── Exam generation ───────────────────────────────────────────────────────────

_THEME_EXAMPLE = """{
  "title": "Structura și funcțiile celulei",
  "items": [
    {
      "points": 6,
      "context": "Celula este unitatea de bază a vieții.",
      "sub_items": [
        {"type": "definitie", "text": "Definește termenul 'membrană celulară'.", "answer": "Membrana celulară este..."},
        {"type": "scurt", "text": "Numește 3 organite ale celulei eucariote.", "answer": "1. Mitocondria 2. Ribozomii 3. Reticulul endoplasmatic"}
      ]
    },
    {
      "points": 8,
      "context": "",
      "sub_items": [
        {"type": "completare_tabel", "text": "Completează tabelul cu diferențele dintre celula procariotă și eucariotă.\\nCriterii:\\n- Prezența nucleului\\n- Organite membranoase\\n- Dimensiunea celulei", "answer": "Procariotă: fără nucleu, fără organite membranoase, mică. Eucariotă: nucleu delimitat, organite membranoase prezente, mai mare."}
      ]
    }
  ]
}"""

_THEME_ITEM_COUNT = 6
_THEME_MAX_ATTEMPTS = 2


def pick_exam_chapters(topic: str | None = None) -> tuple[str, str]:
    """Return two distinct chapter topics for the two exam sections."""
    if topic:
        # User specified a topic — use it for section 1, pick a random different one for section 2
        others = [c for c in BAC_CHAPTERS if c.lower() != topic.lower()]
        return topic, random.choice(others)
    return tuple(random.sample(BAC_CHAPTERS, 2))  # type: ignore[return-value]


def _extract_theme_json(text: str) -> dict | None:
    stripped = text.strip()
    try:
        data = json.loads(stripped)
        if isinstance(data, dict) and "items" in data:
            return data
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped)
    if match:
        try:
            data = json.loads(match.group(1).strip())
            if isinstance(data, dict) and "items" in data:
                return data
        except json.JSONDecodeError:
            pass
    start, end = stripped.find("{"), stripped.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(stripped[start:end + 1])
            if isinstance(data, dict) and "items" in data:
                return data
        except json.JSONDecodeError:
            pass
    return None


def _generate_theme(chapter: str, book_content: str, exam_examples: str) -> dict | None:
    """Ask the LLM for a single theme's items (no numbering — that's assigned later)."""
    prompt = f"""Ești un profesor de biologie pentru BAC Moldova.
Creează O SINGURĂ temă (secțiune) de test, EXCLUSIV despre: {chapter}

CONȚINUT DIN MANUAL:
{book_content}

EXEMPLE DIN EXAMENE REALE BAC:
{exam_examples}

INSTRUCȚIUNI:
- ATENȚIE: exemplul JSON de mai jos arată DOAR structura/formatul așteptat — NU este despre tema ta. Exemplul e despre "Structura și funcțiile celulei" (membrană celulară, celulă procariotă/eucariotă etc). NU prelua acel subiect, acele întrebări sau acel tabel — ele sunt IREVELANTE pentru tema ta. Generează itemi 100% noi, originali, bazați STRICT pe CONȚINUTUL DIN MANUAL de mai sus, despre {chapter}
- Tema trebuie să conțină exact {_THEME_ITEM_COUNT} itemi
- Fiecare item are FIE un singur sub-item, FIE 2-3 sub-itemi — variază între cele două forme, ca într-un test BAC real
- NU adăuga câmpurile "id" sau "ref" la itemi/sub-itemi — sistemul le atribuie automat
- Fiecare sub-item are EXACT trei câmpuri: "type", "text", "answer" — NU adăuga alte câmpuri (ex: "A", "B", "options", "columns") indiferent de tip; toată informația (inclusiv coloanele de la 'asociere' sau criteriile de la 'completare_tabel') intră ca text simplu în câmpul "text", exact ca în exemplu
- Tipuri disponibile pentru sub-itemi: completare_tabel, asociere, definitie, scurt, argumentare, enumera
- Atribuie puncte realiste fiecărui item (3-10 puncte)
- Include răspunsuri corecte și complete la fiecare sub-item
- IMPORTANT pentru tip 'asociere': câmpul "text" TREBUIE să conțină explicit elementele din Coloana A (numerotate 1, 2, 3...) și descrierile din Coloana B (notate a, b, c...) — elevul nu are acces la alte surse
- IMPORTANT pentru tip 'completare_tabel': câmpul "text" TREBUIE să listeze explicit criteriile/rândurile tabelului (ex: "Criterii:\\n- Criteriu 1\\n- Criteriu 2") — fără criterii explicite exercițiul nu are sens
- CRITIC pentru formatul JSON: dacă un text are mai multe rânduri, folosește secvența ESCAPED "\\n" (backslash + n, ca text literal în interiorul șirului JSON) — NU insera o rupere de linie reală (Enter) în mijlocul unui șir JSON, altfel JSON-ul devine invalid
- Răspunde DOAR în limba română
- Răspunde DOAR cu JSON valid, fără text suplimentar

FORMAT OBLIGATORIU — copiază STRUCTURA (cheile JSON, ierarhia), dar înlocuiește COMPLET conținutul (titlu, întrebări, răspunsuri) cu {_THEME_ITEM_COUNT} itemi originali despre {chapter}:
{_THEME_EXAMPLE}"""

    for attempt in range(_THEME_MAX_ATTEMPTS):
        raw = str(_get_llm().complete(prompt))
        theme = _extract_theme_json(raw)
        if theme and theme.get("items"):
            return theme
    return None


def _finalize_theme(theme: dict | None, theme_id: int, title_fallback: str, start_id: int) -> tuple[dict, int]:
    """Assign sequential item ids and sub_item refs, continuing the global numbering.

    Numbering is derived purely from item position rather than trusted from the
    LLM — a small model can't reliably track a running count across a long
    generation, but a simple position -> id/ref mapping is always correct.
    """
    items = theme.get("items") if theme else None
    if not items:
        items = [{
            "points": 10,
            "context": "",
            "sub_items": [{"type": "open", "text": f"Discută despre: {title_fallback}", "answer": ""}],
        }]

    next_id = start_id
    for item in items:
        item["id"] = next_id
        subs = item.get("sub_items") or []
        if len(subs) == 1:
            subs[0]["ref"] = str(next_id)
        else:
            for j, sub in enumerate(subs):
                sub["ref"] = f"{next_id}{chr(ord('a') + j)}"
        next_id += 1

    return {"id": theme_id, "title": (theme or {}).get("title") or title_fallback, "items": items}, next_id


def generate_exam(topic: str | None = None) -> tuple[dict, str]:
    """Generate a full nested BAC-style exam and attach images.
    Returns (exam_structure, display_topic).
    """
    chapter1, chapter2 = pick_exam_chapters(topic)
    display_topic = f"{chapter1} / {chapter2}"

    book_nodes1, book_content1 = _retrieve(_get_books_retriever(), chapter1)
    book_nodes2, book_content2 = _retrieve(_get_books_retriever(), chapter2)
    _, exam_examples1 = _retrieve(_get_exams_retriever(), chapter1)
    _, exam_examples2 = _retrieve(_get_exams_retriever(), chapter2)

    raw_theme1 = _generate_theme(chapter1, book_content1, exam_examples1)
    raw_theme2 = _generate_theme(chapter2, book_content2, exam_examples2)

    theme1, next_id = _finalize_theme(raw_theme1, 1, chapter1, 1)
    theme2, _ = _finalize_theme(raw_theme2, 2, chapter2, next_id)

    exam = {"themes": [theme1, theme2]}
    return _attach_images_to_exam(exam, [book_nodes1, book_nodes2]), display_topic


# ── Legacy flat-question endpoints (kept for compatibility) ───────────────────

def _fallback_question(raw_text: str) -> list[dict]:
    return [{"id": 1, "type": "open", "text": raw_text.strip(), "answer": "", "explanation": "", "needs_image": False}]


def _attach_images_flat(questions: list[dict], book_nodes: list) -> list[dict]:
    all_images = get_all_images_for_nodes(book_nodes)
    qualifying = [q for q in questions if q.get("type") in _IMAGE_TYPES]

    if qualifying and all_images:
        n = len(qualifying)
        base, remainder = divmod(len(all_images), n)
        idx = 0
        for i, q in enumerate(qualifying):
            count = base + (1 if i < remainder else 0)
            q["images"] = all_images[idx: idx + count]
            idx += count

    for q in questions:
        q.setdefault("images", [])
        q.pop("needs_image", None)

    return questions


_FLAT_SCHEMA = """{
  "id": <number>,
  "type": "<completare_tabel|asociere|definitie|argumentare|analiza|genetica|open>",
  "text": "<question text>",
  "answer": "<correct answer>",
  "explanation": "<short explanation>",
  "needs_image": <true|false>
}"""


def generate_questions(topic: str, count: int) -> list[dict]:
    book_nodes, book_content = _retrieve(_get_books_retriever(), topic)
    _, exam_examples = _retrieve(_get_exams_retriever(), topic)

    prompt = f"""Ești un profesor de biologie pentru BAC Moldova.
Generează exact {count} întrebări de examen despre: {topic}

CONȚINUT DIN MANUAL:
{book_content}

EXEMPLE BAC:
{exam_examples}

INSTRUCȚIUNI:
- Folosește EXCLUSIV informațiile din manual
- Variază tipurile de întrebări
- Include răspuns corect și explicație scurtă
- Răspunde DOAR în română
- Setează needs_image: true DOAR pentru întrebări despre structuri vizuale

RĂSPUNDE DOAR CU UN ARRAY JSON VALID:
[{_FLAT_SCHEMA}]"""

    raw = str(_get_llm().complete(prompt))
    questions = _extract_json_array(raw)

    if not questions:
        questions = _fallback_question(raw)

    for i, q in enumerate(questions):
        q.setdefault("id", i + 1)
        q.setdefault("type", "open")
        q.setdefault("text", "")
        q.setdefault("answer", "")
        q.setdefault("explanation", "")
        q.setdefault("needs_image", False)

    return _attach_images_flat(questions, book_nodes)


def generate_from_text(text: str, count: int) -> list[dict]:
    _, exam_examples = _retrieve(_get_exams_retriever(), text[:512])

    prompt = f"""Ești un profesor de biologie pentru BAC Moldova.
Generează exact {count} întrebări bazate pe textul următor:

TEXT:
{text}

EXEMPLE BAC:
{exam_examples}

Răspunde DOAR cu un array JSON valid. Schema fiecărui element:
{_FLAT_SCHEMA}"""

    raw = str(_get_llm().complete(prompt))
    questions = _extract_json_array(raw)

    if not questions:
        questions = _fallback_question(raw)

    for i, q in enumerate(questions):
        q.setdefault("id", i + 1)
        q.setdefault("type", "open")
        q.setdefault("text", "")
        q.setdefault("answer", "")
        q.setdefault("explanation", "")
        q["images"] = []
        q.pop("needs_image", None)

    return questions
