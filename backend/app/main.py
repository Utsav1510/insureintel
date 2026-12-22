from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from backend.app.config import insurer_filter_enabled
from backend.app.rag.rag_pipeline import answer_question
from backend.app.rag.retriever import list_insurers


app = FastAPI(
    title="InsureIntel AI API",
    description="Backend API for the InsureIntel AI insurance and finance RAG assistant.",
    version="0.1.0",
)


class QuestionRequest(BaseModel):
    question: str
    simple_mode: bool = False
    insurer: str | None = None


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "message": "InsureIntel AI backend is running",
        "version": "0.1.0",
    }


@app.get("/insurers")
def get_insurers():
    """Insurers the user can filter by. Empty when the filter is switched off."""
    enabled = insurer_filter_enabled()

    return {"enabled": enabled, "insurers": list_insurers() if enabled else []}


@app.post("/ask")
def ask_question(request: QuestionRequest):
    if request.insurer and not insurer_filter_enabled():
        raise HTTPException(
            status_code=400,
            detail="Filtering by insurer is off. Set INSURER_FILTER_ENABLED=true.",
        )

    result = answer_question(
        question=request.question,
        simple_mode=request.simple_mode,
        insurer=request.insurer,
    )
    return result