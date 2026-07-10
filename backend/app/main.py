from fastapi import FastAPI
from pydantic import BaseModel

from backend.app.rag.rag_pipeline import answer_question


app = FastAPI(
    title="InsureIntel AI API",
    description="Backend API for the InsureIntel AI insurance and finance RAG assistant.",
    version="0.1.0",
)


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "message": "InsureIntel AI backend is running",
        "version": "0.1.0",
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):
    result = answer_question(request.question)
    return result