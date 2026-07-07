from fastapi import FastAPI

app = FastAPI(
    title="InsureIntel AI API",
    description="Backend API for the InsureIntel AI insurance and finance RAG assistant.",
    version="0.1.0",
)


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "message": "InsureIntel AI backend is running",
        "version": "0.1.0",
    }