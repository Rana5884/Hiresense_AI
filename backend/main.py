"""
HireSense AI — FastAPI Backend
Currently a stub for future REST API expansion.
The Streamlit MVP calls ML modules directly.
To run: uvicorn backend.main:app --reload --port 8000
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="HireSense AI API",
    description="Multimodal Interview Intelligence REST API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"message": "HireSense AI API", "status": "running", "version": "1.0.0"}


@app.get("/health")
async def health():
    return {"status": "healthy"}


# Future route imports (uncomment when expanding to full API)
# from backend.routes import resume, speech, emotion, hiring, fairness, copilot
# app.include_router(resume.router, prefix="/api/resume", tags=["Resume"])
# app.include_router(speech.router, prefix="/api/speech", tags=["Speech"])
# app.include_router(emotion.router, prefix="/api/emotion", tags=["Emotion"])
# app.include_router(hiring.router, prefix="/api/hiring", tags=["Hiring"])
# app.include_router(fairness.router, prefix="/api/fairness", tags=["Fairness"])
# app.include_router(copilot.router, prefix="/api/copilot", tags=["Copilot"])
