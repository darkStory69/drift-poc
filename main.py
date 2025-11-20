from fastapi import FastAPI
from pydantic import BaseModel
from combined_drift_engine import analyze_governance_window

app = FastAPI(
    title="Governance Drift Detection API",
    version="1.0",
    description="FastAPI backend for ML + Embedding + Ollama drift detection engine."
)

class DriftRequest(BaseModel):
    text: str
    skipped: float
    emergency: int
    after_hours: float

class DriftResponse(BaseModel):
    drift_score: float
    root_causes: list
    recommended_actions: list
    confidence: float
    ml_drift_score: float
    embedding_drift_score: float
    combined_drift_score: float


@app.get("/")
def home():
    return {"message": "Governance Drift API is running!"}


@app.post("/analyze", response_model=DriftResponse)
def analyze(data: DriftRequest):
    response = analyze_governance_window(
        window_text=data.text,
        skipped=data.skipped,
        emergency=data.emergency,
        after_hours=data.after_hours
    )
    return response
