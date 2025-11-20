# combined_drift_engine.py
# Full combined drift engine:
# - uses basic_drift_no_torch.predict_alert (TF-IDF + RandomForest)
# - computes semantic embedding drift (all-MiniLM-L6-v2)
# - calls Ollama (mistral/llama3) via streaming-safe API
# - returns final JSON with ml_drift_score, embedding_drift_score, combined drift and explanations

import os
import json
import requests
import numpy as np
import pandas as pd

from basic_drift_no_torch import predict_alert

# Embedding model
from sentence_transformers import SentenceTransformer

LLM_MODEL = "mistral"        # or "llama3"
BASELINE_FILE = "artifacts/baseline_embedding.npy"
HISTORICAL_CSV = "historical_windows.csv"  # created earlier (synthetic if not provided)

# Load embedding model once
print("Loading embedding model (this may download model files on first run)...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model loaded.")

def call_llm(window_text, drift_score, root_causes, recommended_actions, confidence):
    """
    Calls Ollama local LLM and returns clean JSON ONLY.
    Handles streaming output from Ollama (collects chunks).
    """
    prompt = f"""
You are Governance Drift Sentinel.
You MUST return JSON ONLY. No explanation, no markdown, no extra text.

Analyze this governance window:

{window_text}

Here are the ML signals:
- drift_score (ML or combined): {drift_score}
- root_causes (ML): {root_causes}
- recommended_actions (ML): {recommended_actions}
- confidence (ML): {confidence}

Return JSON ONLY in this exact format:

{{
 "drift_score": <float between 0-1>,
 "root_causes": [<list of strings>],
 "recommended_actions": [<list of strings>],
 "confidence": <float between 0-1>
}}
"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "temperature": 0.2,
                "stream": True
            },
            stream=True,
            timeout=120
        )
    except Exception as e:
        print("Error connecting to Ollama. Is ollama running and model pulled? ->", e)
        raise

    full_output = ""
    for line in response.iter_lines():
        if not line:
            continue
        try:
            chunk = json.loads(line.decode("utf-8"))
            full_output += chunk.get("response", "")
        except:
            try:
                full_output += line.decode("utf-8")
            except:
                pass

    raw = full_output.strip()

    if "```" in raw:
        pieces = raw.split("```")
        for p in pieces:
            if "{" in p and "}" in p:
                raw = p.replace("json", "").strip()
                break

    try:
        return json.loads(raw)
    except:
        print("❌ LLM returned invalid JSON:")
        print(raw)
        raise

def get_embedding(text: str):
    return embedder.encode([str(text)], show_progress_bar=False)[0]

def cosine_similarity(a, b):
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)

def embedding_drift_score(current_embedding, baseline_embedding):
    sim = cosine_similarity(current_embedding, baseline_embedding)
    return float(max(0.0, min(1.0, 1.0 - sim)))

def compute_baseline_embedding():
    os.makedirs("artifacts", exist_ok=True)

    if os.path.exists(BASELINE_FILE):
        print("Loaded baseline embedding from cache.")
        return np.load(BASELINE_FILE)

    print("Computing baseline embedding from historical windows...")
    df = pd.read_csv(HISTORICAL_CSV)
    embeddings = []

    for text in df["window_text"].astype(str).tolist():
        embeddings.append(get_embedding(text))

    embeddings = np.array(embeddings)
    baseline = np.mean(embeddings, axis=0)
    np.save(BASELINE_FILE, baseline)

    print("Baseline embedding computed and cached.")
    return baseline

def analyze_governance_window(window_text, skipped, emergency, after_hours):
    # 1) ML drift
    ml_result = predict_alert(
        window_text,
        skipped_approvals_delta=skipped,
        emergency_without_CAB_count=emergency,
        after_hours_critical_delta=after_hours
    )

    # 2) Embedding drift
    current_emb = get_embedding(window_text)
    baseline_emb = compute_baseline_embedding()
    emb_drift = embedding_drift_score(current_emb, baseline_emb)

    # 3) Combine
    combined_drift = max(ml_result["drift_score"], emb_drift)

    # 4) LLM formatting
    final_json = call_llm(
        window_text=window_text,
        drift_score=round(combined_drift, 4),
        root_causes=ml_result["root_causes"],
        recommended_actions=ml_result["recommended_actions"],
        confidence=round(ml_result["confidence"], 4)
    )

    final_json["ml_drift_score"] = round(ml_result["drift_score"], 4)
    final_json["embedding_drift_score"] = round(emb_drift, 4)
    final_json["combined_drift_score"] = round(combined_drift, 4)

    return final_json

if __name__ == "__main__":
    sample_text = (
        "TL approver skipped in 12% of changes. "
        "6 emergency changes without CAB. "
        "After-hours approvals increased by 10%."
    )

    print("Running combined drift analysis...\n")
    result = analyze_governance_window(sample_text, 12, 6, 10)

    print("\nFinal Governance Drift JSON:\n")
    print(json.dumps(result, indent=2))

