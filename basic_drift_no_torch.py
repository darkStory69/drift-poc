"""
basic_drift_no_torch.py
A minimal, local TF-IDF + RandomForest pipeline for Governance Drift Sentinel POC.
No OpenAI, no torch. Runs on CPU (works fine on your machine).

- Trains on a tiny synthetic dataset (created automatically).
- Saves models to artifacts/.
- Exposes predict_alert(window_text, skipped, emerg, after) -> JSON-like dict.
- Run: python basic_drift_no_torch.py
"""

import os
import json
import random
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
import joblib

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ---------- synthetic dataset (if you don't have CSV) ----------
CSV = "historical_windows.csv"
def create_synthetic_csv(path: str, n: int = 60):
    rows = []
    for i in range(n):
        skips = round(abs(random.gauss(3, 3)) + (random.random() < 0.25) * random.uniform(4,12), 2)
        emerg = int(np.random.poisson(0.8) + (random.random() < 0.2) * random.randint(1,6))
        after = round(abs(random.gauss(0,2)) + (random.random() < 0.2) * random.uniform(2,10), 2)
        parts = []
        if skips > 0.5:
            parts.append(f"TL approver skipped in {skips}% of changes")
        if emerg > 0:
            parts.append(f"{emerg} emergency changes with no CAB note")
        if after > 0.5:
            parts.append(f"After-hours approvals for Critical CIs increased by {after}%")
        if not parts:
            parts.append("Normal operations; no obvious governance issues")
        text = " | ".join(parts)

        # heuristic drift label
        drift = min(1.0, 0.02 + (skips/100)*3.5 + emerg*0.08 + (after/100)*4.0 + random.gauss(0,0.03))
        # choose causes
        causes = []
        if skips > 5: causes.append("approval_bypass")
        if emerg >= 1: causes.append("emergency_flag_misuse")
        if after > 3: causes.append("after_hours_approvals")
        recs = []
        if "approval_bypass" in causes:
            recs += ["Enforce second approver for critical CIs", "Add approval gating rules"]
        if "emergency_flag_misuse" in causes:
            recs += ["Mandatory CAB notification when emergency flag=true", "Require justification for emergency flag"]
        if "after_hours_approvals" in causes:
            recs += ["Block after-hours approvals without on-call tag", "Add after-hours approval review"]

        rows.append({
            "window_id": f"WIN{i+1:04d}",
            "window_text": text,
            "skipped_approvals_delta": skips,
            "emergency_without_CAB_count": emerg,
            "after_hours_critical_delta": after,
            "drift_score_label": round(float(drift),4),
            "root_causes_label": "|".join(causes),
            "recommended_actions_label": "|".join(recs)
        })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df

if not Path(CSV).exists():
    print("No historical CSV found — creating a synthetic dataset:", CSV)
    df = create_synthetic_csv(CSV, n=60)
else:
    df = pd.read_csv(CSV)
    print(f"Loaded {CSV} with {len(df)} rows")

# ---------- prepare features ----------
texts = df["window_text"].astype(str).tolist()
tfidf = TfidfVectorizer(max_features=1024, stop_words="english")
X_text = tfidf.fit_transform(texts).toarray()

X_num = df[["skipped_approvals_delta", "emergency_without_CAB_count", "after_hours_critical_delta"]].astype(float).values
X = np.hstack([X_text, X_num])

y_reg = df["drift_score_label"].astype(float).values
df["root_causes_list"] = df["root_causes_label"].fillna("").apply(lambda s: [x for x in s.split("|") if x])

mlb = MultiLabelBinarizer()
y_multi = mlb.fit_transform(df["root_causes_list"])

# ---------- train small models ----------
X_train, X_test, ytrain_reg, ytest_reg, ytrain_multi, ytest_multi = train_test_split(
    X, y_reg, y_multi, test_size=0.2, random_state=RANDOM_SEED
)

reg = RandomForestRegressor(n_estimators=120, random_state=RANDOM_SEED)
reg.fit(X_train, ytrain_reg)
print("Trained RandomForestRegressor (drift_score).")

clf = None
if ytrain_multi.shape[1] > 0 and ytrain_multi.sum() > 0:
    clf = RandomForestClassifier(n_estimators=120, random_state=RANDOM_SEED)
    clf.fit(X_train, ytrain_multi)
    print("Trained RandomForestClassifier (root causes).")
else:
    print("No root-cause labels found. Classifier skipped.")

# ---------- utility: map causes -> recs ----------
RECOMM_MAP = {
    "approval_bypass": ["Enforce second approver for critical CIs", "Add approval gating rules"],
    "emergency_flag_misuse": ["Mandatory CAB notification when emergency flag=true", "Require justification for emergency flag"],
    "after_hours_approvals": ["Block after-hours approvals without on-call tag", "Add after-hours approval review"]
}

# ---------- prediction helper ----------
def predict_alert(window_text: str,
                  skipped_approvals_delta: float,
                  emergency_without_CAB_count: int,
                  after_hours_critical_delta: float) -> Dict[str, Any]:
    vec_text = tfidf.transform([window_text]).toarray()
    Xr = np.hstack([vec_text, np.array([[skipped_approvals_delta, emergency_without_CAB_count, after_hours_critical_delta]])])
    pred_drift = float(reg.predict(Xr)[0])
    pred_drift = max(0.0, min(1.0, pred_drift))

    causes = []
    cause_conf = {}
    if clf is not None:
        proba = clf.predict_proba(Xr)
        # sklearn multioutput classifier returns list per class
        try:
            class_probs = [float(p[0][1]) if p.shape[1] > 1 else float(p[0][0]) for p in proba]
        except Exception:
            # fallback if shape differs
            class_probs = [float(p[0]) for p in proba]
        label_probs = list(zip(mlb.classes_, class_probs))
        label_probs.sort(key=lambda x: x[1], reverse=True)
        for lbl, p in label_probs:
            if p > 0.15:
                causes.append(lbl)
                cause_conf[lbl] = round(p,3)
    else:
        lower = window_text.lower()
        if "skip" in lower or "skipped" in lower or "bypass" in lower:
            causes.append("approval_bypass"); cause_conf["approval_bypass"]=0.4
        if "emergency" in lower:
            causes.append("emergency_flag_misuse"); cause_conf["emergency_flag_misuse"]=0.4
        if "after" in lower and "hour" in lower:
            causes.append("after_hours_approvals"); cause_conf["after_hours_approvals"]=0.4

    recs = []
    for c in causes:
        recs += RECOMM_MAP.get(c, [])

    avg_conf = float(np.mean(list(cause_conf.values()))) if cause_conf else 0.55
    overall_conf = round(max(0.0, min(1.0, 0.3*(1-pred_drift) + 0.7*avg_conf)), 3)

    res = {
        "drift_score": round(pred_drift,4),
        "root_causes": causes,
        "recommended_actions": recs,
        "confidence": overall_conf,
        "evidence": [x.strip() for x in window_text.split("|") if x][:6]
    }
    return res

# ---------- save artifacts ----------
os.makedirs("artifacts", exist_ok=True)
joblib.dump(tfidf, "artifacts/tfidf.joblib")
joblib.dump(reg, "artifacts/regressor.joblib")
if clf is not None:
    joblib.dump(clf, "artifacts/classifier.joblib")
joblib.dump(mlb, "artifacts/mlb.joblib")
print("Saved artifacts to ./artifacts/")

# ---------- demo ----------
if __name__ == "__main__":
    sample = "TL approver skipped in 12% of changes | 6 emergency changes with no CAB note | After-hours approvals for Critical CIs increased by 10%"
    out = predict_alert(sample, skipped_approvals_delta=12.0, emergency_without_CAB_count=6, after_hours_critical_delta=10.0)
    print("\nDemo output JSON:\n", json.dumps(out, indent=2))
    print("\nTo use your own examples, call predict_alert(window_text, skipped, emerg, after).")
