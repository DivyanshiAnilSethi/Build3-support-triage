"""Smoke-test the saved logistic-regression baseline on synthetic Field B.

This is not a real-field performance or annotator-agreement result.
Run from the repository root with:
    python src/score_synthetic_field_b_baseline.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import settings  # noqa: E402

SOURCE = ROOT / "data" / "field_b.csv"
MODEL = ROOT / "models" / "baseline.joblib"
PREDICTIONS = ROOT / "results" / "field" / "synthetic_smoke_logistic.csv"
SCORE = ROOT / "results" / "field" / "synthetic_smoke_logistic.json"


def main() -> int:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Missing synthetic sample: {SOURCE}")
    if not MODEL.is_file():
        raise FileNotFoundError(f"Missing saved baseline: {MODEL}; run python src/baseline.py first")

    vectorizer, model = joblib.load(MODEL)
    field_b = pd.read_csv(SOURCE)
    queue_map_frame = pd.read_csv(ROOT / "client" / "intent_to_queue.csv")
    intent_to_queue = dict(zip(queue_map_frame["intent"], queue_map_frame["queue"]))

    features = vectorizer.transform(field_b["text"].fillna(""))
    probabilities = pd.DataFrame(
        model.predict_proba(features), columns=model.classes_
    )
    queue_probabilities = probabilities.T.groupby(
        probabilities.columns.map(intent_to_queue)
    ).sum().T
    best_queue = queue_probabilities.idxmax(axis=1)
    confidence = queue_probabilities.max(axis=1)

    predictions = best_queue.copy()
    predictions[confidence < settings.THRESHOLD] = "HUMAN"
    if settings.FRAUD_P > 0:
        possible_fraud = (
            (queue_probabilities["FRAUD"] >= settings.FRAUD_P)
            & predictions.ne("FRAUD")
        )
        predictions[possible_fraud] = "HUMAN"

    output = pd.DataFrame({
        "id": field_b["id"],
        "queue": predictions,
        "confidence": confidence.round(4),
    })
    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(PREDICTIONS, index=False)

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "client" / "accept.py"),
            "score",
            "--gold", str(SOURCE),
            "--pred", str(PREDICTIONS),
            "--out", str(SCORE),
        ],
        cwd=ROOT,
        check=True,
    )
    print("Synthetic smoke-test only; do not report this as real Field B performance.")
    print(f"Operating point: threshold={settings.THRESHOLD}, fraud guard={settings.FRAUD_P}")
    print(f"Predictions: {PREDICTIONS.relative_to(ROOT)}")
    print(f"Score: {SCORE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
