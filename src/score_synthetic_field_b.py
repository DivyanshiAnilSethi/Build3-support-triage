"""Smoke-test the saved MLP on the synthetic Field B examples.

This is not a real-field performance or annotator-agreement result.
Run from the repository root with:
    python src/score_synthetic_field_b.py
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

from predict import load_model, load_queue_map, load_settings, route_message


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "field_b.csv"
PREDICTIONS = ROOT / "results" / "field" / "synthetic_smoke_mlp.csv"
SCORE = ROOT / "results" / "field" / "synthetic_smoke_mlp.json"


def main() -> int:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Missing synthetic sample: {SOURCE}")

    settings = load_settings()
    model, vectorizer, classes = load_model(settings)
    queue_map = load_queue_map()

    with SOURCE.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
    with PREDICTIONS.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "queue", "confidence"])
        writer.writeheader()
        for row in rows:
            queue, confidence, _reason = route_message(
                row["text"], model, vectorizer, classes, queue_map, settings
            )
            writer.writerow({
                "id": row["id"],
                "queue": queue,
                "confidence": f"{confidence:.4f}",
            })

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
    print(f"Predictions: {PREDICTIONS.relative_to(ROOT)}")
    print(f"Score: {SCORE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
