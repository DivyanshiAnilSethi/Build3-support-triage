"""Route one support message with the saved TF-IDF MLP; do not train here.

Examples (run from the repository root):
    python src/predict.py "My UPI payment is missing"
    python src/predict.py ""
    python src/predict.py "asdfgh"
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "neural_mlp.pt"
VECTORIZER_PATH = ROOT / "models" / "neural_mlp_tfidf.pkl"
QUEUE_MAP_PATH = ROOT / "client" / "intent_to_queue.csv"
SETTINGS_PATH = ROOT / "src" / "settings.py"


def load_settings():
    """Load the operating point from the repo's settings file."""
    spec = importlib.util.spec_from_file_location(
        "support_triage_predict_settings", SETTINGS_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load settings from {SETTINGS_PATH}")
    settings = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(settings)
    return settings


def load_queue_map() -> dict[str, str]:
    with QUEUE_MAP_PATH.open(newline="", encoding="utf-8") as handle:
        return {row["intent"]: row["queue"] for row in csv.DictReader(handle)}


class SavedTextModel(nn.Module):
    """The same two-layer architecture used by src/neural_mlp.py."""

    def __init__(self, n_in: int, hidden: int, n_classes: int, dropout: float):
        super().__init__()
        self.hidden = nn.Linear(n_in, hidden)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden, n_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.output(self.dropout(torch.relu(self.hidden(features))))


def load_model(settings):
    if not MODEL_PATH.is_file() or not VECTORIZER_PATH.is_file():
        missing = [
            str(path.relative_to(ROOT))
            for path in (MODEL_PATH, VECTORIZER_PATH)
            if not path.is_file()
        ]
        raise FileNotFoundError(
            "Missing saved model artifact(s): " + ", ".join(missing)
        )

    # These are repository-produced artifacts. weights_only keeps checkpoint
    # loading restricted to tensors and simple Python values where supported.
    try:
        checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    except TypeError:  # Compatibility with PyTorch versions before weights_only.
        checkpoint = torch.load(MODEL_PATH, map_location="cpu")

    with VECTORIZER_PATH.open("rb") as handle:
        vectorizer = pickle.load(handle)

    model = SavedTextModel(
        n_in=int(checkpoint["n_in"]),
        hidden=int(checkpoint["hidden"]),
        n_classes=len(checkpoint["classes"]),
        dropout=float(settings.NN_DROPOUT),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, vectorizer, list(checkpoint["classes"])


def route_message(message: str, model, vectorizer, classes, queue_map, settings):
    """Return (queue-or-HUMAN, confidence, reason) for a single message."""
    if not message or not message.strip():
        return "HUMAN", 0.0, "empty input"

    features = vectorizer.transform([message]).astype(np.float32)
    # An all-unseen message (for example, "asdfgh") has no learned features.
    if features.nnz == 0:
        return "HUMAN", 0.0, "no known words"

    batch = torch.from_numpy(features.toarray()).to(dtype=torch.float32)
    with torch.inference_mode():
        probabilities = torch.softmax(model(batch), dim=1)[0].cpu().numpy()

    queue_probabilities = {
        queue: 0.0 for queue in sorted(set(queue_map.values()))
    }
    oos_probability = 0.0
    for intent, probability in zip(classes, probabilities):
        queue = queue_map.get(intent)
        if queue is None:
            oos_probability += float(probability)
        else:
            queue_probabilities[queue] += float(probability)

    if not queue_probabilities:
        raise RuntimeError("The client intent map contains no queues.")

    best_queue = max(queue_probabilities, key=queue_probabilities.get)
    confidence = queue_probabilities[best_queue]

    if confidence < float(settings.NN_THRESHOLD):
        return "HUMAN", confidence, "below confidence threshold"

    fraud_probability = queue_probabilities.get("FRAUD", 0.0)
    fraud_guard = float(settings.NN_FRAUD_P)
    if fraud_guard > 0 and fraud_probability >= fraud_guard and best_queue != "FRAUD":
        return "HUMAN", confidence, "possible fraud"

    oos_cutoff = float(settings.NN_OOS_P)
    if oos_cutoff > 0 and oos_probability >= oos_cutoff:
        return "HUMAN", confidence, "possible out-of-scope message"

    return best_queue, confidence, ""


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Route one message using the saved neural MLP without training."
    )
    parser.add_argument(
        "message",
        nargs="?",
        default="",
        help="message text; omit it or pass an empty string to route to HUMAN",
    )
    args = parser.parse_args()

    try:
        settings = load_settings()
        model, vectorizer, classes = load_model(settings)
        queue, confidence, reason = route_message(
            args.message,
            model,
            vectorizer,
            classes,
            load_queue_map(),
            settings,
        )
    except (FileNotFoundError, KeyError, RuntimeError, pickle.UnpicklingError) as exc:
        print(f"predict: {exc}", file=sys.stderr)
        return 1

    result = f"{queue} confidence={confidence:.4f}"
    if reason:
        result += f" ({reason})"
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
