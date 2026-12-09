"""TF-IDF multilayer perceptron challenger for support inbox triage.

Run from any directory with:
    python src/neural_mlp.py
    python src/neural_mlp.py --sweep

This is kept separate from the EmbeddingBag neural model so neither model's
predictions, loss curves, or checkpoints overwrite the other's artifacts.
"""

from __future__ import annotations

import json
import importlib.util
import os
import pickle
import random
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
# Load this repo's settings file directly each run. Jupyter's `%run` reuses
# imported modules, so a normal `import settings` can retain stale values.
settings_path = ROOT / "src" / "settings.py"
settings_spec = importlib.util.spec_from_file_location(
    "support_triage_neural_mlp_settings", settings_path
)
settings = importlib.util.module_from_spec(settings_spec)
settings_spec.loader.exec_module(settings)


random.seed(settings.SEED)
np.random.seed(settings.SEED)
torch.manual_seed(settings.SEED)

train = pd.read_csv(ROOT / "data/splits/train.csv")
val = pd.read_csv(ROOT / "data/splits/val.csv")
qmap = pd.read_csv(ROOT / "client/intent_to_queue.csv")
train["intent"] = train["intent"].fillna("out_of_scope")
val["intent"] = val["intent"].fillna("out_of_scope")
print("train:", train.shape, " val:", val.shape)
print("train rows by source:\n", train["source"].value_counts().to_string())

tfidf = TfidfVectorizer(
    ngram_range=settings.NN_NGRAMS,
    min_df=settings.NN_MIN_DF,
    sublinear_tf=True,
    lowercase=True,
)
X_train = tfidf.fit_transform(train["text"].fillna("")).astype(np.float32)
X_val = tfidf.transform(val["text"].fillna("")).astype(np.float32)
print("TF-IDF columns:", X_train.shape[1])

classes = sorted(train["intent"].unique())
class_to_id = {label: i for i, label in enumerate(classes)}
y_train = torch.tensor(
    [class_to_id[label] for label in train["intent"]],
    dtype=torch.long,
)


def to_tensor(matrix):
    """Densify sparse TF-IDF rows in small batches to limit peak memory."""
    return torch.from_numpy(matrix.toarray()).to(dtype=torch.float32)


class TextModel(nn.Module):
    def __init__(self, n_in: int, hidden: int, n_classes: int):
        super().__init__()
        self.hidden = nn.Linear(n_in, hidden)
        self.dropout = nn.Dropout(settings.NN_DROPOUT)
        self.output = nn.Linear(hidden, n_classes)

    def forward(self, features):
        return self.output(self.dropout(torch.relu(self.hidden(features))))


model = TextModel(X_train.shape[1], settings.NN_HIDDEN, len(classes))
mapped_intents = set(qmap["intent"])
oos_classes = [label for label in classes if label not in mapped_intents]
print("out-of-scope classes:", oos_classes)
print("OOS training loss weight:", settings.NN_OOS_WEIGHT)

class_weights = torch.ones(len(classes), dtype=torch.float32)
for label in oos_classes:
    class_weights[class_to_id[label]] = settings.NN_OOS_WEIGHT
loss_fn = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=settings.NN_LR,
    weight_decay=settings.NN_WEIGHT_DECAY,
)

# Validation contains in-scope and OOS labels; all are included in loss.
y_val = torch.tensor(
    [class_to_id[label] for label in val["intent"]],
    dtype=torch.long,
)


def predict_proba(matrix):
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, matrix.shape[0], 512):
            batch = to_tensor(matrix[start : start + 512])
            chunks.append(torch.softmax(model(batch), dim=1).cpu())
    return torch.cat(chunks, dim=0).numpy()


def mean_loss(matrix, labels):
    model.eval()
    total = 0.0
    total_weight = 0.0
    with torch.no_grad():
        for start in range(0, matrix.shape[0], 512):
            batch = to_tensor(matrix[start : start + 512])
            target = labels[start : start + 512]
            batch_loss = loss_fn(model(batch), target)
            batch_weight = class_weights[target].sum().item()
            total += batch_loss.item() * batch_weight
            total_weight += batch_weight
    return total / total_weight


best_loss = float("inf")
best_epoch = 0
best_state = None
epochs_without_improvement = 0
loss_rows = []
n_train = X_train.shape[0]

for epoch in range(1, settings.NN_MAX_EPOCHS + 1):
    model.train()
    order = np.random.permutation(n_train)
    total_loss = 0.0
    total_weight = 0.0

    for start in range(0, n_train, settings.NN_BATCH):
        indices = order[start : start + settings.NN_BATCH]
        features = to_tensor(X_train[indices])
        targets = y_train[indices]

        optimizer.zero_grad()
        loss = loss_fn(model(features), targets)
        loss.backward()
        optimizer.step()
        batch_weight = class_weights[targets].sum().item()
        total_loss += loss.item() * batch_weight
        total_weight += batch_weight

    train_loss = total_loss / total_weight
    val_loss = mean_loss(X_val, y_val)
    loss_rows.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
    })
    print(
        f"Epoch {epoch:02d} | train loss {train_loss:.4f} "
        f"| validation loss {val_loss:.4f}"
    )

    if val_loss < best_loss:
        best_loss = val_loss
        best_epoch = epoch
        best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1
        if epochs_without_improvement >= settings.NN_PATIENCE:
            print(
                "Early stopping: validation loss did not improve for "
                f"{settings.NN_PATIENCE} epochs."
            )
            break

if best_state is None:
    raise RuntimeError("Training did not produce a valid checkpoint.")
model.load_state_dict(best_state)
print(f"Restored epoch {best_epoch} with validation loss {best_loss:.4f}")

results_dir = ROOT / "results"
val_dir = results_dir / "val"
model_dir = ROOT / "models"
results_dir.mkdir(exist_ok=True)
val_dir.mkdir(parents=True, exist_ok=True)
model_dir.mkdir(exist_ok=True)

loss_log_path = results_dir / "neural_mlp_loss.csv"
loss_curve_path = results_dir / "neural_mlp_loss.png"
pd.DataFrame(loss_rows).to_csv(loss_log_path, index=False)

plt.figure(figsize=(7, 4))
plt.plot([r["epoch"] for r in loss_rows], [r["train_loss"] for r in loss_rows], marker="o", label="Train")
plt.plot([r["epoch"] for r in loss_rows], [r["val_loss"] for r in loss_rows], marker="o", label="Validation")
plt.axvline(best_epoch, color="gray", linestyle=":", label=f"Best epoch: {best_epoch}")
plt.xlabel("Epoch")
plt.ylabel("Weighted cross-entropy loss")
plt.title("TF-IDF MLP training")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(loss_curve_path, dpi=160)
plt.close()
print("Saved:", loss_log_path)
print("Saved:", loss_curve_path)

# This intent accuracy is reported only on in-scope validation messages.
intent_probabilities = predict_proba(X_val)
probability_frame = pd.DataFrame(intent_probabilities, columns=classes)
bank_rows = val["queue"].ne("OUT_OF_SCOPE").to_numpy()
predicted_intents = probability_frame.idxmax(axis=1).to_numpy()
intent_accuracy = (
    predicted_intents[bank_rows] == val.loc[bank_rows, "intent"].to_numpy()
).mean()
print("in-scope intent accuracy:", round(intent_accuracy * 100, 2), "%")

intent_to_queue = dict(zip(qmap["intent"], qmap["queue"]))
queue_probabilities = (
    probability_frame.T.groupby(probability_frame.columns.map(intent_to_queue)).sum().T
)
best_queue = queue_probabilities.idxmax(axis=1)
best_confidence = queue_probabilities.max(axis=1)
oos_probability = (
    probability_frame[oos_classes].sum(axis=1)
    if oos_classes
    else pd.Series(0.0, index=probability_frame.index)
)


def route(threshold, fraud_guard, oos_cutoff):
    predictions = best_queue.copy()
    predictions[best_confidence < threshold] = "HUMAN"

    if fraud_guard > 0:
        maybe_fraud = (
            (queue_probabilities["FRAUD"] >= fraud_guard)
            & predictions.ne("FRAUD")
        )
        predictions[maybe_fraud] = "HUMAN"

    if oos_cutoff > 0:
        predictions[oos_probability >= oos_cutoff] = "HUMAN"

    return pd.DataFrame({
        "id": val["id"],
        "queue": predictions,
        "confidence": best_confidence.round(4),
    })


def score_prediction(pred_path: Path, score_path: Path):
    command = [
        sys.executable,
        str(ROOT / "client/accept.py"),
        "score",
        "--gold", str(ROOT / "data/splits/val.csv"),
        "--pred", str(pred_path),
        "--out", str(score_path),
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stdout + "\n" + completed.stderr)
    return json.loads(score_path.read_text(encoding="utf-8"))


if "--sweep" in sys.argv:
    sweep_dir = val_dir / "sweep_mlp"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    sweep_rows = []

    for threshold in settings.NN_SWEEP_THRESHOLDS:
        for fraud_guard in settings.NN_SWEEP_FRAUD_P:
            for oos_cutoff in settings.NN_SWEEP_OOS_P:
                label = f"mlp_t{threshold:.2f}_f{fraud_guard:.2f}_o{oos_cutoff:.2f}"
                pred_path = sweep_dir / f"{label}.csv"
                score_path = sweep_dir / f"{label}.json"
                route(threshold, fraud_guard, oos_cutoff).to_csv(pred_path, index=False)
                metrics = score_prediction(pred_path, score_path)
                sweep_rows.append({
                    "threshold": threshold,
                    "fraud_guard": fraud_guard,
                    "oos_cutoff": oos_cutoff,
                    "auto_pct": 100 * metrics["auto"] / metrics["n"],
                    "misroute_pct": 100 * metrics["mis"] / metrics["auto"] if metrics["auto"] else 0,
                    "fraud_missed": metrics["fraud_missed"],
                    "oos_auto": metrics["oos_auto"],
                    "cost_per_1000": metrics["cost"],
                    "all_terms_pass": metrics["all_terms_pass"],
                    "prediction_file": str(pred_path.relative_to(ROOT)),
                    "score_file": str(score_path.relative_to(ROOT)),
                })

    sweep = pd.DataFrame(sweep_rows)
    sweep_path = val_dir / "neural_mlp_sweep.csv"
    sweep.to_csv(sweep_path, index=False)
    passing = sweep[sweep["all_terms_pass"]]
    if len(passing):
        print("Lowest-cost passing MLP settings:")
        print(passing.sort_values("cost_per_1000").head(10).round(2).to_string(index=False))
    else:
        print("No MLP setting passed all five validation terms.")
        print(sweep.sort_values(["fraud_missed", "oos_auto", "misroute_pct", "cost_per_1000"]).head(10).round(2).to_string(index=False))
    print("Saved:", sweep_path)

# Save the explicitly configured candidate separately from EmbeddingBag outputs.
configured_prediction = route(
    settings.NN_THRESHOLD,
    settings.NN_FRAUD_P,
    settings.NN_OOS_P,
)
configured_pred_path = val_dir / "neural_mlp.csv"
configured_score_path = val_dir / "neural_mlp.json"
configured_prediction.to_csv(configured_pred_path, index=False)
configured_metrics = score_prediction(configured_pred_path, configured_score_path)
print("Configured MLP operating point:", settings.NN_THRESHOLD, settings.NN_FRAUD_P, settings.NN_OOS_P)
print(json.dumps(configured_metrics, indent=2))

torch.save({
    "state_dict": model.state_dict(),
    "classes": classes,
    "n_in": X_train.shape[1],
    "hidden": settings.NN_HIDDEN,
    "best_epoch": best_epoch,
    "best_validation_loss": best_loss,
}, model_dir / "neural_mlp.pt")
with (model_dir / "neural_mlp_tfidf.pkl").open("wb") as handle:
    pickle.dump(tfidf, handle)
print("Saved models/neural_mlp.pt and models/neural_mlp_tfidf.pkl")
