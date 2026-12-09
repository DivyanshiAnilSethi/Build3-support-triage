"""Bidirectional LSTM intent classifier and validation operating-point sweep.

Run from the repository root (or from a notebook):
    python src/neural_lstm.py
    python src/neural_lstm.py --sweep

The sweep is scored on validation only. It does not read or tune on Field A or
the frozen test. LSTM outputs and model files use their own names.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)

# Load this repo's settings directly so repeated notebook %run calls don't use
# a stale cached settings module.
settings_path = ROOT / "src" / "settings.py"
spec = importlib.util.spec_from_file_location("support_triage_neural_lstm_settings", settings_path)
settings = importlib.util.module_from_spec(spec)
spec.loader.exec_module(settings)

accept_path = ROOT / "client" / "accept.py"
accept_spec = importlib.util.spec_from_file_location("support_triage_accept", accept_path)
accept = importlib.util.module_from_spec(accept_spec)
accept_spec.loader.exec_module(accept)

NAME = "neural_lstm"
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
print("OOS training loss weight:", settings.NN_OOS_WEIGHT)


def tokenize(text):
    return re.findall(r"[a-z0-9']+", str(text).lower())


# Build vocabulary from training text only.
counts = {}
for text in train["text"].fillna(""):
    for word in tokenize(text):
        counts[word] = counts.get(word, 0) + 1
vocab = {"<pad>": 0, "<unk>": 1}
for word, count in sorted(counts.items()):
    if count >= settings.LSTM_MIN_COUNT:
        vocab[word] = len(vocab)
print("vocabulary size:", len(vocab))

classes = sorted(train["intent"].unique())
class_to_id = {label: i for i, label in enumerate(classes)}


def encode(texts):
    """Encode and right-pad sequences; return true lengths for packed LSTM."""
    rows, lengths = [], []
    for text in texts:
        ids = [vocab.get(word, 1) for word in tokenize(text)][:settings.LSTM_MAX_LEN]
        if not ids:
            ids = [1]
        lengths.append(len(ids))
        rows.append(ids + [0] * (settings.LSTM_MAX_LEN - len(ids)))
    return torch.tensor(rows, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


class LSTMModel(nn.Module):
    def __init__(self, n_words, emb_dim, hidden, n_classes):
        super().__init__()
        self.emb = nn.Embedding(n_words, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(settings.LSTM_DROPOUT)
        self.out = nn.Linear(2 * hidden, n_classes)

    def forward(self, tokens, lengths):
        embedded = self.drop(self.emb(tokens))
        # Packing prevents right-padding from entering the reverse LSTM states.
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_output, _ = self.lstm(packed)
        outputs, _ = pad_packed_sequence(
            packed_output, batch_first=True, total_length=tokens.size(1)
        )
        positions = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
        mask = positions < lengths.to(tokens.device).unsqueeze(1)
        outputs = outputs.masked_fill(~mask.unsqueeze(2), torch.finfo(outputs.dtype).min)
        pooled = outputs.max(dim=1).values
        return self.out(self.drop(pooled))


X_train, train_lengths = encode(train["text"].fillna(""))
y_train = torch.tensor([class_to_id[label] for label in train["intent"]], dtype=torch.long)
X_val, val_lengths = encode(val["text"].fillna(""))
y_val = torch.tensor([class_to_id[label] for label in val["intent"]], dtype=torch.long)
print("train/validation sequences:", tuple(X_train.shape), tuple(X_val.shape))
print("max encoded length:", int(train_lengths.max()), int(val_lengths.max()))

model = LSTMModel(len(vocab), settings.LSTM_EMB, settings.LSTM_HIDDEN, len(classes))
mapped_intents = set(qmap["intent"])
oos_classes = [label for label in classes if label not in mapped_intents]
print("out-of-scope classes:", oos_classes)

class_weights = torch.ones(len(classes), dtype=torch.float32)
for label in oos_classes:
    class_weights[class_to_id[label]] = settings.NN_OOS_WEIGHT
loss_fn = nn.CrossEntropyLoss(weight=class_weights, reduction="sum")
optimizer = torch.optim.Adam(
    model.parameters(), lr=settings.LSTM_LR,
    weight_decay=getattr(settings, "LSTM_WEIGHT_DECAY", 0.0),
)


def weighted_eval_loss(tokens, lengths, labels):
    model.eval()
    total_loss = 0.0
    total_weight = 0.0
    with torch.no_grad():
        for start in range(0, len(labels), 256):
            end = start + 256
            logits = model(tokens[start:end], lengths[start:end])
            batch_labels = labels[start:end]
            total_loss += loss_fn(logits, batch_labels).item()
            total_weight += class_weights[batch_labels].sum().item()
    return total_loss / total_weight


history = []
best_loss, best_epoch, best_state, stale_epochs = float("inf"), 0, None, 0
n_train = len(y_train)
for epoch in range(1, settings.LSTM_MAX_EPOCHS + 1):
    model.train()
    order = torch.randperm(n_train)
    epoch_loss, epoch_weight = 0.0, 0.0
    for start in range(0, n_train, settings.LSTM_BATCH):
        indices = order[start:start + settings.LSTM_BATCH]
        batch_labels = y_train[indices]
        optimizer.zero_grad()
        logits = model(X_train[indices], train_lengths[indices])
        loss_sum = loss_fn(logits, batch_labels)
        batch_weight = class_weights[batch_labels].sum()
        (loss_sum / batch_weight).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss_sum.item()
        epoch_weight += batch_weight.item()
    train_loss = epoch_loss / epoch_weight
    val_loss = weighted_eval_loss(X_val, val_lengths, y_val)
    history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
    print(f"Epoch {epoch:02d} | train loss {train_loss:.4f} | validation loss {val_loss:.4f}")
    if val_loss < best_loss:
        best_loss, best_epoch, stale_epochs = val_loss, epoch, 0
        best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    else:
        stale_epochs += 1
        if stale_epochs >= settings.LSTM_PATIENCE:
            print(f"Early stopping: validation loss did not improve for {settings.LSTM_PATIENCE} epochs.")
            break

model.load_state_dict(best_state)
print(f"Restored epoch {best_epoch} with validation loss {best_loss:.4f}")

os.makedirs(ROOT / "results", exist_ok=True)
loss_frame = pd.DataFrame(history)
loss_frame.to_csv(ROOT / f"results/{NAME}_loss.csv", index=False)
plt.figure(figsize=(7, 4))
plt.plot(loss_frame["epoch"], loss_frame["train_loss"], marker="o", label="Train")
plt.plot(loss_frame["epoch"], loss_frame["val_loss"], marker="o", label="Validation")
plt.axvline(best_epoch, color="grey", linestyle=":", label=f"Best epoch: {best_epoch}")
plt.xlabel("Epoch")
plt.ylabel("Weighted cross-entropy loss")
plt.title("Bidirectional LSTM training")
plt.legend()
plt.tight_layout()
plt.savefig(ROOT / f"results/{NAME}_loss.png", dpi=120)
plt.close()
print(f"Saved results/{NAME}_loss.csv and results/{NAME}_loss.png")

model.eval()
with torch.no_grad():
    probability_batches = [
        torch.softmax(model(X_val[start:start + 256], val_lengths[start:start + 256]), dim=1)
        for start in range(0, len(X_val), 256)
    ]
probabilities = pd.DataFrame(torch.cat(probability_batches).numpy(), columns=classes)
banking_rows = (val["queue"] != "OUT_OF_SCOPE").to_numpy()
intent_accuracy = (probabilities.idxmax(axis=1).to_numpy()[banking_rows]
                   == val["intent"].to_numpy()[banking_rows]).mean()
print(f"In-scope intent accuracy: {intent_accuracy:.2%}")

intent_to_queue = dict(zip(qmap["intent"], qmap["queue"]))
queue_columns = [label for label in classes if label in intent_to_queue]
queue_probs = probabilities[queue_columns].T.groupby(
    [intent_to_queue[label] for label in queue_columns]
).sum().T
queue_probs = queue_probs.reindex(columns=accept.QUEUES, fill_value=0.0)
best_queue = queue_probs.idxmax(axis=1)
confidence = queue_probs.max(axis=1)
oos_prob = probabilities[oos_classes].sum(axis=1) if oos_classes else pd.Series(0.0, index=val.index)


def route_from_probabilities(queue_probabilities, out_of_scope_probability, ids,
                             threshold, fraud_guard, oos_cutoff):
    best = queue_probabilities.idxmax(axis=1)
    confidence_values = queue_probabilities.max(axis=1)
    predicted = best.copy()
    predicted[confidence_values < threshold] = "HUMAN"
    if fraud_guard > 0:
        fraud_guard_mask = (queue_probabilities["FRAUD"] >= fraud_guard) & (predicted != "FRAUD")
        predicted[fraud_guard_mask] = "HUMAN"
    if oos_cutoff > 0:
        predicted[out_of_scope_probability >= oos_cutoff] = "HUMAN"
    return pd.DataFrame({"id": ids, "queue": predicted, "confidence": confidence_values.round(4)})


def route(threshold, fraud_guard, oos_cutoff):
    return route_from_probabilities(
        queue_probs, oos_prob, val["id"], threshold, fraud_guard, oos_cutoff
    )


gold = accept.load_gold(ROOT / "data/splits/val.csv")
grid_thresholds = settings.LSTM_SWEEP_THRESHOLDS
grid_fraud = settings.LSTM_SWEEP_FRAUD_P
grid_oos = settings.LSTM_SWEEP_OOS_P
sweep_dir = ROOT / f"results/val/sweep_{NAME}"
sweep_dir.mkdir(parents=True, exist_ok=True)
records = []
for threshold in grid_thresholds:
    for fraud_guard in grid_fraud:
        for oos_cutoff in grid_oos:
            pred_path = sweep_dir / f"{NAME}_t{threshold:.2f}_f{fraud_guard:.2f}_o{oos_cutoff:.2f}.csv"
            prediction = route(threshold, fraud_guard, oos_cutoff)
            prediction.to_csv(pred_path, index=False)
            pred_map = dict(zip(prediction["id"], prediction["queue"]))
            metrics = accept.metrics(gold, pred_map)
            report = accept.summary(metrics)
            records.append({
                "threshold": threshold,
                "fraud_guard": fraud_guard,
                "oos_cutoff": oos_cutoff,
                "auto_pct": 100 * metrics["auto"] / metrics["n"],
                "misroute_pct": 100 * metrics["mis"] / metrics["auto"] if metrics["auto"] else 0.0,
                "fraud_missed": metrics["fraud_missed"],
                "oos_auto": metrics["oos_auto"],
                "cost_per_1000": metrics["cost"],
                "all_terms_pass": report["all_terms_pass"],
                "prediction_file": str(pred_path.relative_to(ROOT)),
            })

sweep = pd.DataFrame(records).sort_values(
    ["all_terms_pass", "cost_per_1000"], ascending=[False, True]
)
sweep_path = ROOT / f"results/val/{NAME}_sweep.csv"
sweep.to_csv(sweep_path, index=False)
passing = sweep[sweep["all_terms_pass"]]
print("\nLowest-cost passing LSTM settings:")
if passing.empty:
    print("No passing operating point in the configured sweep. Review the full sweep CSV.")
else:
    print(passing.head(10).to_string(index=False))
print(f"Saved {sweep_path.relative_to(ROOT)}")

configured = route(settings.LSTM_THRESHOLD, settings.LSTM_FRAUD_P, settings.LSTM_OOS_P)
configured_path = ROOT / f"results/val/{NAME}.csv"
configured.to_csv(configured_path, index=False)
configured_metrics = accept.metrics(gold, dict(zip(configured["id"], configured["queue"])))
configured_report = accept.summary(
    configured_metrics,
    gold="data/splits/val.csv",
    pred=str(configured_path.relative_to(ROOT)),
    commit=accept.git("rev-parse", "--short", "HEAD"),
)
accept.save_json(ROOT / f"results/val/{NAME}.json", configured_report)
print(f"Configured LSTM setting: {settings.LSTM_THRESHOLD} {settings.LSTM_FRAUD_P} {settings.LSTM_OOS_P}")
accept.show(f"Scored {configured_path.relative_to(ROOT)} against data/splits/val.csv", configured_metrics)

# Field A is a fixed generalization check: apply the validation-selected point
# without changing model weights or thresholds.
field_path = ROOT / "data/field_a.csv"
if field_path.exists():
    field_a = pd.read_csv(field_path)
    field_tokens, field_lengths = encode(field_a["text"].fillna(""))
    with torch.no_grad():
        field_probability = torch.cat([
            torch.softmax(model(field_tokens[start:start + 256], field_lengths[start:start + 256]), dim=1)
            for start in range(0, len(field_tokens), 256)
        ])
    field_probabilities = pd.DataFrame(field_probability.numpy(), columns=classes)
    field_queue_columns = [label for label in classes if label in intent_to_queue]
    field_queue_probs = field_probabilities[field_queue_columns].T.groupby(
        [intent_to_queue[label] for label in field_queue_columns]
    ).sum().T.reindex(columns=accept.QUEUES, fill_value=0.0)
    field_oos_prob = (
        field_probabilities[oos_classes].sum(axis=1)
        if oos_classes else pd.Series(0.0, index=field_a.index)
    )
    field_predictions = route_from_probabilities(
        field_queue_probs, field_oos_prob, field_a["id"],
        settings.LSTM_THRESHOLD, settings.LSTM_FRAUD_P, settings.LSTM_OOS_P,
    )
    field_pred_path = ROOT / f"results/field/{NAME}_field_a.csv"
    field_score_path = ROOT / f"results/field/{NAME}_field_a.json"
    field_pred_path.parent.mkdir(parents=True, exist_ok=True)
    field_predictions.to_csv(field_pred_path, index=False)
    field_gold = accept.load_gold(field_path)
    field_metrics = accept.metrics(
        field_gold, dict(zip(field_predictions["id"], field_predictions["queue"]))
    )
    field_report = accept.summary(
        field_metrics,
        gold="data/field_a.csv",
        pred=str(field_pred_path.relative_to(ROOT)),
        commit=accept.git("rev-parse", "--short", "HEAD"),
    )
    accept.save_json(field_score_path, field_report)
    accept.show(f"Field A check: {field_pred_path.relative_to(ROOT)}", field_metrics)
else:
    print("Field A file not found; skipped field evaluation.")

model_dir = ROOT / "models"
model_dir.mkdir(exist_ok=True)
torch.save({
    "state_dict": model.state_dict(),
    "classes": classes,
    "embedding_dim": settings.LSTM_EMB,
    "hidden_size": settings.LSTM_HIDDEN,
    "max_len": settings.LSTM_MAX_LEN,
    "oos_weight": settings.NN_OOS_WEIGHT,
}, model_dir / f"{NAME}.pt")
(model_dir / f"{NAME}_vocab.json").write_text(json.dumps(vocab, indent=2), encoding="utf-8")
print(f"Saved models/{NAME}.pt and models/{NAME}_vocab.json")
