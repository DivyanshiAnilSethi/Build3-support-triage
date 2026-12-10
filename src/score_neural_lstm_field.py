"""Apply the saved LSTM to Field A and score it without tuning.

Run from the repository root or a notebook:
    python src/score_neural_lstm_field.py
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

ROOT = Path(__file__).resolve().parent.parent
settings_path = ROOT / "src" / "settings.py"
settings_spec = importlib.util.spec_from_file_location("support_triage_lstm_field_settings", settings_path)
settings = importlib.util.module_from_spec(settings_spec)
settings_spec.loader.exec_module(settings)

accept_path = ROOT / "client" / "accept.py"
accept_spec = importlib.util.spec_from_file_location("support_triage_lstm_field_accept", accept_path)
accept = importlib.util.module_from_spec(accept_spec)
accept_spec.loader.exec_module(accept)

model_path = ROOT / "models/neural_lstm.pt"
vocab_path = ROOT / "models/neural_lstm_vocab.json"
field_path = ROOT / "data/field_a.csv"
if not model_path.exists() or not vocab_path.exists():
    raise FileNotFoundError("Saved LSTM model/vocabulary missing. Run src/neural_lstm.py first.")
if not field_path.exists():
    raise FileNotFoundError("data/field_a.csv not found.")

checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
classes = checkpoint["classes"]
max_len = checkpoint["max_len"]
vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
field_a = pd.read_csv(field_path)
qmap = pd.read_csv(ROOT / "client/intent_to_queue.csv")
intent_to_queue = dict(zip(qmap["intent"], qmap["queue"]))
oos_classes = [label for label in classes if label not in intent_to_queue]


def tokenize(text):
    return re.findall(r"[a-z0-9']+", str(text).lower())


def encode(texts):
    rows, lengths = [], []
    for text in texts:
        ids = [vocab.get(word, 1) for word in tokenize(text)][:max_len]
        if not ids:
            ids = [1]
        lengths.append(len(ids))
        rows.append(ids + [0] * (max_len - len(ids)))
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
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, _ = self.lstm(packed)
        outputs, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=tokens.size(1))
        positions = torch.arange(tokens.size(1)).unsqueeze(0)
        mask = positions < lengths.unsqueeze(1)
        outputs = outputs.masked_fill(~mask.unsqueeze(2), torch.finfo(outputs.dtype).min)
        return self.out(self.drop(outputs.max(dim=1).values))


model = LSTMModel(
    len(vocab), checkpoint["embedding_dim"], checkpoint["hidden_size"], len(classes)
)
model.load_state_dict(checkpoint["state_dict"])
model.eval()
tokens, lengths = encode(field_a["text"].fillna(""))
with torch.no_grad():
    probabilities = torch.cat([
        torch.softmax(model(tokens[start:start + 256], lengths[start:start + 256]), dim=1)
        for start in range(0, len(tokens), 256)
    ])
probabilities = pd.DataFrame(probabilities.numpy(), columns=classes)

queue_classes = [label for label in classes if label in intent_to_queue]
queue_probs = probabilities[queue_classes].T.groupby(
    [intent_to_queue[label] for label in queue_classes]
).sum().T.reindex(columns=accept.QUEUES, fill_value=0.0)
oos_probability = (
    probabilities[oos_classes].sum(axis=1)
    if oos_classes else pd.Series(0.0, index=field_a.index)
)
best_queue = queue_probs.idxmax(axis=1)
confidence = queue_probs.max(axis=1)
predictions = best_queue.copy()
predictions[confidence < settings.LSTM_THRESHOLD] = "HUMAN"
if settings.LSTM_FRAUD_P > 0:
    fraud_guard = (queue_probs["FRAUD"] >= settings.LSTM_FRAUD_P) & (predictions != "FRAUD")
    predictions[fraud_guard] = "HUMAN"
if settings.LSTM_OOS_P > 0:
    predictions[oos_probability >= settings.LSTM_OOS_P] = "HUMAN"

pred_path = ROOT / "results/field/neural_lstm_field_a.csv"
score_path = ROOT / "results/field/neural_lstm_field_a.json"
pred_path.parent.mkdir(parents=True, exist_ok=True)
prediction_frame = pd.DataFrame({
    "id": field_a["id"], "queue": predictions, "confidence": confidence.round(4)
})
prediction_frame.to_csv(pred_path, index=False)
gold = accept.load_gold(field_path)
metrics = accept.metrics(gold, dict(zip(prediction_frame["id"], prediction_frame["queue"])))
report = accept.summary(
    metrics,
    gold="data/field_a.csv",
    pred=str(pred_path.relative_to(ROOT)),
    commit=accept.git("rev-parse", "--short", "HEAD"),
)
accept.save_json(score_path, report)
print(f"Applied validation setting: {settings.LSTM_THRESHOLD} / {settings.LSTM_FRAUD_P} / {settings.LSTM_OOS_P}")
print("Field A is used only as a generalization check; no tuning was performed.")
accept.show(f"Field A: {pred_path.relative_to(ROOT)}", metrics)
