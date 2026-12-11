# baseline.py - TF-IDF + logistic regression (the same steps as notebook/baseline.ipynb)
#
#   python src/baseline.py --sweep   try every threshold and fraud rule -> results/val/sweep/
#   python src/baseline.py           use the chosen setting in src/settings.py -> results/val/baseline.csv

import os
import sys
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import settings

# 1. load the data (notebook cell 2)
train = pd.read_csv("data/splits/train.csv")
val = pd.read_csv("data/splits/val.csv")
qmap = pd.read_csv("client/intent_to_queue.csv")
print("train:", train.shape, " val:", val.shape)

# 2. text -> numbers with TF-IDF, learned on train only (notebook cell 3)
tfidf = TfidfVectorizer(analyzer=settings.ANALYZER, ngram_range=settings.NGRAMS,
                        min_df=settings.MIN_DF, lowercase=True)
X_train = tfidf.fit_transform(train["text"])
X_val = tfidf.transform(val["text"])
print("TF-IDF columns:", X_train.shape[1])

# 3. train logistic regression on the 77 intents (notebook cell 4)
model = LogisticRegression(max_iter=1000, C=settings.C, random_state=settings.SEED)
model.fit(X_train, train["intent"])

# 4. intent accuracy on real banking messages - client claim 2, the vendor's 93% (notebook cell 5)
bank = val["queue"] != "OUT_OF_SCOPE"
acc = accuracy_score(val["intent"][bank], model.predict(X_val[bank.values]))
print("intent accuracy on val:", round(acc * 100, 1), "%")

# 5. 77 intent probabilities -> 7 queue probabilities -> best queue and its confidence (notebook cell 7)
probs = pd.DataFrame(model.predict_proba(X_val), columns=model.classes_)
intent2q = dict(zip(qmap["intent"], qmap["queue"]))
qprobs = probs.T.groupby(probs.columns.map(intent2q)).sum().T
best_q = qprobs.idxmax(axis=1)
conf = qprobs.max(axis=1)


# 6. threshold + fraud rule decide queue or HUMAN (notebook threshold and fraud-rule loops)
def route(thr, fp):
    pred = best_q.copy()
    pred[conf < thr] = "HUMAN"                              # not sure enough -> a person reads it
    if fp > 0:
        maybe_fraud = (qprobs["FRAUD"] >= fp) & (pred != "FRAUD")
        pred[maybe_fraud] = "HUMAN"                         # could be fraud -> a person checks it
    return pd.DataFrame({"id": val["id"], "queue": pred, "confidence": conf.round(4)})


# 7. save answers so the bank's accept.py can score them
if "--sweep" in sys.argv:
    os.makedirs("results/val/sweep", exist_ok=True)
    for thr in settings.SWEEP_THRESHOLDS:
        for fp in settings.SWEEP_FRAUD_P:
            route(thr, fp).to_csv("results/val/sweep/baseline_t%s_f%s.csv" % (thr, fp), index=False)
    print("saved", len(settings.SWEEP_THRESHOLDS) * len(settings.SWEEP_FRAUD_P), "files in results/val/sweep/")
else:
    res = route(settings.THRESHOLD, settings.FRAUD_P)
    res.to_csv("results/val/baseline.csv", index=False)
    print("threshold", settings.THRESHOLD, " fraud rule", settings.FRAUD_P)
    print("saved results/val/baseline.csv")
    print(res["queue"].value_counts())

# 8. save the trained model for predict.py
os.makedirs("models", exist_ok=True)
joblib.dump((tfidf, model), "models/baseline.joblib")
print("saved models/baseline.joblib")
