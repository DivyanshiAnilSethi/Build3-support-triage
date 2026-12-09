SEED = 42

# model settings (same as notebook/baseline.ipynb)
ANALYZER = "word"         # whole words
NGRAMS = (1, 2)           # single words and word pairs
MIN_DF = 1                # keep every word (same as the notebook)
C = 10

# operating point (chosen on validation in the notebook)
THRESHOLD = 0.5           # less sure than this -> HUMAN
FRAUD_P = 0.2             # FRAUD probability at least this, but not the top queue -> HUMAN

# values tried by: python src/baseline.py --sweep
SWEEP_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9]
SWEEP_FRAUD_P = [0, 0.05, 0.1, 0.15, 0.2, 0.3]