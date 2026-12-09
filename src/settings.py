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

# TF-IDF multilayer perceptron challenger (kept separate from EmbeddingBag).
NN_NGRAMS = (1, 2)
NN_MIN_DF = 1
NN_HIDDEN = 256
NN_DROPOUT = 0.5
NN_LR = 0.001
NN_WEIGHT_DECAY = 0
NN_BATCH = 64
NN_MAX_EPOCHS = 30
NN_PATIENCE = 3
NN_OOS_WEIGHT = 5

# Initial operating point. Select the final values from the validation sweep.
NN_THRESHOLD = 0.6
NN_FRAUD_P = 0.05
NN_OOS_P = 0

NN_SWEEP_THRESHOLDS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
NN_SWEEP_FRAUD_P = [0, 0.05, 0.1, 0.2]
NN_SWEEP_OOS_P = [0, 0.02, 0.05, 0.1, 0.2, 0.3]

# Bidirectional LSTM challenger (separate artifacts from the EmbeddingBag model).
LSTM_MIN_COUNT = 1
LSTM_MAX_LEN = 40
LSTM_EMB = 100
LSTM_HIDDEN = 128
LSTM_DROPOUT = 0.4
LSTM_LR = 0.002
LSTM_BATCH = 64
LSTM_MAX_EPOCHS = 30
LSTM_PATIENCE = 3
LSTM_THRESHOLD = 0.6
LSTM_FRAUD_P = 0.05
LSTM_OOS_P = 0.02
LSTM_SWEEP_THRESHOLDS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
LSTM_SWEEP_FRAUD_P = [0, 0.05, 0.1, 0.2]
LSTM_SWEEP_OOS_P = [0, 0.02, 0.05, 0.1, 0.2, 0.3]
