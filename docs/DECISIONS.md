# Decision log

Write each decision on the day you take it, with the numbers that decided it. Each entry follows PROVE, the framework to do from the brief (our construction): which split the numbers came from, what the reference was, the one change, where it was verified, and what you decided. An entry without numbers is an opinion, and the strict PM will say so.

Rules:

1. One entry per decision, numbered DEC-001, DEC-002 and so on. Never edit an old entry; new evidence opens a new entry that refers back to it.
2. Every number names the file the client's scorer wrote it to.
3. The owner writes the entry and a teammate reviews it in the same pull request.
4. List at least three alternatives for the operating point decision, each with its number (requirement R4).

## Index

| ID      | Date        | Decision in one line                                                                                               | Owner           | Reviewed by     |
| ------- | ----------- | ------------------------------------------------------------------------------------------------------------------ | --------------- | --------------- |
| DEC-001 | 7 Dec 2026  | Remove exact normalised train/frozen-test text overlaps before splitting; keep remaining duplicate groups together | Riya Hariya     | Nitish Varma    |
| DEC-002 | 7 Dec       | Keyword router is our reference: 24.0% misroutes, 45 of 119 fraud wrong                                            | Divyanshi Sethi | Nitish Varma    |
| DEC-003 | 8 Dec       | Baseline operating point: threshold 0.5 + fraud rule 0.2 (all five terms pass on validation)                       | Divyanshi Sethi | Nitish Varma    |
| DEC-004 | 9 Dec       | Keyword router re-scored on the rebuilt split: 22.5% misroutes, 34 of 119 fraud wrong, Rs 52,406 (updates DEC-002) | Divyanshi Sethi | Riya Hariya     |
| DEC-005 | 10 Dec 2026 | Select the weight-5 TF-IDF MLP as the validation-selected neural candidate                                         | Nitish Varma    | Divyanshi Sethi |

## Entry format

### DEC-000 Cap message length at 64 tokens (EXAMPLE: the decision and its numbers are invented and unrelated to your client terms)

- **Date and owner:** <day></day>, <name></name>. **Reviewed by:** <name></name>, in pull request <#n>.
- **P, Partition:** numbers from validation split v1, `data/splits/val.csv`, unchanged since commit <hash></hash>.
- **R, Reference first:** no cap: 2.4 seconds per epoch, validation loss 0.61 (`results/val/nocap.json`).
- **O, One change:** cap at 64 tokens: 1.6 seconds per epoch, validation loss 0.61 (`results/val/cap64.json`).
- **V, Verified where we did not tune:** field sample A: no change in the share of messages auto-routed.
- **Alternatives eliminated:** cap at 16 tokens (validation loss 0.70, cuts the end off 9% of messages); cap at 128 tokens (2.3 seconds per epoch, no gain over 64).
- **E, Explain and record:** cap at 64 tokens. It saves a third of the training time and loses nothing we can measure. We revisit it if the bank's own messages turn out longer than the training data.
- **What would change this decision:** <the result that would reopen it></the>.

### DEC-001 Protect the fixed split from exact frozen-test text overlap

- **Date and owner:** 7 Dec 2026, Data and Evaluation Owner Riya Hariya. **Reviewed by:** Nitish Varma.
- **P, Partition:** Banking77 training data with fixed seed `20261207`. The reproducible output is `data/splits/train.csv` and `data/splits/val.csv`; split statistics are recorded in `data/audit_stats.json`.
- **R, Reference first:** the raw 10,003-row Banking77 training source contains 26 rows whose normalised text exactly appears in `data/frozen_test.csv` (`data/audit_stats.json`). The original unfiltered split therefore risks learning answers to exact final-test messages.
- **O, One change:** before stratified splitting, remove all 26 training rows whose normalised text matches frozen-test text. Compare text only; do not inspect or use frozen-test queue or intent labels.
- **V, Verified where we did not tune:** `python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv` reports 0 validation texts in training, 0 field-A texts in training, and 0 training texts in the frozen test.
- **Alternatives eliminated:** retain all exact overlaps (26 train rows can memorise final-test text); remove them after splitting (changes a fixed validation partition and weakens reproducibility); merge or relabel source duplicates (changes client labels without evidence).
- **E, Explain and record:** remove exact overlaps before any model work. This removes 0.26% of the raw training set and prevents direct final-test memorisation. Keep all other source examples, but assign every normalised duplicate group to one split side.
- **What would change this decision:** a client instruction requiring original overlap rows to remain, or evidence that the normalisation incorrectly joins substantively different messages and removes valid examples.

### DEC-002 The bank's keyword router is our reference; client claim 1 checked

- **Date and owner:** Mon 7 Dec, Divyanshi Sethi. **Reviewed by:** Nitish Varma, in pull request #3.
- **P, Partition:** validation split `data/splits/val.csv` (1,596 messages: 119 fraud, 100 out of scope), committed by the Data owner (DEC-001).
- **R, Reference first:** the bank's keyword router (`src/keyword_router.py`, rules from `client/keyword_rules.csv`, first match wins, no match goes to HUMAN). Misroutes 280 of 1,166 auto-routed (24.0%); fraud in a wrong queue 45 of 119; out of scope auto-routed 2 of 100; auto-routed 73.1%; cost Rs 66,642 per 1,000 (`results/val/keyword.json`).
- **O, One change:** none. This is the starting point every later model is compared with.
- **V, Verified where we did not tune:** not yet; field sample A will be scored on Wednesday.
- **Alternatives eliminated:** none; this records the reference, not a choice between options.
- **E, Explain and record:** client claim 1 said about 1 in 5 messages (20%) is misrouted. We measure 24.0%, about 1 in 4, so the claim is roughly right and slightly optimistic. The router fails 3 of the 5 terms. Its cost is mostly fraud: 45 fraud misroutes at Rs 2,000 each are about Rs 56,400 of the Rs 66,642 per 1,000 (about 85%). Our model must catch fraud first.
- **What would change this decision:** if field sample A shows a very different misroute rate, we report both and say the router's quality depends on how customers write.

### DEC-003 Baseline operating point: threshold 0.5 + fraud rule 0.2

- **Date and owner:** Tue 8 Dec (entry written 9 Dec), Divyanshi Sethi. **Reviewed by:** Nitish Varma, in pull request #8.
- **P, Partition:** rebuilt validation split `data/splits/val.csv` (1,595 messages: 119 fraud, 100 out of scope), from the Data owner's rebuild (DEC-001). Model trained on `data/splits/train.csv` (8,582 messages) only.
- **R, Reference first:** keyword router on the same split: 34 of 119 fraud in a wrong queue, 22.5% misroutes, Rs 52,406 per 1,000, fails 3 of 5 terms (`results/val/keyword.json`, DEC-004).
- **O, One change:** word TF-IDF (1–2 grams) + logistic regression (C=10), intent probabilities summed into queue probabilities. A message goes to HUMAN if its top queue probability is below 0.5, or if its FRAUD probability is at least 0.2 but FRAUD is not the top queue. Result: 0 of 119 fraud wrong, 5 of 100 out of scope auto-routed, 26 of 1,353 misroutes (1.9%), 84.8% auto-routed, Rs 2,473 per 1,000, all 5 terms pass (`results/val/baseline.json`). Settings in `src/settings.py`; full sweep in `results/baseline_tradeoff.csv` and `results/baseline_tradeoff.png`.
- **V, Verified where we did not tune:** 5-fold cross-validation on train with the same settings: mean intent accuracy 87.5% (range 86.6–88.2%), close to val 88.2%, so the val result is not a lucky split. Field sample A: to be scored. Re-run on main after the rebuilt split was committed: same numbers.
- **Alternatives eliminated** (all from `results/baseline_tradeoff.csv`):
  - threshold 0.5, no fraud rule: 2 fraud messages in a wrong queue (fraud probability 0.243 and 0.248), fails the fraud term, Rs 5,001 per 1,000;
  - threshold 0.5 + fraud rule 0.05: passes, but sends more messages to people, Rs 2,952 per 1,000;
  - threshold 0.65, no fraud rule: Rs 3,245 per 1,000, more human reads than the chosen point;
  - threshold 0.5 + fraud rule 0.3: the rule no longer catches the two fraud messages above, fails the fraud term.
- **E, Explain and record:** threshold 0.5 + fraud rule 0.2 is the cheapest setting in the sweep that passes all five terms. The fraud rule is needed because a threshold alone leaves 2 fraud messages in wrong queues, and each costs Rs 2,000. Caveat: the setting was chosen on validation, so Rs 2,473 is slightly optimistic; we expect the frozen test to be a little worse.
- **What would change this decision:** a fraud message in a wrong queue on field sample A, or an auto-routed share near 70%, would make us raise the threshold or lower the fraud rule.

### DEC-004 Keyword router re-scored on the rebuilt split (updates DEC-002)

- **Date and owner:** Wed 9 Dec, Divyanshi Sethi. **Reviewed by:** Riya Hariya.
- **P, Partition:** rebuilt validation split `data/splits/val.csv` (1,595 messages: 119 fraud, 100 out of scope), now on main (DEC-001). DEC-002 used the earlier 1,596-message split.
- **R, Reference first:** DEC-002 on the earlier split: 45 of 119 fraud wrong, 280 of 1,166 misroutes (24.0%), 73.1% auto-routed, Rs 66,642 per 1,000.
- **O, One change:** no change to the router or its rules; only re-scored on the rebuilt split. Result: 34 of 119 fraud wrong (FAIL), 2 of 100 out of scope auto-routed (PASS), 267 of 1,186 misroutes, 22.5% (FAIL), 74.4% auto-routed (PASS), Rs 52,406 per 1,000 (FAIL) (`results/val/keyword.json`).
- **V, Verified where we did not tune:** the router has no settings to tune. Field sample A: to be scored.
- **Alternatives eliminated:** keep the DEC-002 numbers as the reference (rejected: they no longer match the data on main).
- **E, Explain and record:** the rebuilt split is now the reference for every comparison. The router still fails 3 of 5 terms, and client claim 1 (about 1 in 5 misrouted) still roughly holds at 22.5%. Fraud is still most of the cost: 34 × Rs 2,000 per 1,595 messages is about Rs 42,600 of the Rs 52,406 per 1,000. The baseline (DEC-003) on the same split costs Rs 2,473, about 21 times less.
- **What would change this decision:** any further change to the split or to `client/keyword_rules.csv` means re-scoring.

### DEC-005 Select the weight-5 TF-IDF MLP as the validation-selected neural candidate

- **Date and owner:** 10 Dec 2026, Nitish Varma. **Reviewed by:** Divyanshi Sethi.
- **P, Partition:** fixed validation split `data/splits/val.csv` (1,595 messages: 119 fraud and 100 out of scope), trained on `data/splits/train.csv` (8,582 rows). No Field A or frozen-test labels were used to select the operating point.
- **R, Reference first:** TF-IDF + Logistic Regression at threshold 0.50 and fraud guard 0.20: 1,353 of 1,595 auto-routed (84.83%), 26 of 1,353 misroutes (1.92%), 0 of 119 fraud wrong, 5 of 100 OOS auto-routed, Rs 2,472.73 per 1,000; all five terms pass (`results/val/baseline.json`, DEC-003).
- **O, One change:** select the TF-IDF word unigram/bigram MLP (256 hidden units, dropout 0.5, OOS training weight 5) at threshold 0.60, fraud guard 0.05, and OOS cutoff 0.00. It auto-routes 1,427 of 1,595 (89.47%), with 34 of 1,427 misroutes (2.38%), 0 of 119 fraud wrong, 5 of 100 OOS auto-routed, and Rs 2,116.61 per 1,000; all five terms pass (`results/val/neural_mlp.json`). The comparison is in `results/val/model_comparison.csv`.
- **V, Verified where we did not tune:** the existing Field A check for this weight-5 MLP reports 230 of 360 auto-routed (63.89%), 28 of 230 misroutes (12.17%), 5 of 90 fraud wrong, and Rs 35,222.22 per 1,000; it fails the applicable terms (`results/field/neural_mlp_field_a.json`). This is a generalization warning, not a tuning signal; the operating point remains selected on validation.
- **Alternatives eliminated** (validation numbers):
  - TF-IDF + Logistic Regression at threshold 0.50 and fraud guard 0.20: Rs 2,472.73 per 1,000 and 84.83% auto-routed (`results/val/baseline.json`);
  - the same MLP at threshold 0.70, fraud guard 0.10, OOS cutoff 0.00: Rs 2,149.22 per 1,000 and 88.15% auto-routed (`results/val/neural_mlp_sweep.csv`);
  - packed bidirectional LSTM at threshold 0.60, fraud guard 0.05, OOS cutoff 0.02: Rs 2,282.13 per 1,000, 89.97% auto-routed, and 2.9965% misroutes (`results/val/neural_lstm.json`).
- **E, Explain and record:** the weight-5 MLP is the lowest-cost passing neural candidate in the validation sweep and improves on the logistic-regression baseline's cost and auto-route share while staying below the 3% misroute limit. Keep it as the validation-selected candidate; the Field A result shows that validation performance does not transfer cleanly to customer-style messages.
- **What would change this decision:** a teammate review identifying a better passing validation point, or new independently labelled data showing the MLP's field errors can be reduced without using Field A to tune this validation-selected setting.

### DEC-006 Add a small out-of-scope guard to the MLP

- **Date and owner:** 10 Dec 2026, Nitish Varma. **Reviewed by:** Divyanshi Sethi.
- **P, Partition:** the fixed validation split `data/splits/val.csv` (1,595 messages: 119 fraud and 100 out of scope). The error sample is the 30 highest-confidence auto-routed misroutes, ties ordered by ID, exported from the reference MLP predictions at OOS cutoff 0.00 and recorded in `docs/ERROR_SHEET.csv`. First-pass tags: 21 `two_queues`, 5 `oos_as_banking`, 3 `other`, and 1 `label_noise`; independent teammate review remains pending.
- **R, Reference first:** MLP threshold 0.60, fraud guard 0.05, OOS cutoff 0.00: 1,427 auto-routed (89.47%), 34 misroutes (2.38%), 5 of 100 OOS auto-routed, 0 of 119 fraud wrong, Rs 2,116.61 per 1,000 (`results/val/neural_mlp_before_oos_guard.json`).
- **O, One change:** lower the MLP's OOS probability cutoff to 0.02; keep the model weights, threshold, and fraud guard fixed. This sends messages with modest OOS probability to HUMAN.
- **V, Verified where we did not tune:** validation only, scored with the unchanged `client/accept.py`: 1,373 auto-routed (86.08%), 30 misroutes (2.18%), 3 of 100 OOS auto-routed, 0 of 119 fraud wrong, Rs 2,422.57 per 1,000; all five validation terms pass (`results/val/neural_mlp.json`). The five previously auto-routed OOS examples in the top-30 review fell to three; automation remains above the 70% floor. Field A and the frozen test were not used to select this cutoff.
- **Alternatives eliminated:** keep cutoff 0.00 (cheapest, but 5 OOS auto-routes); cutoff 0.05 (4 OOS auto-routes and Rs 2,194.36 per 1,000 in the same validation sweep); cutoff 0.02 is chosen to reduce the OOS errors further while still passing all validation terms.
- **E, Explain and record:** set `NN_OOS_P = 0.02` in `src/settings.py`. This is an operating-point adjustment, not a fix for the MLP's training/validation loss gap. Keep the epoch-16 checkpoint and report the Field A generalization failure separately.
- **What would change this decision:** a frozen-test failure, a teammate's independent review of the 30 tags, or newly labelled customer-style data showing the cutoff harms useful in-scope routing.

### DEC-007 Keep weight decay at zero after the MLP tuning sweep

- **Date and owner:** 11 Dec 2026, Nitish Varma. **Reviewed by:** Divyanshi Sethi.
- **P, Partition:** fixed `data/splits/train.csv` and `data/splits/val.csv`; seed 42. The TF-IDF MLP architecture, dropout 0.5, OOS weight 5, early-stopping patience 3, and routing point (threshold 0.60, fraud guard 0.05, OOS cutoff 0.02) stayed fixed. Only Adam weight decay changed.
- **R, Reference first:** weight decay 0 reached best validation loss 0.5032 at epoch 16; validation scored 1,373/1,595 auto-routed, 30 misroutes, 3/100 OOS auto-routed, zero fraud wrong, and Rs 2,422.57 per 1,000 (`results/experiments/mlp_weight_decay/reference_score.json`).
- **O, One change:** compared weight decay 0.00001, 0.0001, and 0.001, each with the same seed and early stopping. Best validation losses were 0.5245 at epoch 14, 0.6085 at epoch 10, and 1.0891 at epoch 15, respectively. Their validation auto-route rates were 84.83%, 78.37%, and 51.41%; the strongest setting fails the 70% automation minimum. Full logs and scorer outputs are in `results/experiments/mlp_weight_decay/`.
- **V, Verified where we did not tune:** each candidate was scored on the same validation split with unchanged `client/accept.py`. No Field A, Field B, or frozen-test data was used for tuning.
- **Alternatives eliminated:** weight decay 0.00001 and 0.0001 worsened validation loss and cost; 0.001 further worsened validation loss and failed the automation term.
- **E, Explain and record:** keep `NN_WEIGHT_DECAY = 0` in `src/settings.py`. None of the tested regularization values improved validation loss over the reference, so weight decay did not solve the observed overfitting signal in this search. The epoch-16 checkpoint remains the reference.
- **What would change this decision:** a broader, predeclared search or repeated-seed validation showing a regularized candidate improves loss and routing terms consistently.
