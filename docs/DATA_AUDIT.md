TEMPLATE: delete this line when you fill this file.

# Data audit

Owner: Riya Hariya, Data and Evaluation Owner. Due at the Stage 1 gate, Mon 7 Dec, 23:59 IST.

Answer every question below with a number, a table or a short quote from the data, and name the script that produced it. A question you cannot answer yet stays visible with "open" and a date. Nothing here should be guessed.

## 1. Sources and licences

| Source | Link you downloaded from | Licence | Rows you received | What the licence lets you do | How you will cite it |
|---|---|---|---|---|---|
| Banking77 train | [PolyAI CSV](https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv) | CC BY 4.0 | 10,003 | Share and adapt, including commercially, with attribution, a link to the licence, and notice of changes | Casanueva et al. (2020), “Efficient Intent Detection with Dual Sentence Encoders”; dataset at [PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets) |
| Banking77 test | [PolyAI CSV](https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv) | CC BY 4.0 | 3,080 | Share and adapt, including commercially, with attribution, a link to the licence, and notice of changes | Casanueva et al. (2020), “Efficient Intent Detection with Dual Sentence Encoders”; dataset at [PolyAI](https://github.com/PolyAI-LDN/task-specific-datasets) |
| CLINC150 (`data_full.json`) | [CLINC JSON](https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json) | CC BY 3.0 Unported | 23,700 across train, validation, test, and OOS partitions | Share and adapt with attribution and the licence terms; preserve attribution and indicate changes | Larson et al. (2019), “An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction”; [CLINC repository](https://github.com/clinc/oos-eval) |

- `client/build_data.py` pins source-file SHA-256 hashes and expected hashes for the generated frozen test and field sample A. In this Windows checkout, both generated files match the expected hashes after normalising CRLF line endings to LF. A fresh raw-byte success message from `python client/build_data.py` has not been captured here.
- The source matters because the client pins exact file hashes. A mirror may redistribute the same named dataset with changed rows, labels, or formatting, making results incomparable; cite the original owners and paper as well as using the exact client-pinned files.

## 2. Counts and balance

The Banking77 source has 10,003 training messages across 77 intents. Full per-intent counts are in data/audit_stats.json, produced by python src/data.py audit --out data/audit_stats.json.

Smallest five intents: contactless_not_working 35, virtual_card_not_working 41, card_acceptance 59, card_swallowed 61, lost_or_stolen_card 82. Largest five: card_payment_fee_charged 187, direct_debit_payment_not_recognised 182, balance_not_updated_after_cheque_or_cash_deposit 181, wrong_amount_of_cash_received 180, cash_withdrawal_charge 177.

| Queue | Banking77 train count | Train % | Frozen in-scope count | Frozen in-scope % |
|---|---:|---:|---:|---:|
| ACCOUNT | 1,013 | 10.13 | 360 | 11.69 |
| CARDS | 2,390 | 23.89 | 840 | 27.27 |
| CASH | 644 | 6.44 | 200 | 6.49 |
| CHARGES | 2,560 | 25.59 | 680 | 22.08 |
| FRAUD | 799 | 7.99 | 240 | 7.79 |
| TOPUPS | 1,188 | 11.88 | 360 | 11.69 |
| TRANSFERS | 1,409 | 14.09 | 400 | 12.99 |

The frozen test has 40 Banking77 examples per intent, so its queue mix reflects the number of intents mapped to each queue rather than the original training proportions. `CASH` is the smallest queue (644 messages); a smaller sample gives a model fewer examples of that queue's patterns and may increase its queue-specific errors.

## 3. Message length

Measured on the Banking77 training source by `python src/data.py audit --out data/audit_stats.json`: shortest 2 words, median 10, 95th percentile 29, longest 79. The five shortest and five longest examples are stored in `data/audit_stats.json`. Short requests include 'Cancel Transaction' and 'passcode retrieval'; long examples include detailed identity-verification instructions and a description of unexpected transfer fees. Preserve messages up to the observed maximum (at least 79 words for a whitespace-tokenized model). Empty input should route to `HUMAN` under the product guardrail and be verified in the CLI.

## 4. Repeats and conflicts

Normalization matches the client leak checker: lowercase text, replace non-alphanumeric characters with spaces, then collapse whitespace. The raw Banking77 training source has 31 repeated normalized-text groups, with 31 extra rows beyond one per group. One pair, 'Has my top up gone through?', has conflicting labels: `pending_top_up` and `top_up_reverted`. These statistics are in `data/audit_stats.json`.

`src/data.py` keeps normalized duplicate groups together on one side of the split. For the conflicting group, the lexicographically first intent determines the split stratum, while both original labels are preserved. No labels are silently changed. The final training split contains 26 repeated-text rows; none of those normalized texts occur in validation.

## 5. Overlaps between sets


The committed split builder uses `src/data.py build`: 15% validation target per intent, fixed seed `20261207`, normalized duplicate groups kept together, and 100 OOS rows appended to both train and validation. It removes exact normalized text overlaps with the frozen test before splitting, comparing text only and not using frozen-test labels. The builder removed 26 Banking77 rows; final split sizes are 8,582 train (8,482 Banking77 + 100 OOS) and 1,595 validation (1,495 Banking77 + 100 OOS).

`python client/build_data.py` confirmed `frozen_test.csv` and `field_a.csv` match the client's copies. Output from `python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv`:

```text
Leak check: 8582 training rows, 1595 validation rows (text compared after lower-casing and removing punctuation)
Validation rows whose text also appears in training: 0   PASS
Rows of field_a.csv that appear in training: 0   PASS
Repeated texts inside training: 26   (for your data audit)
Training texts that also appear in the frozen test: 0   (decide what to do, and record it)
Leak check passed
```

The frozen-test overlap action is documented in DEC-001. Repeated normalized texts within training remain as source examples but are kept together; there is no train/validation text leakage.

## 6. A 50-message read for label quality

**Open — 11 Dec 2026.** The 50-message sample already exists at `docs/label_audit_50.csv`; all 50 message IDs are present in the current training split. The `Riya`, `Nitish`, `final_status`, and `note` fields are still blank. Riya and Nitish should independently mark each message agree, disagree, or unsure against `client/queues.md` and `client/intent_to_queue.csv`. After both reviews, report disagreements / 50 and the intents or queues where they cluster. Any accuracy ceiling applies only to this reviewed sample, not the whole dataset.

## 7. What the data lacks for an Indian bank


Counts below are case-insensitive whole-word matches in the raw 10,003-message Banking77 training source. `python src/data.py audit --out data/audit_stats.json` produces them under `indian_context_term_message_counts`.

| Term | Messages |
|---|---:|
| UPI | 4 |
| KYC, rupee, rupees, INR, Aadhaar, Aadhar, GPay, PhonePe, Paytm, NEFT, IMPS | 0 each |

The current `notebook/data.ipynb` and `notebook/explore.ipynb` contain no India-term count output, so the reproducible audit JSON is the source of record. The English dataset also lacks representative Indian currency and Hinglish phrasing; keyword counts alone do not establish language coverage.

**Open — 11 Dec 2026.** `data/field_b.csv` has 40 synthetic smoke-test messages. Its two label columns duplicate the intended synthetic labels, so they do not measure human agreement and must not be reported as Field B performance. Replace them with 40 independently written messages from people outside the team, 10 per member, remove personal details, and have two members label every message before scoring separately from validation and the frozen test.

For a technical smoke test only, `python src/score_synthetic_field_b.py` routes these examples with the saved MLP and writes `results/field/synthetic_smoke_mlp.csv` and `.json`. The MLP auto-routed 26/40, sent 14/40 to HUMAN, and made 1/26 auto-route errors (B23: intended TOPUPS, predicted TRANSFERS); it had 0/5 fraud errors, 0/5 OOS auto-routes, and Rs 5,200 per 1,000. `python src/score_synthetic_field_b_baseline.py` runs the saved logistic-regression baseline: 26/40 auto-routed, 2/26 auto-route errors, 0/5 fraud errors, 1/5 OOS auto-routed, and Rs 6,200 per 1,000. These numbers measure agreement with synthetic intended labels only; the acceptance terms are only a guide on this sample, and neither result is customer-field performance or evidence of annotator agreement.

## 8. Decisions taken from this audit

| Decision | Entry in `docs/DECISIONS.md` | Owner |
|---|---|---|
| Exclude frozen-test text overlaps before splitting; keep remaining normalized duplicate groups together | DEC-001 | Data and Evaluation Owner |
TEMPLATE: delete this file-level marker when the remaining audit sections are complete.
