TEMPLATE: delete this line when you fill this file.

# Data audit

Owner: Riya Hariya, Data and Evaluation Owner. Due at the Stage 1 gate, Mon 7 Dec, 23:59 IST.

Answer every question below with a number, a table or a short quote from the data, and name the script that produced it. A question you cannot answer yet stays visible with "open" and a date. Nothing here should be guessed.

Answer every question below with a number, a table or a short quote from the data, and name the script that produced it. A question you cannot answer yet stays visible with "open" and a date. Nothing here should be guessed.

## 1. Sources and licences

| Source | Link you downloaded from | Licence | Rows you received | What the licence lets you do | How you will cite it |
|---|---|---|---|---|---|
| Banking77 train | | | | | |
| Banking77 test | | | | | |
| CLINC150 | | | | | |

- Did `client/build_data.py` report that every file matches the client's copy?
- Copies of these datasets exist on other sites. Why does the source you use matter?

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

`src/data.py` keeps normalized duplicate groups together on one side of the split. For the conflicting group, the lexicographically first intent determines the split stratum, while both original labels are preserved. No labels are silently changed. The final training split contains 26 repeated-text rows; none of those normalized texts occur in validation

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

- Draw 50 training messages at random with a fixed seed (record the seed). Two members each mark every message as agree, disagree or unsure with its label, using `client/queues.md` and the map.
- What share do you disagree with? Where do the disagreements cluster?
- If some labels are wrong, what is the most accuracy any model could honestly show, and what does that tell you about a vendor quoting a single accuracy figure?

## 7. What the data lacks for an Indian bank


Counts below are from the raw Banking77 source and `data/audit_stats.json`: UPI appears in 4 messages; KYC, rupee/rupees, INR, Aadhaar/Aadhar, GPay, PhonePe, Paytm, NEFT, and IMPS each appear in 0. The dataset also lacks representative Indian currency and Hinglish phrasing. Field Sample B will test messages independently written by people outside the team, including Indian payment rails, rupee amounts, KYC, and Hinglish. Many HUMAN routes or wrong-queue predictions on Field Sample B would be concerning. Keyword counts alone do not establish language coverage.

## 8. Decisions taken from this audit

| Decision | Entry in `docs/DECISIONS.md` | Owner |
|---|---|---|
| Exclude frozen-test text overlaps before splitting; keep remaining normalized duplicate groups together | DEC-001 | Data and Evaluation Owner |
TEMPLATE: delete this file-level marker when the remaining audit sections are complete.
