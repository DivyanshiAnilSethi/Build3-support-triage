TEMPLATE: delete this line when you fill this file.

# Decision log

Write each decision on the day you take it, with the numbers that decided it. Each entry follows PROVE, the framework to do from the brief (our construction): which split the numbers came from, what the reference was, the one change, where it was verified, and what you decided. An entry without numbers is an opinion, and the strict PM will say so.

Rules:

1. One entry per decision, numbered DEC-001, DEC-002 and so on. Never edit an old entry; new evidence opens a new entry that refers back to it.
2. Every number names the file the client's scorer wrote it to.
3. The owner writes the entry and a teammate reviews it in the same pull request.
4. List at least three alternatives for the operating point decision, each with its number (requirement R4).

## Index

| ID | Date | Decision in one line | Owner | Reviewed by |
|---|---|---|---|---|
| DEC-001 | 7 Dec 2026 | Remove exact normalised train/frozen-test text overlaps before splitting; keep remaining duplicate groups together | Riya Hariya | Nitish Varma |
| DEC-002 | 7 Dec | Keyword router is our reference: 24.0% misroutes, 45 of 119 fraud wrong | Divyanshi Sethi | Nitish Varma |
| DEC-003 | 8 Dec | Baseline operating point: threshold 0.5 + fraud rule 0.2 (all five terms pass on validation) | Divyanshi Sethi | Nitish Varma |

## Entry format

### DEC-000 Cap message length at 64 tokens (EXAMPLE: the decision and its numbers are invented and unrelated to your client terms)

- **Date and owner:** <day>, <name>. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** numbers from validation split v1, `data/splits/val.csv`, unchanged since commit <hash>.
- **R, Reference first:** no cap: 2.4 seconds per epoch, validation loss 0.61 (`results/val/nocap.json`).
- **O, One change:** cap at 64 tokens: 1.6 seconds per epoch, validation loss 0.61 (`results/val/cap64.json`).
- **V, Verified where we did not tune:** field sample A: no change in the share of messages auto-routed.
- **Alternatives eliminated:** cap at 16 tokens (validation loss 0.70, cuts the end off 9% of messages); cap at 128 tokens (2.3 seconds per epoch, no gain over 64).
- **E, Explain and record:** cap at 64 tokens. It saves a third of the training time and loses nothing we can measure. We revisit it if the bank's own messages turn out longer than the training data.
- **What would change this decision:** <the result that would reopen it>.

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