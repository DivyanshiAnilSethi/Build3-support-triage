# Product requirements: support inbox triage for the bank

This PRD defines the support-message routing problem, guardrails, validation targets, and evidence used to choose a model.

| Owner             | Reviewed by                  | Version and date | Pull request |
| ----------------- | ---------------------------- | ---------------- | ------------ |
| Sagar Singh Bhati | Divyanshi Sethi, Riya Hariya | v1, Mon 7 Dec    | #7           |

## T: Task. The problem in the client's money

The bank receives about 40,000 support messages a week. Today a person reads and routes every one, which costs Rs 12 a message, or Rs 12,000 per 1,000 messages; a message in the wrong queue costs Rs 40 to move, and a fraud message in a non-fraud queue costs a further Rs 2,000 because the card stays live. All figures are invented for teaching by the brief. For every message our system decides one of seven queues (FRAUD, CARDS, CHARGES, TRANSFERS, TOPUPS, ACCOUNT, CASH) or HUMAN, which hands it to a person.

**Users and their journey.** The customer writes the message; the triage agent reads what the system hands to a person; queue agents answer messages in their queue and move misroutes; the fraud desk freezes cards; the operations lead watches cost and backlog.

```mermaid
flowchart LR
  A[Customer message arrives] --> B{Empty or not about banking?}
  B -- yes --> H[Triage agent reads it: HUMAN]
  B -- no --> C{Model confidence at or above threshold?}
  C -- no --> H
  C -- yes --> D{Predicted queue is FRAUD?}
  D -- yes --> F[Fraud desk freezes card]
  D -- no --> Q[Queue agent answers]
  Q --> M{Wrong queue?}
  M -- yes --> R[Agent moves it: Rs 40]
```

## R: Risk. What each wrong call costs

| Wrong call                                  | Who is hurt, and how                                                  | Cost in the client's model | Cost the model leaves out                                     |
| ------------------------------------------- | --------------------------------------------------------------------- | -------------------------- | ------------------------------------------------------------- |
| A fraud message routed to a non-fraud queue | Customer: card stays live while the message waits; bank: fraud losses | Rs 40 + Rs 2,000           | Money stolen meanwhile, customer trust, regulatory complaints |
| A misroute between two ordinary queues      | Customer waits longer; agent time spent moving it                     | Rs 40                      | Customer frustration, repeat contacts                         |
| An out-of-scope message auto-routed         | Queue agent wastes time on a non-banking message                      | Rs 40                      | A real but unusual need may be missed                         |
| A clear banking message handed to a person  | Bank pays for a read it did not need                                  | Rs 12                      | Slower reply for the customer                                 |

## I: Inputs. What you have and what you lack

- Banking77 (PolyAI, CC BY 4.0): 10,003 labelled training messages in 77 intents, mapped to 7 queues by the client; CLINC150 (CC BY 3.0) supplies out-of-scope messages and field sample A. After removing 26 frozen-test text overlaps, our fixed split has 8,582 train and 1,595 validation messages (119 fraud, 100 out of scope), seed 20261207 (DEC-001).
- Biggest weakness for an Indian bank: the data is UK English; UPI appears in only 4 messages, and rupee, KYC, Aadhaar, Paytm and Hinglish are almost absent (`docs/DATA_AUDIT.md` section 7).
- Field sample B is intended to test whether Indian customers' wording breaks the model. The current 40-row file is synthetic smoke-test data, not independently collected field evidence; do not use it to claim customer performance or annotator agreement.

## Scope and non-goals

- In scope: routing one English text message to one of 7 queues or HUMAN, with a confidence and a threshold chosen on validation; a one-command predict tool.
- Not in scope this week: writing replies to customers; Hindi or Hinglish models; voice, images or attachments; changing the client's queues or intent map (raised as change requests instead); live deployment.

## Success measures linked to the client terms

On our validation split the client's limits scale to: fraud at most 1 of 119, out of scope at most 10 of 100.

| Client term                                 | How we measure it          | Our target on validation, with margin | Evidence file                                                    |
| ------------------------------------------- | -------------------------- | ------------------------------------- | ---------------------------------------------------------------- |
| Fraud messages auto-routed to a wrong queue | `client/accept.py score` | 0 of 119 (limit 1)                    | `results/val/keyword.json`, `baseline.json`, `neural_mlp.json` |
| Out-of-scope messages auto-routed           | `client/accept.py score` | at most 5 of 100 (limit 10)           | `results/val/keyword.json`, `baseline.json`, `neural_mlp.json` |
| Misroutes among auto-routed messages        | `client/accept.py score` | at most 2.5% (limit 3%)               | `results/val/keyword.json`, `baseline.json`, `neural_mlp.json` |
| Messages auto-routed                        | `client/accept.py score` | at least 75% (limit 70%)              | `results/val/keyword.json`, `baseline.json`, `neural_mlp.json` |
| Cost per 1,000 messages                     | `client/accept.py score` | below Rs 10,000 (limit Rs 12,000)     | `results/val/keyword.json`, `baseline.json`, `neural_mlp.json` |

Our targets are stricter than the limits because validation comes from the same source as training and is easier than the frozen test and real customer messages.

## A: Alternatives. Eliminated one at a time, with a number

| Option                       | What it is                                                                                      | Evidence for                          | Evidence against                                                        | The deciding number                                                                                 | Verdict and date                                    |
| ---------------------------- | ----------------------------------------------------------------------------------------------- | ------------------------------------- | ----------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| Keyword router               | The client's 7 ordered rules; first match wins, no match goes to HUMAN                          | Simple, already in use                | Misses fraud worded without keywords; earlier rules grab mixed messages | 45 of 119 fraud wrong, 24.0% misroutes, Rs 66,642 per 1,000 (`results/val/keyword.json`, DEC-002) | Eliminated as the product, kept as reference, 7 Dec |
| TF-IDF + logistic regression | Word and word-pair weights, probabilities for 77 intents summed to 7 queues, threshold to HUMAN | Fast, explainable, gives a confidence | Ignores word order beyond pairs | 26 of 1,353 auto-routed messages misrouted (1.9%); 0/119 fraud wrong; 5/100 out-of-scope auto-routed; 84.8% auto-routed; Rs 2,472.73 per 1,000. All five terms pass on validation (`results/val/baseline.json`; threshold 0.5, fraud rule 0.2 in DEC-003). | Selected as baseline, 8 Dec |
| TF-IDF + neural MLP          | Word unigram/bigram TF-IDF into a 256-unit MLP, dropout 0.5, early stopping                       | Learns non-linear feature combinations | Harder to explain; Field A generalization is weak                        | At threshold 0.60, fraud guard 0.05, OOS cutoff 0.02: 1,373/1,595 auto-routed (86.08%); 30/1,373 misroutes (2.18%); 0/119 fraud wrong; 3/100 OOS auto-routed; Rs 2,422.57 per 1,000. All five validation terms pass (`results/val/neural_mlp.json`; DEC-005/006). Field A fails terms (`results/field/neural_mlp_field_a.json`). | Validation-selected candidate, not yet a frozen-test ship decision, 10 Dec |

## G: Guardrails. When the system refuses and hands over

- Empty or whitespace-only message → HUMAN. Test: `python src/predict.py ""` prints HUMAN.
- Confidence of the best queue below the chosen threshold → HUMAN. Test: the threshold in the settings file is applied in `results/val/*.csv`; every row below it is HUMAN.
- Message not about banking → HUMAN because confidence is low. Test: at most 5 of the 100 out-of-scope validation messages are auto-routed.
- Nonsense input (e.g. "asdfgh") → HUMAN. Test: `python src/predict.py "asdfgh"` prints HUMAN.
- Fraud guard: for the baseline, a message with FRAUD probability at least 0.20 but another top queue is sent to HUMAN. For the neural MLP the guard is 0.05; its OOS probability cutoff is 0.02. Values are in `src/settings.py` and DEC-003/006.

## E: Evidence that would change the decision

- If fraud messages auto-routed to a wrong queue exceed 1 of 119 on validation at every threshold that keeps at least 70% auto-routed, we do not ship that model without an added fraud rule.
- If any system fails a client term on the frozen test at `v1-freeze`, we report it as failed and do not claim the client's terms are met.
- If misroutes on field sample B are more than double those on validation, we report that customers do not write like the training data (client claim 3) and recommend collecting Indian messages before launch.

## Risks to the project this week

| Risk                                    | Likelihood | Impact | Mitigation                                                    | Owner             |
| --------------------------------------- | ---------- | ------ | ------------------------------------------------------------- | ----------------- |
| No threshold meets the fraud term       | Medium     | High   | Try a fraud rule and record it as an alternative              | Divyanshi Sethi   |
| Neural model does not generalize to field wording | Medium | High | Field A fails validation terms; report the gap and collect independent Field B messages before claiming customer performance | Nitish Varma |
| Independent Field B messages are not yet collected | High | Medium | Collect 40 external messages, 10 per member, remove personal details, and independently double-label | Sagar Singh Bhati |
| A late split change invalidates numbers | Low        | High   | Split frozen after Tuesday's gate; check val ids on Wednesday | Riya Hariya       |
