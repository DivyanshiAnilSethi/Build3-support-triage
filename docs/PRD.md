# Product requirements: support inbox triage for the bank

One page when filled. Cut words, never sections. Each section follows a letter of TRIAGE, the framework to think from the brief (our construction).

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

- Banking77 (PolyAI, CC BY 4.0): 10,003 labelled training messages in 77 intents, mapped to 7 queues by the client; CLINC150 (CC BY 3.0) supplies out-of-scope messages and field sample A. Our split: 8,451 train, 1,596 validation (119 fraud, 100 out of scope), seed 20261207 (DEC-001).
- Biggest weakness for an Indian bank: the data is UK English; UPI appears in only 4 messages, and rupee, KYC, Aadhaar, Paytm and Hinglish are almost absent (`docs/DATA_AUDIT.md` section 7).
- Field sample B (about 40 messages written by people outside the team, double-labelled) tests whether Indian customers' wording breaks the model.

## Scope and non-goals

- In scope: routing one English text message to one of 7 queues or HUMAN, with a confidence and a threshold chosen on validation; a one-command predict tool.
- Not in scope this week: writing replies to customers; Hindi or Hinglish models; voice, images or attachments; changing the client's queues or intent map (raised as change requests instead); live deployment.

## Success measures linked to the client terms

On our validation split the client's limits scale to: fraud at most 1 of 119, out of scope at most 10 of 100.

| Client term                                 | How we measure it          | Our target on validation, with margin | Evidence file                                                    |
| ------------------------------------------- | -------------------------- | ------------------------------------- | ---------------------------------------------------------------- |
| Fraud messages auto-routed to a wrong queue | `client/accept.py score` | 0 of 119 (limit 1)                    | `results/val/keyword.json`, `baseline.json`, `neural.json` |
| Out-of-scope messages auto-routed           | `client/accept.py score` | at most 5 of 100 (limit 10)           | `results/val/keyword.json`, `baseline.json`, `neural.json` |
| Misroutes among auto-routed messages        | `client/accept.py score` | at most 2.5% (limit 3%)               | `results/val/keyword.json`, `baseline.json`, `neural.json` |
| Messages auto-routed                        | `client/accept.py score` | at least 75% (limit 70%)              | `results/val/keyword.json`, `baseline.json`, `neural.json` |
| Cost per 1,000 messages                     | `client/accept.py score` | below Rs 10,000 (limit Rs 12,000)     | `results/val/keyword.json`, `baseline.json`, `neural.json` |

Our targets are stricter than the limits because validation comes from the same source as training and is easier than the frozen test and real customer messages.

## A: Alternatives. Eliminated one at a time, with a number

| Option                       | What it is                                                                                      | Evidence for                          | Evidence against                                                        | The deciding number                                                                                 | Verdict and date                                    |
| ---------------------------- | ----------------------------------------------------------------------------------------------- | ------------------------------------- | ----------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| Keyword router               | The client's 7 ordered rules; first match wins, no match goes to HUMAN                          | Simple, already in use                | Misses fraud worded without keywords; earlier rules grab mixed messages | 45 of 119 fraud wrong, 24.0% misroutes, Rs 66,642 per 1,000 (`results/val/keyword.json`, DEC-002) | Eliminated as the product, kept as reference, 7 Dec |
| TF-IDF + logistic regression | Word and word-pair weights, probabilities for 77 intents summed to 7 queues, threshold to HUMAN | Fast, explainable, gives a confidence | Ignores word order beyond pairs                                         | To be filled Tue 8 Dec from `results/val/baseline.json`                                           | Pending                                             |
| Small neural model           | Word embeddings averaged, one linear layer, early stopping                                      | Learns word meaning from data         | Needs more tuning, harder to explain                                    | To be filled Wed 9 Dec                                                                              | Pending                                             |

## G: Guardrails. When the system refuses and hands over

- Empty or whitespace-only message → HUMAN. Test: `python src/predict.py ""` prints HUMAN.
- Confidence of the best queue below the chosen threshold → HUMAN. Test: the threshold in the settings file is applied in `results/val/*.csv`; every row below it is HUMAN.
- Message not about banking → HUMAN because confidence is low. Test: at most 5 of the 100 out-of-scope validation messages are auto-routed.
- Nonsense input (e.g. "asdfgh") → HUMAN. Test: `python src/predict.py "asdfgh"` prints HUMAN.
- Fraud rule: not added yet; decided on Tue 8 Dec from the baseline's validation results and recorded in DECISIONS.

## E: Evidence that would change the decision

- If fraud messages auto-routed to a wrong queue exceed 1 of 119 on validation at every threshold that keeps at least 70% auto-routed, we do not ship that model without an added fraud rule.
- If any system fails a client term on the frozen test at `v1-freeze`, we report it as failed and do not claim the client's terms are met.
- If misroutes on field sample B are more than double those on validation, we report that customers do not write like the training data (client claim 3) and recommend collecting Indian messages before launch.

## Risks to the project this week

| Risk                                    | Likelihood | Impact | Mitigation                                                    | Owner             |
| --------------------------------------- | ---------- | ------ | ------------------------------------------------------------- | ----------------- |
| No threshold meets the fraud term       | Medium     | High   | Try a fraud rule and record it as an alternative              | Divyanshi Sethi   |
| Neural model does not beat the baseline | Medium     | Medium | Report it honestly; ship the better system                    | Nitish Varma      |
| Field sample B replies arrive late      | Medium     | Medium | Each member chases their 10 by Tuesday evening                | Sagar Singh Bhati |
| A late split change invalidates numbers | Low        | High   | Split frozen after Tuesday's gate; check val ids on Wednesday | Riya Hariya       |
