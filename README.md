# Support Inbox Triage for an Indian Digital Bank

This prototype routes English support messages to one of seven bank queues or to a human agent. On the 1,595-message validation split, the selected TF-IDF MLP auto-routed 1,373 messages (86.08%) at an estimated Rs 2,422.57 per 1,000, versus the brief's Rs 12,000 manual-routing cost. Field A results fail the applicable terms, so the validation savings are not a deployment claim.

Build 3, Cohort 2, IIT Gandhinagar PG Diploma in AI-ML and Agentic AI Engineering. The client and every business figure are invented for teaching. Freshworks and Freshdesk are named to make the scenario concrete; Freshworks did not supply this project or its data.

## Frozen-test verdict: pending

No official frozen-test runs have been recorded yet: `results/final/` is empty and the `v1-freeze` tag has not been created. Run the scorer only on committed predictions at the freeze; copy the results from `results/final/*.json` and `results/test_runs.log` into this table.

| System | Fraud missed (of 240), limit 4 | Out-of-scope auto-routed (of 300), limit 30 | Misroutes among auto-routed, limit 3% | Auto-routed, at least 70% | Cost per 1,000, below Rs 12,000 | Verdict |
|---|---|---|---|---|---|---|
| Keyword router (the client's) | Not run | Not run | Not run | Not run | Not run | Pending |
| TF-IDF plus logistic regression | Not run | Not run | Not run | Not run | Not run | Pending |
| TF-IDF MLP (PyTorch) | Not run | Not run | Not run | Not run | Not run | Pending |

No ship recommendation is made yet: frozen-test results are missing, and the selected MLP also fails the applicable terms on Field A.

## How to run it

From the repository root. In Codespaces/Linux, the setup script installs CPU-only PyTorch and project dependencies:

```bash
bash setup.sh
python client/build_data.py
python src/data.py build
python src/predict.py "I want to reset my password"
```

On Windows PowerShell, create and activate a virtual environment, install CPU PyTorch, then install the remaining requirements:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python src/predict.py "I want to reset my password"
```

To reproduce validation predictions and the baseline trade-off chart:

```bash
python src/keyword_router.py data/splits/val.csv results/val/keyword.csv
python client/accept.py score --gold data/splits/val.csv --pred results/val/keyword.csv --out results/val/keyword.json
python src/baseline.py
python client/accept.py score --gold data/splits/val.csv --pred results/val/baseline.csv --out results/val/baseline.json
python src/neural_mlp.py
python src/baseline.py --sweep
python src/chart.py
python src/score_synthetic_field_b.py
python src/score_synthetic_field_b_baseline.py
```

`src/baseline.py` saves the TF-IDF/logistic-regression pair as `models/baseline.joblib`. `src/predict.py` loads the PyTorch MLP and its TF-IDF vectorizer; prediction does not train the model. The repository does not record setup or training timings on a 2-core Codespace; dependency downloads and training time vary by environment.

## Architecture

```mermaid
flowchart LR
  A[Support message] --> B{Empty or no known words?}
  B -- yes --> H[HUMAN]
  B -- no --> C[Saved TF-IDF vectorizer]
  C --> D[Saved PyTorch MLP]
  D --> E[Intent probabilities]
  E --> F[Sum intents into queue probabilities]
  F --> G{Confidence, fraud, and OOS guards in src/settings.py}
  G -- guard triggered --> H
  G -- accepted --> Q[One of seven queues]
  F --> S[client/accept.py scores saved predictions]
```

The CLI loads `models/neural_mlp.pt` and `models/neural_mlp_tfidf.pkl`, maps intent probabilities into queue probabilities, and applies the confidence, fraud, and out-of-scope thresholds from `src/settings.py`. Empty input, text with no learned words, or messages that trigger a guard go to `HUMAN`; otherwise, the highest-scoring queue is returned.

## Decisions that shaped the system

| Decision | Alternatives eliminated, with numbers | Entry |
|---|---|---|
| Baseline: threshold 0.50, fraud guard 0.20 | Passes all five validation terms: 0/119 fraud wrong, 5/100 OOS auto-routed, 26/1,353 misroutes (1.92%), 84.83% auto-routed, Rs 2,472.73 per 1,000. | `docs/DECISIONS.md` DEC-003 |
| Neural candidate: MLP threshold 0.60, fraud guard 0.05, OOS cutoff 0.02 | Passes all five validation terms: 0/119 fraud wrong, 3/100 OOS auto-routed, 30/1,373 misroutes (2.18%), 86.08% auto-routed, Rs 2,422.57 per 1,000. Field A fails; this is not a ship decision. | `docs/DECISIONS.md` DEC-005/006 |
| Add MLP OOS cutoff 0.02 after error review | From cutoff 0.00 to 0.02: OOS auto-routes 5→3, misroutes 34→30, auto-route share 89.47%→86.08%, cost Rs 2,116.61→Rs 2,422.57 per 1,000; all five validation terms still pass. | `docs/DECISIONS.md` DEC-006 |

**Stopping rule for the neural model:** stop when validation loss fails to improve for 3 consecutive epochs and restore the best checkpoint. The MLP's best validation loss was 0.5032 at epoch 16; training stopped after epoch 19 (`results/neural_mlp_loss.csv`, `docs/DECISIONS.md` DEC-005/007).

## Field samples

| Sample | What it is | Result | Evidence |
|---|---|---|---|
| A | 360 banking and card messages from CLINC150, not bank customer traffic | Neural MLP auto-routed 230/360 (63.89%); 28/230 auto-routes were wrong (12.17%); 5/90 fraud messages were misrouted; Rs 35,222.22 per 1,000. Fails the applicable terms. | `results/field/neural_mlp_field_a.json` |
| B | 40 synthetic smoke-test messages; `label_1` and `label_2` repeat the intended label | MLP: 26/40 auto-routed, 1/26 errors, 0/5 fraud wrong, 0/5 OOS auto-routed, Rs 5,200 per 1,000. Logistic regression: 26/40 auto-routed, 2/26 errors, 0/5 fraud wrong, 1/5 OOS auto-routed, Rs 6,200 per 1,000. Pipeline checks only, not real Field B performance or annotator agreement. | `results/field/synthetic_smoke_mlp.json`, `results/field/synthetic_smoke_logistic.json` |

Field A shows a substantial generalization gap between validation and a separate banking-message sample. The synthetic Field B smoke test checks that the routing and scoring pipeline runs; independently written and double-labelled external messages are still needed to assess customer wording.

## Known limitations

- **Frozen-test decision is pending:** `results/final/` has no official results and the `v1-freeze` tag is absent, so the verdict table and ship recommendation are not yet supported by frozen-test evidence.
- **Field generalization is weak:** the selected MLP misses 5 of 90 fraud examples in Field A, misroutes 28 of 230 auto-routed messages, and costs Rs 35,222.22 per 1,000 (`results/field/neural_mlp_field_a.json`).
- **Field B is not real field evidence yet:** the current 40 messages are synthetic and both label columns repeat the intended labels. The two smoke-test scores check the routing pipeline only; they cannot measure customer performance or human label agreement (`results/field/synthetic_smoke_mlp.json`, `results/field/synthetic_smoke_logistic.json`).
- **Indian language coverage is limited:** the Banking77 training source contains only 4 messages with the whole word UPI and none with the audited KYC, rupee, INR, Aadhaar, GPay, PhonePe, Paytm, NEFT or IMPS terms (`docs/DATA_AUDIT.md`).
- **Prototype scope:** the CLI routes one text message at a time; it has not been integrated with a live support inbox or deployment system.

## Team and roles

| Member | GitHub | Role |
|---|---|---|
| Riya Hariya | `@riya-hariya` | Data and Evaluation Owner |
| Divyanshi Sethi | `@DivyanshiAnilSethi` | Baseline and Operating-Point Owner |
| Nitish Varma | `@Nitishvarma50` | Neural Model Owner |
| Sagar Singh Bhati | `@rajput-sagar-ai` | Product and Field Owner |

Who did what, with pull request numbers: `docs/CONTRIBUTIONS.md`.

## Videos

Main video, `video/main.mp4`, <length>. Chapters: <mm:ss member, part>; <...>.

Top-up video, `video/topup.mp4`, <length>. Changes shown, each with its commits: <change: commit hashes>; <...>.

## How we used AI

ChatGPT assisted with explaining the routing code, drafting documentation, and implementing the single-message predictor and synthetic smoke-test scorers. The team used the repository's acceptance scorer for reported metrics; AI-generated Field B examples remain marked as synthetic and are not presented as external customer evidence. Conversation transcripts are not stored in this repository.

## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Current `data/field_b.csv`: 40 synthetic smoke-test messages. They are not external field responses and must not be presented as real customer evidence.

The files in `client/` come from the client and are used unchanged.
