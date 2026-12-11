TEMPLATE: delete this line when you fill this file.

# Who did what

Marks are individual. Each member's marks rest on that member's own commits, reviews and answers. A member whose contribution is thin can score lower than the team. This file is the map that points to that evidence; the evidence itself is the git history.

## Rules every member follows

1. Commit under your own GitHub account, with the name and email of that account.
2. Every change lands through a pull request reviewed by a named teammate. Nobody merges their own pull request.
3. Work done in a pair carries a `Co-authored-by:` line in the commit message for the second person.
4. Any member may be asked about any part of the project, so read every pull request your team merges.

## Roles

| Role | Owns in code | Owns as a decision |
|---|---|---|
| Data and Evaluation Owner | `src/data.py`, the split, the leak check, the final frozen-test runs | What counts as a fair test |
| Baseline and Operating-Point Owner | `src/keyword_router.py`, `src/baseline.py`, `src/chart.py`, `src/settings.py` | The threshold and any fraud rule |
| Neural Model Owner | `src/neural_mlp.py`, `src/neural_lstm.py`, the loss logs and curves | The stopping rule and the model choice |
| Product and Field Owner | `docs/PRD.md`, `src/predict.py`, `data/field_b.csv` collection and scoring, cost reporting | Whether to ship, in the client's money |

This is a four-member team. Assign one member to each of the four roles above. Each member gathers 10 Field Sample B messages; two members independently label every message.

## Members

Copy one block per member. Each member fills and commits their own block.
PR IDs below come from this checkout's merged-branch history. Review IDs are only those traceable to named decision-log reviews; check GitHub before treating the lists as complete. Suggested defendable numbers need each member's confirmation.

### Riya Hariya (@riya-hariya)

| Field | Entry |
|---|---|
| Role | Data & Evaluation Owner |
| Files I own | `src/data.py`, `data/splits/`, `docs/DATA_AUDIT.md`, leak-check and final frozen-test runs |
| Pull requests I authored | #4, #5, #6, #10 |
| Pull requests I reviewed | #12 (DEC-004 reviewer; verify on GitHub) |
| Decisions I own | DEC-001 |
| The one number I will defend, and its file | Proposed: 26 exact frozen-test text overlaps removed — `data/audit_stats.json` (Riya to confirm) |

### Divyanshi Sethi (@DivyanshiAnilSethi)

| Field | Entry |
|---|---|
| Role | Baseline & Operating Point Owner |
| Files I own | `src/keyword_router.py`, `src/baseline.py`, `src/chart.py`, `src/settings.py`, `docs/DECISIONS.md`, baseline results |
| Pull requests I authored | #2, #3, #8, #9, #11, #12, #13 |
| Pull requests I reviewed | #14 (DEC-005 reviewer; verify on GitHub) |
| Decisions I own | DEC-002, DEC-003, DEC-004 |
| The one number I will defend, and its file | Proposed: Rs 2,472.73 per 1,000 messages — `results/val/baseline.json` (Divyanshi to confirm) |

### Nitish Varma (@Nitishvarma50)

| Field | Entry |
|---|---|
| Role | Neural Model Owner |
| Files I own | `src/neural_mlp.py`, `src/neural_lstm.py`, `notebook/neural_model.ipynb`, neural models, loss logs and validation results |
| Pull requests I authored | #14 |
| Pull requests I reviewed | #3, #4, #8 (DEC-001/002/003 reviews; verify on GitHub) |
| Decisions I own | DEC-005 |
| The one number I will defend, and its file | Proposed: 89.47% auto-routed — `results/val/neural_mlp.json` (Nitish to confirm) |

### Sagar Singh Bhati (@rajput-sagar-ai)

| Field | Entry |
|---|---|
| Role | Product & Field Owner |
| Files I own | `docs/PRD.md`, `src/predict.py`, `data/field_b.csv` collection/scoring, cost reporting |
| Pull requests I authored | #7 |
| Pull requests I reviewed | Not recorded in the local decision log; confirm on GitHub |
| Decisions I own | None recorded in `docs/DECISIONS.md` |
| The one number I will defend, and its file | Proposed: Rs 35,222.22 per 1,000 on Field A — `results/field/neural_mlp_field_a.json` (Sagar to confirm) |
