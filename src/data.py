"""Build the fixed Stage 1 train/validation split and report data-audit facts.

Run from the repository root:

    python src/data.py build
    python src/data.py audit --out data/audit_stats.json

The split is deterministic.  Banking77 messages are stratified by intent and
normalised duplicate texts are kept together, so the same message cannot occur
on both sides of the split.  The 100 client-supplied out-of-scope validation
messages are appended only to validation; their training counterparts are
appended only to training.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent.parent
SEED = 20261207
VALIDATION_FRACTION = 0.15
TRAIN_SOURCE = ROOT / "data/raw/banking77_train.csv"
INTENT_MAP = ROOT / "client/intent_to_queue.csv"


def normalise(text: str) -> str:
    """Match the normalisation used by the client leak checker."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def word_count(text: str) -> int:
    return len(text.split())


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def intent_to_queue() -> dict[str, str]:
    return {row["intent"]: row["queue"] for row in read_csv(INTENT_MAP)}


def banking77_train() -> list[dict[str, str]]:
    mapping = intent_to_queue()
    rows = []
    for row_number, row in enumerate(read_csv(TRAIN_SOURCE), start=1):
        rows.append(
            {
                "source_row": str(row_number),
                "text": row["text"],
                "intent": row["category"],
                "queue": mapping[row["category"]],
                "source": "banking77_train",
            }
        )
    return rows


def sorted_groups(rows: list[dict[str, str]]) -> dict[str, list[list[dict[str, str]]]]:
    """Return one deterministic list of normalised-text groups per intent.

    A repeated text is a single group.  If an identical normalised text has
    conflicting intents, it is deliberately assigned to the lexicographically
    first intent for splitting; the conflict is reported by ``audit``.
    """
    by_text: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_text[normalise(row["text"])].append(row)

    grouped: dict[str, list[list[dict[str, str]]]] = defaultdict(list)
    for text_key, group in by_text.items():
        split_intent = sorted({row["intent"] for row in group})[0]
        group.sort(key=lambda row: int(row["source_row"]))
        grouped[split_intent].append(group)

    for intent, groups in grouped.items():
        groups.sort(
            key=lambda group: hashlib.sha256(
                f"{SEED}|{intent}|{normalise(group[0]['text'])}".encode("utf-8")
            ).hexdigest()
        )
    return grouped


def banking_split(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Make an approximately 80/20 intent-stratified split without text leaks."""
    train, validation = [], []
    for intent, groups in sorted_groups(rows).items():
        total = sum(len(group) for group in groups)
        target = max(1, round(total * VALIDATION_FRACTION))
        held_out = 0
        for group in groups:
            # Keep a complete repeated-text group together.  The condition
            # chooses the group while validation is still below its target.
            destination = validation if held_out < target else train
            destination.extend(group)
            if destination is validation:
                held_out += len(group)
    return train, validation


def oos_rows(filename: str, source: str) -> list[dict[str, str]]:
    rows = []
    for row_number, row in enumerate(read_csv(ROOT / "data" / filename), start=1):
        rows.append(
            {
                "source_row": str(row_number),
                "text": row["text"],
                "intent": "out_of_scope",
                "queue": "OUT_OF_SCOPE",
                "source": source,
            }
        )
    return rows


def remove_frozen_text_overlap(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], int]:
    """Remove exact normalised texts shared with the frozen test.

    The Banking77 train and test sources contain a small number of duplicate
    texts.  They are removed before splitting so the model never learns an
    answer to an exact frozen-test message.  This compares text only, never
    frozen-test queue or intent labels.
    """
    frozen_texts = {normalise(row["text"]) for row in read_csv(ROOT / "data/frozen_test.csv")}
    kept = [row for row in rows if normalise(row["text"]) not in frozen_texts]
    return kept, len(rows) - len(kept)


def write_split(path: Path, prefix: str, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda row: (row["source"], int(row["source_row"])))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "text", "queue", "intent", "source"])
        writer.writeheader()
        for number, row in enumerate(ordered, start=1):
            writer.writerow(
                {
                    "id": f"{prefix}{number:05d}",
                    "text": row["text"],
                    "queue": row["queue"],
                    "intent": row["intent"],
                    "source": row["source"],
                }
            )


def build() -> None:
    if not TRAIN_SOURCE.exists():
        raise SystemExit("STOP: data is missing. Run python client/build_data.py first.")
    clean_banking, removed = remove_frozen_text_overlap(banking77_train())
    banking_train, banking_val = banking_split(clean_banking)
    train = banking_train + oos_rows("oos_train.csv", "clinc150_oos_train")
    validation = banking_val + oos_rows("oos_val.csv", "clinc150_oos_val")
    write_split(ROOT / "data/splits/train.csv", "TR", train)
    write_split(ROOT / "data/splits/val.csv", "VA", validation)
    print(f"Wrote data/splits/train.csv with {len(train)} rows")
    print(f"Wrote data/splits/val.csv with {len(validation)} rows")
    print(f"Removed {removed} Banking77 training rows that exactly match frozen-test text")
    print(f"Seed {SEED}; Banking77 validation target {VALIDATION_FRACTION:.0%} per intent")


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    position = (len(values) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return values[lower]
    return round(values[lower] + (values[upper] - values[lower]) * (position - lower))


def audit() -> dict[str, object]:
    rows = banking77_train()
    clean_rows, frozen_overlap_rows = remove_frozen_text_overlap(rows)
    mapping = intent_to_queue()
    lengths = sorted(word_count(row["text"]) for row in rows)
    by_normalised_text: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_normalised_text[normalise(row["text"])].append(row)
    repeated_groups = {key: group for key, group in by_normalised_text.items() if len(group) > 1}
    conflicts = {
        key: group
        for key, group in by_normalised_text.items()
        if len({row["intent"] for row in group}) > 1
    }
    frozen = read_csv(ROOT / "data/frozen_test.csv")
    india_gap_terms = ["upi", "kyc", "rupee", "rupees", "inr", "aadhaar", "aadhar", "gpay", "phonepe", "paytm", "neft", "imps"]

    return {
        "script": "python src/data.py audit --out data/audit_stats.json",
        "seed": SEED,
        "normalisation": "lower-case, replace non-alphanumeric characters with spaces, then collapse whitespace",
        "banking77_train_rows": len(rows),
        "banking77_train_rows_after_exact_frozen_overlap_removal": len(clean_rows),
        "exact_normalised_frozen_overlap_rows_removed_before_split": frozen_overlap_rows,
        "intent_counts": dict(sorted(Counter(row["intent"] for row in rows).items())),
        "queue_counts_train": dict(sorted(Counter(row["queue"] for row in rows).items())),
        "queue_counts_frozen": dict(sorted(Counter(row["queue"] for row in frozen).items())),
        "message_length_words": {
            "shortest": lengths[0],
            "median": median(lengths),
            "p95": percentile(lengths, 0.95),
            "longest": lengths[-1],
        },
        "shortest_examples": [
            {"words": word_count(row["text"]), "intent": row["intent"], "text": row["text"]}
            for row in sorted(rows, key=lambda item: (word_count(item["text"]), item["text"]))[:5]
        ],
        "longest_examples": [
            {"words": word_count(row["text"]), "intent": row["intent"], "text": row["text"]}
            for row in sorted(rows, key=lambda item: (-word_count(item["text"]), item["text"]))[:5]
        ],
        "normalised_duplicate_groups": len(repeated_groups),
        "normalised_duplicate_rows_beyond_first": sum(len(group) - 1 for group in repeated_groups.values()),
        "normalised_label_conflicts": len(conflicts),
        "conflicting_examples": [
            {
                "text": group[0]["text"],
                "intents": sorted({row["intent"] for row in group}),
            }
            for group in list(conflicts.values())[:5]
        ],
        "banking77_intents_in_client_map": len(mapping),
        "indian_context_term_message_counts": {
            term: sum(bool(re.search(rf"(?<!\\w){re.escape(term)}(?!\\w)", row["text"].lower())) for row in rows)
            for term in india_gap_terms
        },
    }


def write_label_audit_sample(path: Path) -> None:
    """Choose 50 fixed Banking77 training messages for the two-person audit."""
    split_path = ROOT / "data/splits/train.csv"
    if not split_path.exists():
        raise SystemExit("STOP: build the split before selecting the label-audit sample.")
    candidates = [row for row in read_csv(split_path) if row["source"] == "banking77_train"]
    candidates.sort(key=lambda row: hashlib.sha256(f"label-audit|{SEED}|{row['id']}".encode("utf-8")).hexdigest())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "text", "intent", "queue", "reviewer_1", "reviewer_2", "final_status", "note"],
        )
        writer.writeheader()
        for row in candidates[:50]:
            writer.writerow(
                {
                    "id": row["id"],
                    "text": row["text"],
                    "intent": row["intent"],
                    "queue": row["queue"],
                    "reviewer_1": "",
                    "reviewer_2": "",
                    "final_status": "",
                    "note": "",
                }
            )
    print(f"Wrote {path.relative_to(ROOT)} with 50 fixed-seed messages for independent review")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    command.add_parser("build", help="write the deterministic train/validation split")
    audit_parser = command.add_parser("audit", help="calculate reproducible data-audit statistics")
    audit_parser.add_argument("--out", type=Path, help="write statistics as JSON")
    label_parser = command.add_parser("label-sample", help="write the 50-message manual label-audit sample")
    label_parser.add_argument("--out", type=Path, default=Path("docs/label_audit_50.csv"))
    args = parser.parse_args()

    if args.command == "build":
        build()
        return
    if args.command == "label-sample":
        destination = args.out if args.out.is_absolute() else ROOT / args.out
        write_label_audit_sample(destination)
        return
    stats = audit()
    text = json.dumps(stats, indent=2, ensure_ascii=False) + "\n"
    if args.out:
        destination = args.out if args.out.is_absolute() else ROOT / args.out
        destination.write_text(text, encoding="utf-8")
        print(f"Wrote {destination.relative_to(ROOT)}")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
