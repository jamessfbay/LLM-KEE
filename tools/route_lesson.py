"""Propose offline router lessons without authorizing production changes."""

import re


FIELDS = {
    "case", "receipt", "selected", "validation_delta", "test_delta", "lower",
    "brier_delta", "ap_delta",
}
NUMBERS = ("validation_delta", "test_delta", "lower", "brier_delta", "ap_delta")


def propose(rows):
    """Return one review-only lesson per case, preserving input order.

    All deltas are candidate minus baseline. ``test_delta`` is the holdout
    paired precision difference; ``lower`` is its lower confidence bound.
    Brier increases and average-precision decreases indicate regressions.
    Conditions accumulate in rule order; zero is not a sign reversal.
    A nonpositive lower bound gets ``uncertain_gain`` regardless of selection.
    With no flagged conditions, ``replication_review`` requests a new cohort.
    Invalid inputs raise ValueError. Receipt hashes are references supplied
    by the caller, not authenticated evidence. No input is modified.
    """
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty list of router evidence rows")
    cases, receipts = set(), set()
    for row in rows:
        if not isinstance(row, dict) or row.keys() != FIELDS:
            raise ValueError("expected exactly the router evidence fields")
        case, receipt = row["case"], row["receipt"]
        if not isinstance(case, str) or not case.strip() or case in cases:
            raise ValueError("case must be a unique nonempty string")
        if (not isinstance(receipt, str)
                or not re.fullmatch(r"[0-9a-f]{64}", receipt)
                or receipt in receipts):
            raise ValueError("receipt must be a unique lowercase SHA256 hash")
        cases.add(case)
        receipts.add(receipt)
        if row["selected"] not in ("baseline", "candidate"):
            raise ValueError("selected must be baseline or candidate")
        for field in NUMBERS:
            value = row[field]
            if type(value) not in (int, float) or not -1 <= value <= 1:
                raise ValueError(f"{field} must be a finite number in [-1, 1]")

    lessons = []
    for row in rows:
        tags, checks = [], []

        def add(tag, check):
            tags.append(tag)
            checks.append(check)

        if row["selected"] == "candidate" and row["test_delta"] < 0:
            add("rollback_review", "Review rollback evidence by retesting candidate "
                "versus baseline on paired holdout precision.")
        if row["selected"] == "baseline" and row["lower"] > 0:
            add("missed_gain", "Review the missed candidate gain by repeating the "
                "paired holdout precision comparison and lower confidence bound.")
        validation, test = row["validation_delta"], row["test_delta"]
        if validation < 0 < test or test < 0 < validation:
            add("drift", "Test cohort and time slices to investigate the precision "
                "sign reversal between validation and holdout.")
        if row["brier_delta"] > 0:
            add("calibration", "Test calibration on held-out predictions and "
                "compare candidate and baseline Brier scores.")
        if row["ap_delta"] < 0:
            add("rank_loss", "Test ranking regressions by comparing candidate and "
                "baseline average precision on paired holdout examples.")
        if row["lower"] <= 0:
            add("uncertain_gain", "Collect additional paired holdout evidence and "
                "recompute the precision lower confidence bound.")
        if not tags:
            add("replication_review", "Request independent replication of the "
                "candidate versus baseline comparison on a new cohort.")
        lessons.append({
            "case": row["case"], "receipt": row["receipt"], "tags": tags,
            "next_test": "Review only: " + " ".join(checks),
        })
    return {
        "status": "review_only", "production_authorized": False,
        "lessons": lessons,
    }
