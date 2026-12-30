"""Review accuracy summaries without loading data or authorizing production."""

import re


FIELDS = {
    "dataset", "receipt", "precision_delta", "ap_delta", "brier_delta",
    "lower", "decision", "production_authorized",
}


def propose(records):
    """Return evidence-linked review checks for a list of dataset summaries.

    Deltas are candidate minus baseline. ``lower`` is the paired precision
    95% lower bound, also in [-1, 1]. Invalid summaries raise ValueError.
    Each check has a kind, an actionable suggestion, and dataset/receipt
    evidence references. References are caller-supplied, not authenticated;
    the caller remains responsible for using the existing Rust registry.
    Empty evidence yields no checks and no cross-dataset candidate.
    """
    if not isinstance(records, list):
        raise ValueError("expected a list of dataset summaries")
    datasets, receipts = set(), set()
    for row in records:
        if not isinstance(row, dict) or row.keys() != FIELDS:
            raise ValueError("expected exactly the dataset summary fields")
        for field, seen in (("dataset", datasets), ("receipt", receipts)):
            value = row[field]
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"invalid {field}: expected 64 lowercase hex characters")
            if value in seen:
                raise ValueError(f"duplicate {field}")
            seen.add(value)
        for field in ("precision_delta", "ap_delta", "brier_delta", "lower"):
            value = row[field]
            if type(value) not in (int, float) or not -1 <= value <= 1:
                raise ValueError(f"invalid {field}: expected a finite number in [-1, 1]")
        if row["decision"] not in ("hold", "replicate"):
            raise ValueError("decision must be hold or replicate")
        if row["production_authorized"] is not False:
            raise ValueError("production_authorized must be False")
        if row["decision"] == "replicate" and (
            row["lower"] <= 0 or row["precision_delta"] <= 0
            or row["ap_delta"] < 0 or row["brier_delta"] > 0
        ):
            raise ValueError("replicate contradicts the reported accuracy evidence")

    checks = []

    def add(row, kind, suggestion):
        checks.append({
            "kind": kind,
            "suggestion": suggestion,
            "evidence": [{"dataset": row["dataset"], "receipt": row["receipt"]}],
        })

    for row in records:
        if row["brier_delta"] > 0:
            add(row, "separate_calibration",
                "Investigate the increased Brier score with a separate calibration "
                "review before reconsidering the hold.")
        if row["ap_delta"] < 0:
            add(row, "rank_regression",
                "Investigate the average-precision loss and review ranking "
                "regressions before reconsidering the hold.")
        if row["lower"] <= 0 or row["precision_delta"] <= 0:
            add(row, "uncertain_gain",
                "Review the paired precision interval and collect additional "
                "paired evidence before claiming a positive precision gain.")
        if row["decision"] == "hold":
            add(row, "hold_review",
                "Review the receipt's hold rationale and resolve outstanding "
                "conditions before requesting another replication.")
        else:
            add(row, "replication_review",
                "Verify the receipt and evaluation comparability in the existing "
                "Rust registry; review independent replication on another dataset.")

    return {
        "status": "review_only",
        "production_authorized": False,
        "checks": checks,
        "cross_dataset_candidate": len(records) >= 2 and all(
            row["decision"] == "replicate" for row in records
        ),
    }
