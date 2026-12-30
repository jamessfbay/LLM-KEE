"""Propose a shadow strategy from caller-supplied completed periods."""

from fractions import Fraction
import re


FIELDS = {
    "period", "receipt", "baseline_hits", "guarded_hits", "slots", "worst_group_loss",
}


def _validate(history):
    if not isinstance(history, list):
        raise ValueError("expected a list of completed periods")
    previous = ""
    receipts = set()
    for row in history:
        if not isinstance(row, dict) or row.keys() != FIELDS:
            raise ValueError("expected exactly the period summary fields")
        period = row["period"]
        if not isinstance(period, str) or not re.fullmatch(
            r"(?!0000)[0-9]{4}-(?:0[1-9]|1[0-2])", period
        ):
            raise ValueError("expected a valid YYYY-MM period")
        if period <= previous:
            raise ValueError("periods must be strictly increasing")
        previous = period

        receipt = row["receipt"]
        if not isinstance(receipt, str) or not re.fullmatch(r"[0-9a-f]{64}", receipt):
            raise ValueError("expected a lowercase SHA-256 receipt")
        if receipt in receipts:
            raise ValueError("duplicate receipt")
        receipts.add(receipt)

        slots = row["slots"]
        if type(slots) is not int or slots <= 0:
            raise ValueError("slots must be a positive integer")
        for field in ("baseline_hits", "guarded_hits", "worst_group_loss"):
            value = row[field]
            limit = 1 if field == "worst_group_loss" else slots
            if type(value) not in (int, float) or not 0 <= value <= limit:
                raise ValueError(f"invalid or out-of-range {field}")


def _hits(value):
    # Preserve decimal thresholds for fractional hits without float subtraction.
    return Fraction(str(value)) if isinstance(value, float) else value


def propose(history):
    """Return a shadow selection, diagnostic tags and chronological evidence pins.

    Validate the entire list or raise ValueError. Months must strictly increase
    (gaps allowed), receipts must be unique, and finite hits must be in [0, slots].
    worst_group_loss is the maximum group hit decrease divided by that group's
    baseline slots, floored at zero and capped at one.

    Use only the last three rows (or all if fewer). Paired precision gain is
    (guarded_hits - baseline_hits) / slots. Select guarded only if both latest
    gains are positive, total extra hits / total slots >= 0.01, and every loss
    <= 0.10. Otherwise select baseline. A tie breaks the winning streak.

    insufficient_data means fewer than two periods. recent_decline means the
    latest gain is negative, forcing immediate rollback even with a strong pool.
    direction_reversal means both signs occur in the window, ignoring ties;
    it does not block recovery after two wins. Never authorize production.
    """
    _validate(history)
    recent = history[-3:]
    deltas = [
        _hits(row["guarded_hits"]) - _hits(row["baseline_hits"])
        for row in recent
    ]
    tags = []
    if len(recent) < 2:
        tags.append("insufficient_data")
    if deltas and deltas[-1] < 0:
        tags.append("recent_decline")
    if deltas and min(deltas) < 0 < max(deltas):
        tags.append("direction_reversal")

    guarded = (
        len(recent) >= 2
        and all(delta > 0 for delta in deltas[-2:])
        and 100 * sum(deltas) >= sum(row["slots"] for row in recent)
        and all(row["worst_group_loss"] <= 0.10 for row in recent)
    )
    return {
        "selected": "guarded" if guarded else "baseline",
        "tags": tags,
        "evidence": [
            {"period": row["period"], "receipt": row["receipt"]} for row in recent
        ],
        "production_authorized": False,
    }
