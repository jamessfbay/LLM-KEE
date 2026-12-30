"""Derive a development-only diagnostic lesson from Remotion verifier results."""

import json
import os
import re
import sys


STRATEGIES = ("unchanged", "scaled_even", "always_even")
FIELDS = {"strategy", "candidate_sha256", "upstream", "invariants", "checks_sha256"}
LESSONS = {
    "scaled_even": (
        "When scaling produces invalid frame dimensions, check whether even sizing "
        "is needed only after scaling. Verify that unscaled dimensions stay intact."
    ),
    "always_even": (
        "When frame dimensions fail parity checks, inspect the unscaled path too. "
        "Check whether the output requires even dimensions regardless of scale."
    ),
}


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def validate(runs):
    if not isinstance(runs, list) or len(runs) != len(STRATEGIES):
        raise ValueError("expected three verifier runs")
    seen = set()
    for row, strategy in zip(runs, STRATEGIES, strict=True):
        if not isinstance(row, dict) or row.keys() != FIELDS or row["strategy"] != strategy:
            raise ValueError(f"expected {strategy} verifier row")
        for key in ("candidate_sha256", "checks_sha256"):
            if not isinstance(row[key], str) or not re.fullmatch("[0-9a-f]{64}", row[key]):
                raise ValueError(f"invalid {key} for {strategy}")
        if row["candidate_sha256"] in seen:
            raise ValueError("duplicate candidate hash")
        seen.add(row["candidate_sha256"])
        for key in ("upstream", "invariants"):
            checks = row[key]
            if not isinstance(checks, list) or not checks or not all(type(v) is bool for v in checks):
                raise ValueError(f"expected nonempty boolean array for {strategy} {key}")
        if len(row["upstream"]) != 13:
            raise ValueError("expected 13 upstream results")
        if (row["checks_sha256"] != runs[0]["checks_sha256"]
                or len(row["invariants"]) != len(runs[0]["invariants"])):
            raise ValueError("verifier suites differ")


def passes(row):
    return all(row["upstream"]) and all(row["invariants"])


def propose(runs):
    validate(runs)
    result = {"proposal": None, "production_authorized": False}
    # On the same suite, a full pass fixes every baseline failure with no losses.
    winners = [row for row in runs[1:] if passes(row)]
    if not passes(runs[0]) and len(winners) == 1:
        winner = winners[0]
        result["proposal"] = {
            "strategy": winner["strategy"],
            "candidate_sha256": winner["candidate_sha256"],
            "lesson": LESSONS[winner["strategy"]],
            "guardrails": [
                "Confirm the target format's dimension requirements before changing rounding.",
                "Check odd and even input dimensions with and without scaling.",
                "Rerun the same upstream tests and invariants and reject any regression.",
            ],
        }
    return result


def main():
    if os.getenv("NODE_ENV") == "production" or os.getenv("NOX_DEPLOY_LEARNING") == "1":
        raise ValueError("development only")
    request = json.load(sys.stdin, object_pairs_hook=unique_fields)
    if not isinstance(request, dict) or request.keys() != {"runs"}:
        raise ValueError("expected only runs")
    print(json.dumps(propose(**request), sort_keys=True, separators=(",", ":"), ensure_ascii=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RecursionError) as error:
        sys.exit(f"repair_lesson: {error}")
