"""Propose offline regression checks from centrally validated result rows."""

from collections.abc import Iterable, Mapping
from typing import Any


_OUTCOMES = {"first", "model_retry", "assisted_retry", "failed", "unverified"}
_SUCCESS = {"first", "model_retry"}
_CHECKS = {
    "scope_binding": (
        "Check that names resolve to the intended scope, including nested scopes "
        "and shadowed bindings."
    ),
    "value_shape": (
        "Check that repaired values preserve the expected type and structure, "
        "including empty and boundary values."
    ),
    "comment_rendering": (
        "Check that comments render with their intended text, placement, "
        "and formatting after a repair."
    ),
    "regression_feedback": (
        "Check that regression failures produce actionable feedback and that "
        "the same regression check passes after the repair."
    ),
}


def propose(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return tag-sorted hypotheses supported by successes in two or more repos.

    Cases, languages, and evidence are sorted and unique, drawn only from
    first/model_retry rows. Any failed row vetoes its known tags. Assisted and
    unverified rows provide no support. Duplicate case IDs and invalid outcomes
    raise ValueError even on otherwise ignored rows; other fields are assumed
    centrally validated. Inputs are never modified.
    """
    seen_cases: set[str] = set()
    vetoed: set[str] = set()
    supporting: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        case = row["case"]
        if case in seen_cases:
            raise ValueError(f"Duplicate case ID: {case!r}")
        seen_cases.add(case)
        outcome = row["outcome"]
        if outcome not in _OUTCOMES:
            raise ValueError(f"Invalid outcome: {outcome!r}")
        for tag in row["failure_tags"]:
            if tag not in _CHECKS:
                continue
            if outcome == "failed":
                vetoed.add(tag)
            elif outcome in _SUCCESS:
                supporting.setdefault(tag, []).append(row)

    proposals = []
    for tag in sorted(supporting):
        support = supporting[tag]
        if tag in vetoed or len({row["repo"].casefold() for row in support}) < 2:
            continue
        proposals.append({
            "tag": tag,
            "cases": sorted({row["case"] for row in support}),
            "languages": sorted({row["language"] for row in support}),
            "evidence": sorted({row["evidence"] for row in support}),
            "status": "proposed",
            "production_authorized": False,
            "check": _CHECKS[tag],
        })
    return proposals
