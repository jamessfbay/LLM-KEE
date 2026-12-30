"""Select an exploratory retrieval path from one development calibration batch."""

import hashlib
import json
import os
import sys


PRIORITY = ("anchor", "rrf", "hybrid", "structure")
HIT_KEYS = {"lexical", *PRIORITY}


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def select_path(rows):
    if not isinstance(rows, list) or len(rows) != 24:
        raise ValueError("expected exactly 24 calibration rows")

    seen = set()
    scored = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or row.keys() != {"id", "group", "scorable", "hits"}:
            raise ValueError(f"invalid rows[{index}] fields")
        if any(not isinstance(row[k], str) or not row[k].strip() for k in ("id", "group")):
            raise ValueError(f"invalid rows[{index}] id or group")
        if row["id"] in seen:
            raise ValueError(f"duplicate rows[{index}] id")
        seen.add(row["id"])
        if type(row["scorable"]) is not bool:
            raise ValueError(f"invalid rows[{index}] scorable")
        hits = row["hits"]
        if (not isinstance(hits, dict) or hits.keys() != HIT_KEYS
                or any(type(hit) is not int or hit not in (0, 1) for hit in hits.values())):
            raise ValueError(f"invalid rows[{index}] hits")
        if row["scorable"]:
            scored.append(hits)

    results = {}
    for arm in PRIORITY:
        fixed = sum(h[arm] > h["lexical"] for h in scored)
        lost = sum(h[arm] < h["lexical"] for h in scored)
        results[arm] = {"fixed": fixed, "lost": lost, "net": fixed - lost}

    # max keeps the first arm in priority order on an exact tie.
    candidate = max(PRIORITY, key=lambda arm: (results[arm]["net"], -results[arm]["lost"]))
    return {
        "candidate": candidate,
        "results": results,
        "calibration_sha256": hashlib.sha256(canonical(rows).encode("ascii")).hexdigest(),
    }


def main():
    if os.getenv("NODE_ENV") == "production" or os.getenv("NOX_DEPLOY_LEARNING") == "1":
        raise ValueError("development only")
    if len(sys.argv) != 1:
        raise ValueError("no arguments allowed")
    request = json.load(sys.stdin, object_pairs_hook=unique_fields)
    if not isinstance(request, dict) or request.keys() != {"rows"}:
        raise ValueError("expected only rows")
    print(canonical(select_path(request["rows"])))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RecursionError) as error:
        sys.exit(f"select_path: {error}")
