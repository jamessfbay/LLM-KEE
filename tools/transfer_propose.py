"""Suggest one retrieval challenger from earlier development scores only."""

import json
import os
import sys
from collections import Counter


ARMS = ("baseline", "lexical", "structure", "hybrid", "coverage")


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def validate(history, active, blocked):
    if active not in ARMS:
        raise ValueError("invalid active arm")
    if not isinstance(blocked, list) or any(arm not in ARMS for arm in blocked):
        raise ValueError("invalid blocked arms")
    if len(set(blocked)) != len(blocked):
        raise ValueError("duplicate blocked arm")
    if not isinstance(history, list):
        raise ValueError("expected history array")

    seen = set()
    for index, row in enumerate(history):
        if not isinstance(row, dict) or row.keys() != {"id", "group", "hits"}:
            raise ValueError(f"invalid history[{index}] fields")
        if any(not isinstance(row[k], str) or not row[k] for k in ("id", "group")):
            raise ValueError(f"invalid history[{index}] id or group")
        if row["id"] in seen:
            raise ValueError(f"duplicate history[{index}] id")
        seen.add(row["id"])
        hits = row["hits"]
        if (not isinstance(hits, dict) or hits.keys() != set(ARMS)
                or any(type(hit) is not int or hit not in (0, 1) for hit in hits.values())):
            raise ValueError(f"invalid history[{index}] hits")


def propose(history, active, blocked):
    validate(history, active, blocked)
    alternatives = []
    for arm in ARMS:
        fixes = losses = 0
        by_group = Counter()
        for row in history:
            hits = row["hits"]
            delta = hits[arm] - hits[active]
            fixes += delta > 0
            losses += delta < 0
            by_group[row["group"]] += delta

        net = fixes - losses
        gained = sum(delta > 0 for delta in by_group.values())
        regressed = sum(delta < 0 for delta in by_group.values())
        reasons = []
        if arm == active:
            reasons.append("active")
        if arm in blocked:
            reasons.append("blocked")
        if len(history) < 20:
            reasons.append("insufficient_history")
        if net < 2:
            reasons.append("insufficient_net_fixes")
        if gained < 2:
            reasons.append("insufficient_gain_groups")
        alternatives.append(dict(
            arm=arm, cases=len(history), fixes=fixes, losses=losses, net_fixes=net,
            gain_groups=gained, loss_groups=regressed, score=net + gained - regressed,
            reasons=reasons,
        ))

    # max retains the first arm in contract order on an exact tie.
    eligible = [item for item in alternatives if not item["reasons"]]
    winner = max(eligible, default=None, key=lambda item: (
        item["score"], -item["loss_groups"], -item["losses"],
    ))
    for item in eligible:
        if item is not winner:
            item["reasons"].append("lower_rank")
    return {"candidate": winner["arm"] if winner else None, "alternatives": alternatives}


def main():
    if os.getenv("NODE_ENV") == "production" or os.getenv("NOX_DEPLOY_LEARNING") == "1":
        raise ValueError("development only")
    request = json.load(sys.stdin, object_pairs_hook=unique_fields)
    if not isinstance(request, dict) or request.keys() != {"history", "active", "blocked"}:
        raise ValueError("expected history, active and blocked")
    print(json.dumps(propose(**request), sort_keys=True, separators=(",", ":"), ensure_ascii=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RecursionError) as error:
        sys.exit(f"transfer_propose: {error}")
