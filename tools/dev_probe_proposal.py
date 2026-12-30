"""Read-only FinQA probe proposals for the NOX development loop."""

import hashlib
import json
import os
import re
import sys
from collections import Counter


SCOPES = ("available_total", "none", "single", "pair", "dense_context", "dense")
ACTIONS = ("adaptive", "keep", "lead", "total", "lexical", "adjacent")


def policy_key(policy):
    encoded = json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_state(state):
    if not isinstance(state, dict):
        raise ValueError("expected state object")
    active = state.get("active")
    if (not isinstance(active, dict) or set(active) != set(SCOPES)
            or any(action not in ACTIONS for action in active.values())):
        raise ValueError("invalid active policy")
    denied = state.get("denied")
    if not isinstance(denied, list) or not all(
        isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key) for key in denied
    ):
        raise ValueError("expected denied policy hashes")
    blocked = state.get("blocked_actions", [])
    if not isinstance(blocked, list) or not all(
        isinstance(pair, list) and len(pair) == 2 and pair[0] in SCOPES and pair[1] in ACTIONS
        for pair in blocked
    ):
        raise ValueError("invalid blocked_actions")
    return active, set(denied), set(map(tuple, blocked))


def aggregate(history, active):
    if not isinstance(history, list):
        raise ValueError("expected history array")
    cases, fixes, losses = Counter(), Counter(), Counter()
    for index, row in enumerate(history):
        if not isinstance(row, dict) or row.keys() != {"scope", "arms", "hits"}:
            raise ValueError(f"invalid history[{index}] fields")
        scope, arms, hits = row["scope"], row["arms"], row["hits"]
        if (scope not in SCOPES or not isinstance(arms, list) or len(arms) != 3
                or not isinstance(hits, dict) or set(hits) != set(ACTIONS)
                or any(type(v) is not int or v not in (0, 1) for v in (*arms, *hits.values()))):
            raise ValueError(f"invalid history[{index}] scope or scores")
        # Historical arms may have run a different policy. Rebase every row.
        baseline = hits[active[scope]]
        cases[scope] += 1
        for action, hit in hits.items():
            if hit > baseline:
                fixes[scope, action] += 1
            elif hit < baseline:
                losses[scope, action] += 1
    return cases, fixes, losses


def propose(history, state):
    active, denied, blocked = validate_state(state)
    cases, fixes, losses = aggregate(history, active)
    alternatives = []
    eligible = []
    for scope, count in sorted(cases.items()):
        for action in ACTIONS:
            if action == active[scope]:
                continue
            fixed, lost = fixes[scope, action], losses[scope, action]
            reasons = []
            if count < 20:
                reasons.append("insufficient_cases")
            if fixed < 2:
                reasons.append("insufficient_fixes")
            if lost:
                reasons.append("regression")
            if policy_key({**active, scope: action}) in denied:
                reasons.append("denied_policy")
            if (scope, action) in blocked:
                reasons.append("blocked_action")
            if not reasons:
                eligible.append((fixed, count, scope, action))
            alternatives.append(dict(scope=scope, action=action, cases=count,
                                     fixed=fixed, lost=lost, reasons=reasons))

    if not eligible:
        return {"trial": None, "alternatives": alternatives}
    fixed, count, scope, action = max(eligible)
    trial = {"policy": {**active, scope: action}, "phase": "shadow", "scope": scope,
             "training_fixes": fixed, "training_cases": count}
    rejected = []
    for item in alternatives:
        if (item["scope"], item["action"]) == (scope, action):
            continue
        if not item["reasons"]:
            item["reasons"].append("lower_rank")
        rejected.append(item)
    return {"trial": trial, "alternatives": rejected}


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON field")
    return result


def main():
    if os.getenv("NODE_ENV") == "production" or os.getenv("NOX_DEPLOY_LEARNING") == "1":
        raise ValueError("development only")
    request = json.load(sys.stdin, object_pairs_hook=unique_fields)
    if not isinstance(request, dict) or request.keys() != {"history", "state"}:
        raise ValueError("expected history and state")
    print(json.dumps(propose(**request), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        sys.exit(f"dev_probe_proposal: {error}")
