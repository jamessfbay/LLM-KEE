"""Learn a bounded search schedule from earlier, fully observed routing trials.

Only the search program changes. No tool, IO, permission or release primitives
are in this grammar. Each trial is a list of binary rewards for every option.
"""
from collections import Counter, defaultdict
from itertools import combinations

BUDGET = 6


def _key(row, fields):
    return tuple(row["context"][field] for field in fields)


def predict(training, queries, rule):
    """Shrink each contextual estimate towards the global option performance."""
    fields, horizon, strength = rule
    rows = training[-horizon:] if horizon else training
    size = len(rows[0]["rewards"])
    total = Counter()
    count = Counter()
    hits = defaultdict(Counter)
    for row in rows:
        key = _key(row, fields)
        count[key] += 1
        for i, value in enumerate(row["rewards"]):
            if value:
                hits[key][i] += 1
                total[i] += 1
    result = []
    for query in queries:
        key = _key(query, fields)
        # Denominator is constant across options. Back off for unseen contexts.
        weight = strength if count[key] else 1
        result.append(max(range(size), key=lambda i:
                          hits[key][i] * len(rows) + weight * total[i]))
    return result


def _score(rows, rule, days=28):
    predictions = predict(rows[:-days], [dict(context=r["context"]) for r in rows[-days:]], rule)
    return sum(r["rewards"][i] for r, i in zip(rows[-days:], predictions, strict=True))


def revise(program, failures):
    """Remember adverse transfers within this lineage, including reordered pairs."""
    def signature(rule):
        return tuple(sorted(rule[0])), rule[1], rule[2]

    veto = {signature(entry["rule"]) for entry in failures if entry["losses"]}
    used = set()
    output = []
    for rule in program:
        fields, horizon, weight = rule
        # Mutate the shrinkage first, then the horizon. Never expand authority.
        for h in dict.fromkeys((horizon, 0, 28, 84)):
            for w in dict.fromkeys((weight, 3, 6, 0)):
                trial = (fields, h, w)
                key = signature(trial)
                if key not in veto and key not in used:
                    used.add(key)
                    output.append(trial)
                    break
            else:
                continue
            break
        else:
            raise ValueError("search grammar exhausted")
    return output


def propose(history, parent=None, failures=()):
    """Learn operator credit on three inner folds, never on the scoring panel."""
    if len(history) < 168:
        raise ValueError("need at least 168 settled observations")
    fields = sorted(history[0]["context"])
    if not 2 <= len(fields) <= 8:
        raise ValueError("expected two to eight contextual features")
    # Both optimizers receive the same earlier single-operator probes. The
    # final 28 cases are reserved for their equal-budget inner search.
    probes = [((), 0, 0)] + [((field,), 0, 0) for field in fields]
    probes.extend([((), 28, 0), ((), 84, 0)])
    folds = [history[:-end] for end in (84, 56, 28)]
    scores = [tuple(_score(rows, rule) for rows in folds) for rule in probes]
    credit = [sum((i + 1) * (s - base) for i, (s, base) in enumerate(zip(series, scores[0])))
              for series in scores]
    ranked = sorted(range(len(fields)), key=lambda i: -credit[i+1])
    horizons = (0, 28, 84)
    recent = sorted(horizons, key=lambda n: -credit[{0: 0, 28: -2, 84: -1}[n]])
    # Compose the operators supported on recent folds, not an executable prompt.
    ordered = [fields[i] for i in ranked]
    pairs = list(combinations(ordered, 2))
    rules = [((ordered[0],), recent[0], 0), ((ordered[1],), recent[0], 0),
             (pairs[0], recent[0], 3), (pairs[-1], recent[0], 6),
             ((ordered[0],), recent[1], 3), (pairs[0], recent[1], 0)]
    baseline = [((), 0, 0)] + [((field,), 0, 0) for field in fields]
    baseline.extend([((), 28, 0), ((), 84, 0), (tuple(fields[:2]), 0, 3)])
    base = parent if parent is not None else baseline[:BUDGET]
    return dict(parent=base, candidate=revise(rules, failures), operator_credit=credit, features=fields,
                prior_reviews=[item["receipt"] for item in failures],
                folds=scores, budget=BUDGET, production_authorized=False)


def search(history, queries, program):
    """Return the chosen rule and blinded predictions, never the held-out scores."""
    if len(program) != BUDGET or len({(tuple(f), h, s) for f, h, s in program}) != BUDGET:
        raise ValueError("invalid search budget")
    if any(set(q) != {"context"} for q in queries):
        raise ValueError("only label-free contexts are allowed")
    scores = [_score(history, rule) for rule in program]
    winner = program[scores.index(max(scores))]
    return dict(rule=winner, scores=scores, choices=predict(history, queries, winner))
