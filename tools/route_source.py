"""Produce offline retrieval routes; never activate or promote a route.

Buckets are supplied by the caller: symbol for a code-like function/identifier,
location for an explicit .go path, and general otherwise. Losses are relative
to hybrid (whose baseline loss is zero). Exact ties use hybrid, semantic, graph.
"""

import json
import sys


ARMS = ("hybrid", "semantic", "graph")
DEFAULTS = {"location": "hybrid", "symbol": "semantic", "general": "graph"}


def fields(value, expected, label):
    if not isinstance(value, dict) or value.keys() != set(expected):
        raise ValueError(f"invalid {label} fields")


def count(value, label, maximum=None):
    if type(value) is not int or value < 0 or (maximum is not None and value > maximum):
        raise ValueError(f"invalid {label} count")


def route_source(request):
    """Validate aligned target/recall rows and return deterministic proposals."""
    fields(request, ("targets", "recalls"), "request")
    targets, recalls = request["targets"], request["recalls"]
    if not isinstance(targets, list) or not isinstance(recalls, list):
        raise ValueError("targets and recalls must be arrays")
    if len(targets) != len(recalls):
        raise ValueError("targets and recalls must be aligned")

    routes = []
    seen = set()
    for target, recall in zip(targets, recalls):
        fields(target, ("id", "bucket"), "target")
        fields(recall, ("id", "support", "repos", "hits", "losses"), "recall")
        identifier = target["id"]
        if not isinstance(identifier, str) or not identifier.strip() or identifier in seen:
            raise ValueError("target ids must be nonempty unique strings")
        seen.add(identifier)
        if not isinstance(recall["id"], str) or recall["id"] != identifier:
            raise ValueError("recall ids must match target ids in order")
        bucket = target["bucket"]
        if not isinstance(bucket, str) or bucket not in DEFAULTS:
            raise ValueError("bucket must be symbol, location, or general")
        support, repos = recall["support"], recall["repos"]
        count(support, "support")
        count(repos, "repos", support)
        hits, losses = recall["hits"], recall["losses"]
        fields(hits, ARMS, "hits")
        fields(losses, ("semantic", "graph"), "losses")
        for name, value in hits.items():
            count(value, f"hits.{name}", support)
        for name, value in losses.items():
            count(value, f"losses.{name}", support)

        if support >= 5 and repos >= 3:
            arm = max(ARMS, key=lambda name: (hits[name], -losses.get(name, 0)))
            reason = (f"recall: support={support}, repos={repos}; most hits, "
                      "then fewest losses; tie order=hybrid,semantic,graph")
        else:
            arm = DEFAULTS[bucket]
            reason = (f"default: bucket={bucket}; support={support}, repos={repos}; "
                      "recall requires support>=5 and repos>=3")
        routes.append({"id": identifier, "arm": arm, "reason": reason})
    return {"routes": routes}


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def main():
    if len(sys.argv) != 1:
        raise ValueError("no arguments allowed")
    request = json.load(sys.stdin, object_pairs_hook=unique_fields,
                        parse_constant=reject_constant)
    print(json.dumps(route_source(request), sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RecursionError) as error:
        sys.exit(f"route_source: {error}")
