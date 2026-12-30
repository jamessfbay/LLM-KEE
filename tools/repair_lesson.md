# Remotion repair lessons (development only)

Run `python3 -I tools/repair_lesson.py` with Python 3.11+ (stdlib only).
Send one JSON object `{"runs":[...]}` on stdin. Supply exactly three rows in
order: `unchanged`, `scaled_even`, `always_even`. Each row has only:

- `strategy`: the corresponding name.
- `candidate_sha256`: distinct lowercase SHA-256 hex digest of the candidate.
- `checks_sha256`: identical lowercase SHA-256 hex digest of the ordered suite.
- `upstream`: exactly 13 booleans, true for pass.
- `invariants`: a nonempty boolean array of equal length across runs.

The caller must verify the pinned checkout, run the same checks in the same
order and supply the digests. Hash raw file bytes for files; for JSON hash
`json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()`.
This tool validates evidence consistency, not provenance. It never executes
dataset code, applies patches, or writes state.

If unchanged fails any check and exactly one alternative passes every check,
stdout is one JSON object with `production_authorized: false` and a `proposal`
containing the winning `strategy`, `candidate_sha256`, diagnostic `lesson`
(string), and `guardrails` (string array). Otherwise stdout is
`{"production_authorized":false,"proposal":null}`. A tie never breaks by order.

Invalid input (including duplicate keys), `NODE_ENV=production`, or
`NOX_DEPLOY_LEARNING=1` exits nonzero with stderr only.
Test: `python3 -B tests/test_repair_lesson.py -v`.
