# Development retrieval proposals

Run `python3 -I tools/transfer_propose.py` (Python 3.11+, standard library).
Supply one JSON object on stdin, using only earlier scored FinQA or SWE rows.
Keep acceptance rows separate. The tool never promotes an arm or writes state.

```json
{"active":"baseline","blocked":[],"history":[{"id":"x","group":"g","hits":{"baseline":0,"lexical":1,"structure":0,"hybrid":1,"coverage":0}}]}
```

IDs and groups are opaque nonempty strings. IDs must be unique across history.
Each row needs exactly the five integer hits shown (0 or 1). Active and blocked
names must be valid arms; blocked names must be unique.

Stdout is one JSON object with `candidate` (arm or null) and `alternatives` in
baseline, lexical, structure, hybrid, coverage order. Each entry has `arm`,
`cases`, `fixes`, `losses`, `net_fixes`, `gain_groups`, `loss_groups`, `score`,
and `reasons` (empty for the winner, `lower_rank` for eligible runners-up).

A fix beats active on a row; a loss does the reverse. A group counts once
according to the sign of its fixes minus losses. Only inactive, unblocked arms
with at least 20 rows, 2 net fixes and 2 net-positive groups qualify. The
one-row example returns null. Rank by highest `net_fixes + gain_groups - loss_groups`,
then fewer losing groups, fewer losses, then arm order.

Invalid input (including duplicate JSON keys), `NODE_ENV=production` or
`NOX_DEPLOY_LEARNING=1` exits nonzero with a diagnostic on stderr and no stdout.

Test: `python3 -B tests/test_transfer_propose.py -v`.
