# Stage contrast worker

`kee-stage-contrast` is an opt-in proposal generator for the hotel
experiment. The earlier search produced identical final programs in 11 of
12 comparisons. IDs 2 and 3 now vary residual conditioning, shrinkage and
rate together. The five slots per stage and the all-zero starting rule
stay compatible with `kee-stage-editor`. The original worker still handles
revision and is unchanged.

## Local use

Run from the LLM-KEE checkout with the pinned toolchain and cached Rust
dependencies. CTOLoopRust uses the release executable at the path below.

```sh
cargo build --locked --offline --release --bin kee-stage-contrast
target/release/kee-stage-contrast <<'JSON'
{
  "kind": "Generate",
  "rule": [3,0,1,3,2,4],
  "diagnosis": [
    [[0,0],[0,-1],[0,0],[0,0],[0,0],[0,0]],
    [[0,0],[0,0],[0,0],[-1,0],[0,0],[0,0]]
  ]
}
JSON
cargo test --locked --offline --bin kee-stage-contrast
```

Supply one JSON object on stdin, at most 16,384 bytes including whitespace.
Only the three fields shown are accepted, each exactly once. The rule has
six integer IDs from 0 through 4. Diagnosis contains two settled practice
windows, each with six pairs of signed 64-bit integer gains in stage order.
Malformed or oversized input exits nonzero with an error on stderr and
empty stdout. The worker reads no datasets, scores or model files.

## Output

Stdout is a JSON array of six programs. Program `i` contains six
`[mode, shrinkage, rate]` triples. Only stage `i` changes from `[0,1,2]`.
For the example above the six changed triples, in order, are
`[[1,0,1],[0,1,1],[0,1,1],[2,0,3],[2,2,3],[2,1,2]]`.

A stage fails if any of its four gains is negative. Zero passes.
On failure use `R = 1` and `A = 1`, otherwise use `R = 3` and `A = 2`.
Set `B = 3 - A`. At stage zero modes 1 and 2 are equivalent, so always
emit `A = B = 1` there.

| ID | Changed triple | Role |
|---:|---|---|
| 0 | `[0,1,R]` | Legacy incumbent |
| 1 | `[0,1,4-R]` | Legacy opposite rate |
| 2 | `[A,2,R]` | Conditional fit with higher shrinkage ID |
| 3 | `[B,0,4-R]` | Opposite rate with lower shrinkage ID |
| 4 | `[A,1,2]` | Conditional fit at base shrinkage and rate |

For any fixed diagnosis, evaluating all five IDs across six stages yields
30 distinct programs. Selection can still converge on the same final
program. Check selected programs, practice scores and queue assignments
separately before drawing conclusions about behavior.

With the sibling NOX checkout present, compare a synthetic request against
its independent reference from the LLM-KEE root.

```sh
python3 -IB - <<'PY'
import json, runpy, subprocess
generate = runpy.run_path("../NOX/tools/operations/stage_contrast_review.py")["generate"]
rule = [3, 0, 1, 3, 2, 4]
diagnosis = [[[0, 0] for _ in range(6)] for _ in range(2)]
diagnosis[0][1][1] = diagnosis[1][3][0] = -1
job = dict(kind="Generate", rule=rule, diagnosis=diagnosis)
out = subprocess.check_output(["target/release/kee-stage-contrast"], input=json.dumps(job).encode())
assert json.loads(out) == generate(rule, diagnosis)
PY
```
