# kee-queue-guard

This local Rust worker projects parent scores onto the child's top-decile
queue independently for each group. It requires no labels.

## Run offline

From the checkout with the pinned Rust toolchain and cached dependencies, run

```sh
cargo build --locked --offline --release --bin kee-queue-guard
target/release/kee-queue-guard <<'JSON'
{"parent":[90,40,30,20,10,0,0,0,0,0],"child":[1,8,8,0,0,0,0,0,0,0],"groups":[3,3,3,3,3,3,3,3,3,3]}
JSON
```

The output is `[89,90,90,20,10,0,0,0,0,0]`. The second and third bookings
each receive half of the group's single slot.

## Input and output

Send one JSON object on stdin and close the stream. The worker accepts up to
12,000,000 bytes including whitespace and 10 to 100,000 bookings. All three
arrays must have one entry per booking in the same order.

| Required field | Accepted values |
| --- | --- |
| `parent` | Integer scores from 0 through 100000 |
| `child` | Integer scores from 0 through 100000 |
| `groups` | Nondecreasing integer IDs from 0 through 4294967295, with at least 10 bookings per distinct ID |

Group IDs may have gaps. Missing, duplicate or extra fields, fractional
numbers, positional arrays, trailing JSON and other invalid inputs cause
a nonzero exit with a diagnostic on stderr and empty stdout. On success,
stdout contains one JSON array of integer scores in the original row order.

## Projection and fractional capacity

For each group of size `n`, let `k = floor(n / 10)`. The parent and child
cutoffs `ca` and `cb` are their respective kth largest scores, counting ties
with multiplicity. Compare every row with its own source's cutoff. If all
rows agree on being above, equal to or below the cutoff, keep the entire
parent group unchanged. Otherwise set `p = clamp(ca, 1, 99999)`.

| Child score | Projected score |
| --- | --- |
| Above `cb` | `max(parent, p + 1)` |
| Equal to `cb` | `p` |
| Below `cb` | `min(parent, p - 1)` |

Clamping leaves room on both sides. If the child has `g` rows above the
cutoff and `e` tied at it, then `g < k <= g + e`. The projection preserves
the same rows in all three sets, so the projected cutoff in a changed group
is `p`. Each higher row gets one slot, each tied row gets `(k - g) / e`,
and each lower row gets zero. These shares sum to exactly `k`. Consumers
must split ties fractionally to reproduce the queue. Using the output as
the next parent with the same child and groups returns identical scores.

## Interpretation

These integers encode a ranking decision. Projection can change score gaps,
create ties and retain parent ordering within a queue tier. It provides no
guarantee of the child's full ordering or of comparability across groups.
Dividing by 100000 does not yield a calibrated event probability. Use
separately validated probabilities for risk estimates or expected costs.

Run the worker tests with `cargo test --locked --offline --bin kee-queue-guard`.
