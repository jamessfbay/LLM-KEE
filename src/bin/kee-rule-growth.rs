//! Bounded induction of edit predicates and their per-predicate learning rates.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
    io::{self, Read},
};
type Program = [[u8; 3]; 6];
type Gain = [i64; 2];
type Loss = [[Gain; 6]; 2];
type Terms = BTreeSet<String>;

#[derive(Deserialize, PartialEq, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Static,
    Learn,
    Meta,
    Recover,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Context {
    parent: Program,
    losses: Loss,
    seeds: [Program; 6],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    context: Context,
    first: [Gain; 6],
    second: [Option<Gain>; 6],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    mode: Mode,
    current: Context,
    history: Vec<Frame>,
}

#[derive(Default, Serialize)]
struct Policy {
    #[serde(skip)]
    hold: bool,
    weights: BTreeMap<String, i32>,
    rates: BTreeMap<String, i32>,
}

fn key(mut p: Program) -> Program {
    if p[0][0] == 2 {
        p[0][0] = 1;
    }
    p
}

fn check(c: &Context) -> Result<()> {
    let mut seen = BTreeSet::new();
    for p in std::iter::once(&c.parent).chain(&c.seeds) {
        ensure!(
            p.iter()
                .all(|&[a, b, r]| a < 3 && b < 3 && (1..=3).contains(&r)),
            "invalid program"
        );
        ensure!(seen.insert(key(*p)), "duplicate program");
    }
    Ok(())
}

// Each rewrite instantiates clauses such as "set rate=1 where error rose".
// Conjunctions can transfer to another position when the diagnosis changes.
fn terms(c: &Context, edit: Program) -> Terms {
    let mut out = Terms::new();
    let base = key(c.parent);
    for (i, row) in key(edit).iter().enumerate() {
        for (axis, &value) in row.iter().enumerate() {
            if value == base[i][axis] {
                continue;
            }
            let op = format!("{axis}={value}");
            out.insert(op.clone());
            out.insert(format!("{op}@{i}"));
            for k in 0..2 {
                let count = c.losses.iter().filter(|fold| fold[i][k] > 0).count();
                out.insert(format!("{op}/{k}:{count}"));
            }
        }
    }
    out
}

fn gradient(features: &[Terms; 6], gains: [Option<Gain>; 6]) -> BTreeMap<String, i32> {
    let mut result = BTreeMap::new();
    for (row, gain) in features.iter().zip(gains) {
        let Some(a) = gain else { continue };
        let mut rank = 0;
        for b in gains.iter().flatten() {
            for k in 0..2 {
                rank += a[k].cmp(&b[k]) as i32;
            }
        }
        for name in row {
            *result.entry(name.clone()).or_default() += rank;
        }
    }
    result
}

impl Policy {
    fn proposals(&self, c: &Context) -> Result<[Program; 6]> {
        check(c)?;
        if self.hold || self.weights.is_empty() {
            return Ok(c.seeds);
        }
        let mut edits = c.seeds;
        let mut seen: BTreeSet<_> = edits[..4].iter().copied().map(key).collect();
        seen.insert(key(c.parent));
        let mut pool = vec![];
        for (i, row) in c.parent.iter().enumerate() {
            for (j, &old) in row.iter().enumerate() {
                for offset in 1..=2 {
                    let low = u8::from(j == 2);
                    let v = low + (old - low + offset) % 3;
                    if (i, j, v) == (0, 0, 2) {
                        continue;
                    }
                    let mut p = c.parent;
                    p[i][j] = v;
                    if key(p) == key(c.parent) {
                        continue;
                    }
                    let score = terms(c, p)
                        .iter()
                        .map(|t| self.weights.get(t).copied().unwrap_or(0))
                        .sum::<i32>();
                    pool.push((Reverse(score), Reverse(i), j, v, p));
                }
            }
        }
        pool.sort();
        let &(_, Reverse(i), j, _, one) = pool.iter().find(|x| !seen.contains(&key(x.4))).unwrap();
        edits[4] = one;
        let mut combinations = vec![];
        for &(Reverse(score), Reverse(k), a, v, _) in &pool {
            if k == i || a == j {
                continue;
            }
            let mut two = one;
            two[k][a] = v;
            if !seen.contains(&key(two)) {
                combinations.push((Reverse(score), Reverse(k), a, v, two));
            }
        }
        edits[5] = combinations.into_iter().min().unwrap().4;
        Ok(edits)
    }

    fn observe(&mut self, mode: Mode, f: &Frame) -> Result<Program> {
        let edits = self.proposals(&f.context)?;
        let mut ids = [0, 1, 2, 3, 4, 5];
        ids.sort_by_key(|&i| (Reverse(f.first[i][1]), Reverse(f.first[i][0]), i));
        ensure!(
            ids.iter()
                .enumerate()
                .all(|(j, &i)| f.second[i].is_some() == (j < 3)),
            "wrong shortlist"
        );
        let features = edits.map(|p| terms(&f.context, p));
        let early = gradient(&features, f.first.map(Some));
        let late = gradient(&features, f.second);
        for (name, x) in early {
            let y = late.get(&name).copied().unwrap_or(0);
            let rate = self.rates.entry(name.clone()).or_insert(2);
            if matches!(mode, Mode::Meta | Mode::Recover) {
                *rate = (*rate + (x * y).signum()).clamp(1, 4);
            }
            let w = self.weights.entry(name).or_default();
            if mode != Mode::Static {
                *w += *rate * (x + y);
            }
        }
        let mut best = None;
        for (i, r) in f.second.iter().enumerate() {
            if let Some(b) = r {
                let gain: [i128; 2] =
                    std::array::from_fn(|k| i128::from(b[k]) + i128::from(f.first[i][k]));
                if gain.iter().all(|&x| x > 0) {
                    best = best.max(Some((gain, Reverse(i))));
                }
            }
        }
        // An unsuccessful practice round opens both exploratory slots once.
        self.hold = mode == Mode::Recover && best.is_some();
        Ok(best.map_or(f.context.parent, |(_, Reverse(i))| edits[i]))
    }
}

fn run(req: Request) -> Result<serde_json::Value> {
    ensure!(req.history.len() <= 2, "history bound");
    let mut policy = Policy::default();
    for (i, f) in req.history.iter().enumerate() {
        let next = req.history.get(i + 1).map_or(&req.current, |r| &r.context);
        ensure!(
            policy.observe(req.mode, f)? == next.parent,
            "broken parent chain"
        );
    }
    let edits = policy.proposals(&req.current)?;
    Ok(serde_json::json!({"policy":policy,"edits":edits}))
}

fn main() -> Result<()> {
    let mut bytes = Vec::new();
    io::stdin().take(32769).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 32768, "request too large");
    serde_json::to_writer(io::stdout(), &run(serde_json::from_slice(&bytes)?)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(win: bool) -> Frame {
        let parent = [[0, 1, 2]; 6];
        let seeds = std::array::from_fn(|i| {
            let mut p = parent;
            p[i][0] = 1;
            p
        });
        let context = Context {
            parent,
            seeds,
            losses: [[[0; 2]; 6]; 2],
        };
        let mut first = [[0; 2]; 6];
        first[0] = [i64::from(win); 2];
        Frame {
            context,
            first,
            second: [Some([0; 2]), Some([0; 2]), Some([0; 2]), None, None, None],
        }
    }

    #[test]
    fn only_explore_after_a_stall() {
        for success in [true, false] {
            let f = frame(success);
            let mut p = Policy::default();
            let winner = p.observe(Mode::Recover, &f).unwrap();
            let mut next = frame(false).context;
            if success {
                next.parent = winner;
                for s in &mut next.seeds {
                    s[0][1] = 2;
                }
            }
            let output = p.proposals(&next).unwrap();
            assert_eq!(output == next.seeds, success);
            assert_eq!(output[..4], next.seeds[..4]);
        }
    }

    #[test]
    fn absent_results_never_vote() {
        let mut feats: [Terms; 6] = Default::default();
        feats[0].insert("a".into());
        feats[1].insert("b".into());
        let v = gradient(
            &feats,
            [None, Some([i64::MIN, i64::MAX]), None, None, None, None],
        );
        assert!(!v.contains_key("a"));
        assert_eq!(v["b"], 0);
    }
}
