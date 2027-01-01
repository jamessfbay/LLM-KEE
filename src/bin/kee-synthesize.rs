//! Offline induction of a residual learning program. The only transferable
//! state is operator credit. No fitted tables, labels or feature IDs cross tasks.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::io;
const OPS: usize = 12;
const LIMIT: usize = 12;
type Credit = [i32; OPS];
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    train: Vec<(u32, i32)>,
    tune: Vec<(u32, i32)>,
    credit: Credit,
    queries: Vec<u32>,
}
#[derive(Serialize, Clone, Debug)]
struct Table {
    bits: Vec<usize>,
    steps: Vec<i32>,
}
#[derive(Serialize)]
struct Trial {
    from: usize,
    op: usize,
    table: Table,
    loss: i64,
    misses: [usize; 2],
    work: u64,
}
#[derive(Serialize)]
struct Output {
    trials: Vec<Trial>,
    selected: usize,
    credit: Credit,
    scores: Vec<i32>,
}
fn index(x: u32, bits: &[usize]) -> usize {
    bits.iter().fold(0, |k, b| 2 * k + ((x >> b) & 1) as usize)
}
fn update(table: &Table, x: u32, p: i32) -> i32 {
    (p + table.steps[index(x, &table.bits)]).clamp(0, 1000)
}
fn assess(rows: &[(u32, i32)], score: &[i32]) -> (i64, [usize; 2]) {
    let mut loss = 0;
    let mut misses = [0; 2];
    for (&(_, y), &p) in rows.iter().zip(score) {
        loss += i64::from(1000 * y - p).pow(2);
        if (p >= 500) != (y == 1) {
            misses[y as usize] += 1;
        }
    }
    (loss, misses)
}
// Each instruction learns its own joint partition from scratch. The objective
// may focus on false positives or false negatives from the preceding stage.
fn fit(rows: &[(u32, i32)], pred: &[i32], focus: usize, depth: usize) -> (Table, u64) {
    let mut bits = vec![];
    let mut leaves = vec![0; rows.len()];
    let mut steps = vec![];
    let mut work = 0;
    let residual: Vec<_> = rows
        .iter()
        .zip(pred)
        .map(|(&(_, y), &p)| {
            let wrong = (p >= 500) != (y == 1);
            let w = if wrong && focus == 1 + y as usize {
                3
            } else {
                1
            };
            (i64::from(w * (1000 * y - p)), i64::from(w))
        })
        .collect();
    for level in 0..depth {
        let mut best = None;
        for bit in 0..32 {
            if bits.contains(&bit) {
                continue;
            }
            let mut bins = [(0i64, 0i64); 64];
            for ((&(x, _), &leaf), &(r, w)) in rows.iter().zip(&leaves).zip(&residual) {
                let k: usize = 2 * leaf + ((x >> bit) & 1u32) as usize;
                bins[k].0 += r;
                bins[k].1 += w;
            }
            work += rows.len() as u64;
            let size = 2 << level;
            let gain: i64 = bins[..size].iter().map(|&(r, w)| r * r / (w + 8)).sum();
            if best.as_ref().is_none_or(|&(old, _)| gain > old) {
                best = Some((gain, bit));
                steps = bins[..size]
                    .iter()
                    .map(|&(r, w)| (r * 3 / (4 * (w + 8))) as i32)
                    .collect();
            }
        }
        let bit = best.unwrap().1;
        bits.push(bit);
        for (k, &(x, _)) in leaves.iter_mut().zip(rows) {
            *k = 2 * (*k) + ((x >> bit) & 1) as usize;
        }
    }
    (Table { bits, steps }, work)
}
fn synthesize(req: Input) -> Result<Output> {
    let Input {
        train,
        tune,
        mut credit,
        queries,
    } = req;
    for rows in [&train, &tune] {
        ensure!(
            (1..=300_000).contains(&rows.len()) && rows.iter().all(|&(_, y)| matches!(y, 0 | 1)),
            "bad split"
        );
    }
    ensure!(
        queries.len() <= 1_000_000 && credit.iter().all(|&v| (-8..=8).contains(&v)),
        "bad state"
    );
    let mut train_p = vec![500; train.len()];
    let mut tune_p = vec![500; tune.len()];
    let mut scores = vec![500; queries.len()];
    let (mut loss, mut misses) = assess(&tune, &tune_p);
    let mut trials = vec![];
    let mut selected = 0;
    let mut rejected = 0;
    let mut stalled: usize = 0;
    let mut levels: usize = 48;
    let mut seen = [false; OPS];
    for id in 1..=LIMIT {
        // Persistent mistakes unlock more complex conjunctions. Keep failed
        // instructions out of this prefix, but reconsider after a new prefix.
        let focus = 1 + usize::from(misses[1] > misses[0]);
        // Reserve one split for each remaining attempt and a maximum of
        // 48 splits across all fits, including every failed proposal.
        let available = levels - (LIMIT - id);
        let max_depth = (2 + rejected + stalled).min(4);
        let extra = stalled.min(2);
        let op = (0..OPS)
            .filter(|&a| !seen[a] && a % 4 < max_depth)
            .max_by_key(|&a| {
                let weight = if a / 4 == 0 {
                    2
                } else if a / 4 == focus {
                    1
                } else {
                    0
                };
                (credit[a] + weight, a % 4, OPS - a)
            })
            .unwrap();
        seen[op] = true;
        let depth = (1 + op % 4 + extra).min(available);
        levels -= depth;
        let (table, work) = fit(&train, &train_p, op / 4, depth);
        let test: Vec<_> = tune
            .iter()
            .zip(&tune_p)
            .map(|(&(x, _), &p)| update(&table, x, p))
            .collect();
        let (next, errors) = assess(&tune, &test);
        if next < loss {
            for (p, &(x, _)) in train_p.iter_mut().zip(&train) {
                *p = update(&table, x, *p);
            }
            for (p, &x) in scores.iter_mut().zip(&queries) {
                *p = update(&table, x, *p);
            }
            if errors.iter().sum::<usize>() >= misses.iter().sum::<usize>() {
                stalled += 1;
                credit[op] = (credit[op] - 1).max(-8);
            } else {
                stalled = 0;
                credit[op] = (credit[op] + 1).min(8);
            }
        } else {
            credit[op] = (credit[op] - 2).max(-8);
        }
        trials.push(Trial {
            from: selected,
            op,
            table,
            loss: next,
            misses: errors,
            work,
        });
        if next < loss {
            selected = id;
            (loss, misses) = (next, errors);
            tune_p = test;
            seen.fill(false);
            rejected = 0;
        } else {
            rejected += 1;
        }
    }
    Ok(Output {
        trials,
        selected,
        credit,
        scores,
    })
}
fn main() -> Result<()> {
    let req = serde_json::from_reader(io::stdin().lock())?;
    serde_json::to_writer(io::stdout().lock(), &synthesize(req)?)?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn example(queries: Vec<u32>) -> Input {
        let rows: Vec<_> = (0..200).map(|x| (x % 4, i32::from(x % 2 == 0))).collect();
        Input {
            train: rows.clone(),
            tune: rows,
            queries,
            credit: [0; OPS],
        }
    }
    #[test]
    fn query_blind_search() {
        let a = synthesize(example(vec![0, 1])).unwrap();
        let b = synthesize(example(vec![99])).unwrap();
        assert_eq!(
            serde_json::to_vec(&a.trials).unwrap(),
            serde_json::to_vec(&b.trials).unwrap()
        );
        assert!(a.scores[0] > a.scores[1]);
    }
    #[test]
    fn failure_expands_then_exhausts() {
        let mut r = example(vec![1]);
        for row in &mut r.tune {
            row.1 = 1 - row.1;
        }
        let a = synthesize(r).unwrap();
        assert_eq!(a.selected, 0);
        assert_eq!(a.trials[0].table.bits.len(), 2);
        assert!(a.trials.iter().any(|t| t.table.bits.len() == 4));
        assert_eq!(a.scores, [500]);
        assert_eq!(a.credit, [-2; OPS]);
    }
    #[test]
    fn reject_invalid_training() {
        let mut r = example(vec![]);
        r.train[0].1 = -1;
        assert!(synthesize(r).is_err());
    }
}
