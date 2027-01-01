//! Development-only factorial experiment based on frozen kee-branch.
//! Width is assigned independently of veto history. Both schedules reuse
//! residual statistics and keep the original validation summation order.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    io::{self, Read},
};

const WIDTH: usize = 12;
type Features = [String; WIDTH];
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    cohort: u32,
    x: Features,
    y: u8,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    train: Vec<Row>,
    queries: Vec<Features>,
    parent: Vec<usize>,
    rejected: Vec<Vec<usize>>,
}

struct Matrix {
    x: Vec<[usize; WIDTH]>,
    levels: [usize; WIDTH],
    y: Vec<f64>,
}
impl Matrix {
    fn new(req: &Request) -> Self {
        let mut maps: [HashMap<&str, usize>; WIDTH] = Default::default();
        let x = req
            .train
            .iter()
            .map(|r| &r.x)
            .chain(&req.queries)
            .map(|row| {
                std::array::from_fn(|d| {
                    let next = maps[d].len();
                    *maps[d].entry(&row[d]).or_insert(next)
                })
            })
            .collect();
        Self {
            x,
            levels: maps.map(|m| m.len()),
            y: req.train.iter().map(|r| f64::from(r.y)).collect(),
        }
    }
}

#[derive(Clone)]
struct Fold<'a> {
    data: &'a Matrix,
    first: usize,
    cut: usize,
    end: usize,
    base: f64,
    estimate: Vec<f64>,
}
impl<'a> Fold<'a> {
    fn new(data: &'a Matrix, first: usize, cut: usize, end: usize) -> Self {
        let base = (1. + data.y[first..cut].iter().sum::<f64>()) / (2. + (cut - first) as f64);
        let mut m = Self {
            data,
            first,
            cut,
            end,
            base,
            estimate: vec![base; end],
        };
        m.apply(0);
        m
    }
    fn counts(&self, dim: usize, initial: bool) -> Vec<(f64, u32)> {
        let mut bins = vec![(0., 0); self.data.levels[dim]];
        for i in self.first..self.cut {
            let b = &mut bins[self.data.x[i][dim]];
            b.0 += self.data.y[i] - if initial { 0. } else { self.estimate[i] };
            b.1 += 1;
        }
        bins
    }
    fn apply(&mut self, op: usize) {
        let dim = op.saturating_sub(1) % WIDTH;
        let bins = self.counts(dim, op == 0);
        for i in self.first..self.end {
            let bin = bins[self.data.x[i][dim]];
            self.estimate[i] = update(self.estimate[i], bin, op);
        }
    }
    fn loss(&self) -> f64 {
        (self.cut..self.end)
            .map(|i| (self.estimate[i] - self.data.y[i]).powi(2))
            .sum()
    }
    fn assess(&self, op: usize, bins: &[(f64, u32)]) -> f64 {
        let d = (op - 1) % WIDTH;
        (self.cut..self.end)
            .map(|i| {
                let p = update(self.estimate[i], bins[self.data.x[i][d]], op);
                (p - self.data.y[i]).powi(2)
            })
            .sum()
    }
}
fn update(old: f64, (sum, n): (f64, u32), op: usize) -> f64 {
    if n == 0 {
        return old;
    }
    if op == 0 {
        return (sum + 50. * old) / (f64::from(n) + 50.);
    }
    let (rate, strength) = if op <= WIDTH { (0.5, 20.) } else { (0.9, 100.) };
    (old + rate * sum / (f64::from(n) + strength)).clamp(0., 1.)
}

fn rank(
    folds: &[Fold<'_>],
    ops: &[usize],
    prefix: &[usize],
    log: &mut Vec<Value>,
) -> Vec<(usize, f64)> {
    let mut scores = Vec::new();
    let mut cells = [const { None }; WIDTH];
    for &op in ops {
        let dim = (op - 1) % WIDTH;
        let stats = cells[dim].get_or_insert_with(|| {
            folds
                .iter()
                .map(|m| m.counts(dim, false))
                .collect::<Vec<_>>()
        });
        let losses: Vec<_> = folds
            .iter()
            .zip(stats)
            .map(|(m, bins)| m.assess(op, bins))
            .collect();
        log.push(json!({"prefix":prefix,"op":op,"loss":losses}));
        scores.push((op, losses.iter().sum::<f64>()));
    }
    scores.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    scores
}

fn advance(folds: &mut [Fold<'_>], op: usize) {
    for m in folds {
        m.apply(op);
    }
}

fn run(req: Request, width: usize) -> Result<Value> {
    let n = req.train.len();
    ensure!(
        (12..=100_000).contains(&n) && (1..=100_000).contains(&req.queries.len()),
        "size"
    );
    ensure!(
        req.parent == [0]
            && req.rejected.len() <= 2
            && req.rejected.iter().all(|r| (2..=7).contains(&r.len())
                && r[0] == 0
                && r[1..].iter().all(|i| (1..=24).contains(i))),
        "history"
    );
    ensure!(
        req.train.iter().all(|r| r.y <= 1)
            && req.train.windows(2).all(|p| p[0].cohort <= p[1].cohort),
        "row"
    );
    let first = n - n * 20 / 21;
    let mut groups: Vec<_> = req.train[first..].iter().map(|r| r.cohort).collect();
    groups.dedup();
    ensure!(
        groups.len() == 8 && groups.windows(2).all(|g| g[1] - g[0] == 1),
        "cohorts"
    );
    let data = Matrix::new(&req);
    let mut folds: Vec<_> = groups[5..]
        .iter()
        .map(|g| {
            Fold::new(
                &data,
                first,
                req.train.partition_point(|r| r.cohort < *g),
                req.train.partition_point(|r| r.cohort <= *g),
            )
        })
        .collect();
    let initial = folds.iter().map(Fold::loss).sum::<f64>();
    let cases = n - folds[0].cut;
    let mut current = initial;
    let mut program = vec![0];
    let mut trace = Vec::new();
    let mut search = Vec::new();
    ensure!((1..=4).contains(&width), "invalid width");
    let all: Vec<usize> = (1..=24).collect();
    for _ in 0..3 {
        let ops: Vec<_> = all
            .iter()
            .copied()
            .filter(|&op| program.len() > 1 || !req.rejected.iter().any(|r| r[1] == op))
            .collect();
        let starts = rank(&folds, &ops, &program, &mut search);
        let strength = ranked_ops(&starts);
        let mut used = [false; WIDTH];
        let mut choices = vec![];
        for &(op, cost) in &starts {
            let dim = (op - 1) % WIDTH;
            if cost + 1e-10 < current && !used[dim] {
                choices.push((op, cost));
                used[dim] = true;
                if choices.len() == width {
                    break;
                }
            }
        }
        if choices.is_empty() {
            break;
        }
        let count = 24 / choices.len();
        let mut best = (current, Vec::new());
        for (op, loss) in choices {
            let mut trial = folds.clone();
            advance(&mut trial, op);
            let mut prefix = program.clone();
            prefix.push(op);
            let mut path = vec![(op, loss)];
            let (next, cost) = rank(&trial, &strength[..count], &prefix, &mut search)[0];
            if cost + 1e-10 < loss {
                path.push((next, cost));
            }
            let objective = path.last().unwrap().1;
            if objective < best.0 {
                best = (objective, path);
            }
        }
        let terminal = best.1.len() < 2;
        for (op, loss) in best.1 {
            advance(&mut folds, op);
            program.push(op);
            trace.push(loss);
            current = loss;
        }
        if terminal {
            break;
        }
    }
    ensure!(search.len() <= 144, "search limit");
    let full = Fold::new(&data, 0, n, data.x.len());
    let mut small = Fold::new(&data, first, n, data.x.len());
    let matched = small.estimate[n..].to_vec();
    for &op in &program[1..] {
        small.apply(op);
    }
    // Diagnostic only. Never replace original predictions in the acceptance gate.
    let recent = req.train.partition_point(|r| r.cohort < groups[6]);
    let q = (1. + data.y[recent..].iter().sum::<f64>()) / ((n - recent) as f64 + 2.);
    let calibrated: Vec<_> = small.estimate[n..]
        .iter()
        .map(|p| 0.75 * p + 0.25 * q)
        .collect();
    Ok(
        json!({"diagnostic":calibrated,"initial":initial,"width":width,"search":search,"reply":{"prior":vec![full.base;req.queries.len()],
        "parent":full.estimate[n..],"matched":matched,"proposed":small.estimate[n..],
        "candidate":program,"budget":n-first,"validation_cases":cases,"trace":trace,
        "validation_gain":(initial-current)/cases as f64,"production_authorized":false}}),
    )
}

// Keep the best schedule per feature before trying alternate schedules.
fn ranked_ops(starts: &[(usize, f64)]) -> Vec<usize> {
    let mut seen = [false; WIDTH];
    let mut order = vec![];
    for &(op, _) in starts {
        let d = (op - 1) % WIDTH;
        if !seen[d] {
            order.push(op);
            seen[d] = true;
        }
    }
    for op in 1..=24 {
        if !order.contains(&op) {
            order.push(op);
        }
    }
    order
}
fn main() -> Result<()> {
    let width = std::env::args()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("width required"))?
        .parse()?;
    let mut raw = Vec::new();
    io::stdin().take(12_000_001).read_to_end(&mut raw)?;
    ensure!(raw.len() <= 12_000_000, "oversize");
    let out = run(serde_json::from_slice(&raw)?, width)?;
    serde_json::to_writer(io::stdout().lock(), &out)?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> Request {
        let train = (0..800)
            .map(|i| {
                let mut x = Features::default();
                x[1] = (i % 2).to_string();
                x[2] = (i % 5).to_string();
                Row {
                    cohort: i / 100,
                    x,
                    y: (i % 2) as u8,
                }
            })
            .collect();
        Request {
            train,
            queries: vec![Features::default()],
            parent: vec![0],
            rejected: vec![],
        }
    }
    #[test]
    fn veto_and_budget() -> Result<()> {
        let a = run(fixture(), 2)?;
        let mut req = fixture();
        req.rejected
            .push(serde_json::from_value(a["reply"]["candidate"].clone())?);
        let b = run(req, 2)?;
        assert_eq!(b["width"], 2);
        assert_ne!(a["reply"]["candidate"][1], b["reply"]["candidate"][1]);
        assert!(b["search"].as_array().unwrap().len() <= 144);
        Ok(())
    }
    #[test]
    fn malformed_history() {
        let mut req = fixture();
        req.rejected.push(vec![0, 25]);
        assert!(run(req, 2).is_err());
    }

    #[test]
    fn orthogonal_width() -> Result<()> {
        for w in [0, 5] {
            assert!(run(fixture(), w).is_err());
        }
        for w in 1..=4 {
            let r = run(fixture(), w)?;
            assert_eq!(r["width"], w);
            let raw = r["reply"]["proposed"][0].as_f64().unwrap();
            assert_eq!(r["diagnostic"][0], raw * 0.75 + 0.125);
        }
        Ok(())
    }
}
