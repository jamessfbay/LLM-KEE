//! Development comparator for kee-adaptive. Each run starts from rule 7.
//! Pre-index categories and share sufficient statistics across shrinkage schedules.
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
    fn proposals(&self) -> [f64; 2 * WIDTH] {
        let mut result = [0.; 2 * WIDTH];
        for dim in 0..WIDTH {
            let bins = self.counts(dim, false);
            for i in self.cut..self.end {
                let bin = bins[self.data.x[i][dim]];
                for index in [dim, dim + WIDTH] {
                    let p = update(self.estimate[i], bin, index + 1);
                    result[index] += (p - self.data.y[i]).powi(2);
                }
            }
        }
        result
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

// A proposal must reduce aggregate loss. Penalize damage on individual time folds.
// The adaptive policy learns its penalty from disagreement on earlier accepted edits.
fn run(req: Request, adaptive: bool) -> Result<Value> {
    let n = req.train.len();
    ensure!(
        (12..=100_000).contains(&n) && (1..=100_000).contains(&req.queries.len()),
        "input size"
    );
    ensure!(
        req.parent == [0] && req.rejected.is_empty(),
        "development runs require identical origins"
    );
    ensure!(
        req.train.iter().all(|r| r.y <= 1)
            && req.train.windows(2).all(|w| w[0].cohort <= w[1].cohort),
        "history"
    );
    let first = n - n * 20 / 21;
    let mut groups: Vec<_> = req.train[first..].iter().map(|r| r.cohort).collect();
    groups.dedup();
    ensure!(
        groups.len() == 8 && groups.windows(2).all(|w| w[1] - w[0] == 1),
        "semester gap"
    );
    let data = Matrix::new(&req);
    let mut folds: Vec<_> = groups[5..]
        .iter()
        .map(|g| {
            let cut = req.train.partition_point(|r| r.cohort < *g);
            let end = req.train.partition_point(|r| r.cohort <= *g);
            Fold::new(&data, first, cut, end)
        })
        .collect();
    let cases = n - folds[0].cut;
    let mut program = vec![0];
    let mut trace = vec![];
    let mut losses: Vec<_> = folds.iter().map(Fold::loss).collect();
    let initial = losses.iter().sum::<f64>();
    let mut penalty = if adaptive { 1. } else { 0. };
    for _ in 0..6 {
        let candidates: Vec<_> = folds.iter().map(Fold::proposals).collect();
        let mut best = (losses.iter().sum::<f64>(), 0, 0.);
        for index in 0..2 * WIDTH {
            let damage = candidates
                .iter()
                .zip(&losses)
                .map(|(l, old)| (l[index] - old).max(0.))
                .sum::<f64>();
            let objective = candidates.iter().map(|l| l[index]).sum::<f64>() + penalty * damage;
            if objective < best.0 - 1e-10 {
                best = (objective, index + 1, damage);
            }
        }
        if best.1 == 0 {
            break;
        }
        if adaptive {
            penalty = if best.2 > 0. {
                (penalty * 2.).min(8.)
            } else {
                penalty * 0.5
            };
        }
        for m in &mut folds {
            m.apply(best.1);
        }
        losses = folds.iter().map(Fold::loss).collect();
        trace.push(losses.iter().sum::<f64>());
        program.push(best.1);
    }
    let full = Fold::new(&data, 0, n, data.x.len());
    let mut small = Fold::new(&data, first, n, data.x.len());
    let matched = small.estimate[n..].to_vec();
    for &op in &program[1..] {
        small.apply(op);
    }
    Ok(
        json!({"prior":vec![full.base;req.queries.len()],"parent":full.estimate[n..],
        "matched":matched,"proposed":small.estimate[n..],"candidate":program,"budget":n-first,
        "validation_cases":cases,"validation_gain":(initial-losses.iter().sum::<f64>())/cases as f64,
        "trace":trace,"production_authorized":false}),
    )
}

fn main() -> Result<()> {
    let mode = std::env::args().nth(1);
    ensure!(
        matches!(mode.as_deref(), Some("fixed" | "adaptive")),
        "select fixed or adaptive"
    );
    let mut raw = Vec::new();
    io::stdin().take(12_000_001).read_to_end(&mut raw)?;
    ensure!(raw.len() <= 12_000_000, "oversize");
    let result = run(
        serde_json::from_slice(&raw)?,
        mode.as_deref() == Some("adaptive"),
    )?;
    serde_json::to_writer(io::stdout().lock(), &result)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Request {
        let train = (0..800)
            .map(|i| {
                let y = (i % 2) as u8;
                let mut x = Features::default();
                x[1] = y.to_string();
                Row {
                    cohort: i / 100,
                    x,
                    y,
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
    fn unseen_levels_and_validation() -> Result<()> {
        for adaptive in [true, false] {
            let out = run(sample(), adaptive)?;
            assert!(out["validation_gain"].as_f64().unwrap() > 0.);
            assert_eq!(out["matched"], out["proposed"]);
            assert_eq!(out["production_authorized"], false);
        }
        Ok(())
    }
    #[test]
    fn rejects_gaps_and_changed_origins() {
        let mut req = sample();
        req.parent.push(2);
        assert!(run(req, true).is_err());
        let mut req = sample();
        req.train.last_mut().unwrap().cohort = 20;
        assert!(run(req, false).is_err());
    }
}
