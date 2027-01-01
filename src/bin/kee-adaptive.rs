//! Learn a bounded sequence of shrinkage updates on settled temporal folds.
//! Queries have neither issuer identifiers nor labels. No external actions.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    io::{self, Read},
};

const D: usize = 12;
const DEPTH: usize = 6;
type X = [String; D];
type Program = Vec<usize>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    cohort: u32,
    x: X,
    y: u8,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    train: Vec<Row>,
    queries: Vec<X>,
    parent: Program,
    rejected: Vec<Program>,
}

struct Fold<'a> {
    rows: &'a [Row],
    queries: Vec<&'a X>,
    fitted: Vec<f64>,
    scores: Vec<f64>,
}

impl<'a> Fold<'a> {
    fn new(rows: &'a [Row], queries: Vec<&'a X>) -> Self {
        let base =
            (1. + rows.iter().map(|r| f64::from(r.y)).sum::<f64>()) / (2. + rows.len() as f64);
        Self {
            rows,
            fitted: vec![base; rows.len()],
            scores: vec![base; queries.len()],
            queries,
        }
    }
    // Step zero exactly reproduces the original industry prior (rule 7).
    // Further steps fit residuals, with two alternative regularization schedules.
    fn update(&self, op: usize) -> (Vec<f64>, Vec<f64>) {
        let dim = op.saturating_sub(1) % D;
        let mut stats = HashMap::<&str, (f64, u32)>::new();
        for (row, estimate) in self.rows.iter().zip(&self.fitted) {
            let cell = stats.entry(&row.x[dim]).or_default();
            cell.0 += if op == 0 {
                f64::from(row.y)
            } else {
                f64::from(row.y) - estimate
            };
            cell.1 += 1;
        }
        let apply = |x: &X, old: f64| {
            let Some(&(total, n)) = stats.get(x[dim].as_str()) else {
                return old;
            };
            if op == 0 {
                return (total + 50. * old) / (f64::from(n) + 50.);
            }
            let (eta, penalty) = if op <= D { (0.5, 20.) } else { (0.9, 100.) };
            (old + eta * total / (f64::from(n) + penalty)).clamp(0., 1.)
        };
        (
            self.rows
                .iter()
                .zip(&self.fitted)
                .map(|(r, p)| apply(&r.x, *p))
                .collect(),
            self.queries
                .iter()
                .zip(&self.scores)
                .map(|(x, p)| apply(x, *p))
                .collect(),
        )
    }
    fn apply(&mut self, ops: &[usize]) {
        for &op in ops {
            (self.fitted, self.scores) = self.update(op);
        }
    }
}

fn run(req: Request) -> Result<Value> {
    let rows = &req.train;
    ensure!(
        (12..=100_000).contains(&rows.len()) && (1..=100_000).contains(&req.queries.len()),
        "invalid size"
    );
    ensure!(
        rows.windows(2).all(|p| p[0].cohort <= p[1].cohort) && rows.iter().all(|r| r.y <= 1),
        "invalid history"
    );
    let valid = |ops: &Program| {
        ops.first() == Some(&0)
            && ops.len() <= 1 + 3 * DEPTH
            && ops[1..].iter().all(|op| (1..=2 * D).contains(op))
    };
    ensure!(
        valid(&req.parent)
            && req.parent.len() <= 1 + 2 * DEPTH
            && req.rejected.len() <= 2
            && req.rejected.iter().all(valid),
        "bad program"
    );
    let budget = rows.len() * 20 / 21;
    let small = &rows[rows.len() - budget..];
    let mut groups: Vec<_> = small.iter().map(|r| r.cohort).collect();
    groups.dedup();
    ensure!(groups.len() == 8, "need eight semesters");
    let mut folds = Vec::new();
    for &g in &groups[5..] {
        let start = small.partition_point(|r| r.cohort < g);
        let end = small.partition_point(|r| r.cohort <= g);
        let validation = &small[start..end];
        let mut model = Fold::new(&small[..start], validation.iter().map(|r| &r.x).collect());
        model.apply(&req.parent);
        folds.push((model, validation));
    }
    let loss = |scores: &[f64], data: &[Row]| {
        scores
            .iter()
            .zip(data)
            .map(|(p, r)| (p - f64::from(r.y)).powi(2))
            .sum::<f64>()
    };
    let initial = folds.iter().map(|(m, v)| loss(&m.scores, v)).sum::<f64>();
    let cases = folds.iter().map(|(_, v)| v.len()).sum::<usize>();
    let mut current = initial;
    let mut trace = Vec::new();
    let mut program = req.parent.clone();
    for _ in 0..DEPTH {
        let mut best = (current, 0);
        for op in 1..=2 * D {
            // A held edit is not an implicit ancestor of a subsequent proposal.
            if req
                .rejected
                .iter()
                .any(|r| r.starts_with(&program) && r.get(program.len()) == Some(&op))
            {
                continue;
            }
            let l = folds
                .iter()
                .map(|(m, v)| loss(&m.update(op).1, v))
                .sum::<f64>();
            if l < best.0 - 1e-10 {
                best = (l, op);
            }
        }
        if best.1 == 0 {
            break;
        }
        for (m, _) in &mut folds {
            m.apply(&[best.1]);
        }
        program.push(best.1);
        current = best.0;
        trace.push(current);
    }
    // Full-parent control is fitted separately, after proposal selection.
    let mut full = Fold::new(rows, req.queries.iter().collect());
    let prior = full.scores.clone();
    full.apply(&req.parent);
    let mut reduced = Fold::new(small, req.queries.iter().collect());
    reduced.apply(&req.parent);
    let matched = reduced.scores.clone();
    reduced.apply(&program[req.parent.len()..]);
    Ok(
        json!({"prior":prior,"parent":full.scores,"matched":matched,"proposed":reduced.scores,
        "candidate":program,"budget":budget,"validation_cases":cases,"trace":trace,
        "validation_gain":(initial-current)/cases as f64,"production_authorized":false}),
    )
}

fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--source-id") {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        hash.update(include_bytes!("kee-adaptive.rs"));
        hash.update(include_bytes!("../../Cargo.toml"));
        hash.update(include_bytes!("../../Cargo.lock"));
        println!("{:x}", hash.finalize());
        return Ok(());
    }
    let mut raw = Vec::new();
    io::stdin().take(12_000_001).read_to_end(&mut raw)?;
    ensure!(raw.len() <= 12_000_000, "oversize");
    serde_json::to_writer(io::stdout().lock(), &run(serde_json::from_slice(&raw)?)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> Request {
        let mut train = Vec::new();
        for i in 0..640 {
            let mut x = X::default();
            let y = (i % 2) as u8;
            x[3] = y.to_string();
            train.push(Row {
                x,
                y,
                cohort: i / 80,
            });
        }
        Request {
            queries: vec![train[0].x.clone(), train[1].x.clone()],
            train,
            parent: vec![0],
            rejected: vec![],
        }
    }
    #[test]
    fn learns_from_prior_folds_and_respects_veto() -> Result<()> {
        let r = run(request())?;
        assert!(r["validation_gain"].as_f64().unwrap() > 0.);
        assert!(r["proposed"][1].as_f64().unwrap() > r["proposed"][0].as_f64().unwrap());
        let mut next = request();
        next.rejected
            .push(serde_json::from_value(r["candidate"].clone())?);
        let second = run(next)?;
        assert_ne!(second["candidate"][1], r["candidate"][1]);
        let mut inherited = request();
        inherited.parent = serde_json::from_value(r["candidate"].clone())?;
        assert_eq!(run(inherited)?["matched"], r["proposed"]);
        Ok(())
    }
    #[test]
    fn rejects_bad_order_and_unknown_ops() {
        let mut req = request();
        req.train.reverse();
        assert!(run(req).is_err());
        let mut req = request();
        req.parent.push(25);
        assert!(run(req).is_err());
        assert!(serde_json::from_value::<X>(json!({"x":[], "y":1})).is_err());
    }
}
