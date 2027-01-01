//! Two bounded operations: propose executable rank programs, or train the
//! final RMSNorm scales by supervised choice-token cross entropy.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, Read};

const D: usize = 2048;
type Rule = [u32; 6];
type Fold = Vec<[i64; 2]>;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Trace {
    hidden: Vec<f64>,
    label: usize,
}
#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Job {
    Menu {
        rule: Rule,
        history: [Fold; 2],
    },
    Fit {
        norm: Vec<f64>,
        rows: Vec<Vec<f64>>,
        traces: Vec<Trace>,
    },
}
fn menu(rule: Rule, h: [Fold; 2]) -> Result<Value> {
    ensure!(
        h.iter().all(|f| f.len() == 67
            && f[0] == [0, 0]
            && f.iter()
                .flatten()
                .all(|v| v.unsigned_abs() <= 1_000_000_000_000)),
        "fold"
    );
    let mass = rule.iter().map(|&x| u64::from(x)).sum::<u64>();
    ensure!((1..=127).contains(&mass), "rule");
    let features: Vec<_> = h[0]
        .iter()
        .zip(&h[1])
        .map(|(a, b)| {
            [
                a[0] + b[0],
                a[1] + b[1],
                a[0].min(b[0]),
                a[1].min(b[1]),
                b[0],
                b[1],
            ]
        })
        .collect();
    let ranks: Vec<[i64; 6]> = features
        .iter()
        .map(|a| std::array::from_fn(|j| features.iter().map(|b| a[j].cmp(&b[j]) as i64).sum()))
        .collect();
    let mut options = vec![];
    for j in 0..6 {
        let mut next = rule;
        next[j] += mass as u32 + 1;
        let action = (0..67)
            .max_by_key(|&i| {
                let v: i64 = (0..6).map(|k| ranks[i][k] * i64::from(next[k])).sum();
                (v, std::cmp::Reverse(i))
            })
            .unwrap();
        options.push(json!({"rule":next,"action":action,"rank":ranks[action]}));
    }
    Ok(json!(options))
}
fn objective(w: &[f64], x: &[Vec<f64>], labels: &[usize]) -> (f64, Vec<f64>) {
    let mut grad = vec![0.; w.len()];
    let mut loss = 0.;
    for (rows, &target) in x.as_chunks::<6>().0.iter().zip(labels) {
        let mut logits: Vec<f64> = rows
            .iter()
            .map(|r| r.iter().zip(w).map(|(a, b)| a * b).sum())
            .collect();
        let high = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        loss += high - logits[target];
        for z in &mut logits {
            *z = (*z - high).exp();
        }
        let denom = logits.iter().sum::<f64>();
        loss += denom.ln();
        for (i, r) in rows.iter().enumerate() {
            let diff = logits[i] / denom - f64::from(i == target);
            for (g, a) in grad.iter_mut().zip(r) {
                *g += diff * a;
            }
        }
    }
    for g in &mut grad {
        *g /= labels.len() as f64;
    }
    (loss / labels.len() as f64, grad)
}
fn fit(norm: Vec<f64>, rows: Vec<Vec<f64>>, examples: Vec<Trace>) -> Result<Value> {
    let valid = |v: &[f64]| v.len() == D && v.iter().all(|x| x.is_finite() && x.abs() < 1000.);
    ensure!(
        valid(&norm)
            && norm.iter().all(|x| x.abs() > 1e-6)
            && rows.len() == 6
            && rows.iter().all(|r| valid(r)),
        "model shape"
    );
    ensure!(
        (1..=64).contains(&examples.len()),
        "empty or oversized training set"
    );
    let mut x = vec![];
    let mut labels = vec![];
    for t in examples {
        ensure!(valid(&t.hidden) && t.label < 6, "trace");
        labels.push(t.label);
        // Frozen transformer input to the final scale, times each tied token row.
        for row in &rows {
            x.push(
                (0..D)
                    .map(|i| row[i] * t.hidden[i] / norm[i])
                    .collect::<Vec<_>>(),
            );
        }
    }
    let mut w = norm.clone();
    let mut losses = vec![objective(&w, &x, &labels).0];
    for _ in 0..24 {
        let (loss, grad) = objective(&w, &x, &labels);
        let mut step = 0.25;
        for _ in 0..12 {
            let attempt: Vec<_> = (0..D)
                .map(|i| {
                    let radius = 0.12 * norm[i].abs();
                    f64::from(
                        (w[i] - step * grad[i]).clamp(norm[i] - radius, norm[i] + radius) as f32,
                    )
                })
                .collect();
            let next = objective(&attempt, &x, &labels).0;
            if next + 1e-10 < loss {
                w = attempt;
                losses.push(next);
                break;
            }
            step *= 0.5;
        }
        if losses.last() == Some(&loss) {
            break;
        }
    }
    ensure!(
        losses.len() > 1 && losses.iter().all(|n| n.is_finite()),
        "no descent"
    );
    Ok(json!({"norm":w,"losses":losses,"count":labels.len()}))
}
fn main() -> Result<()> {
    let mut raw = vec![];
    io::stdin().lock().take(8_000_001).read_to_end(&mut raw)?;
    ensure!(raw.len() <= 8_000_000, "too large");
    let reply = match serde_json::from_slice(&raw)? {
        Job::Menu { rule, history } => menu(rule, history)?,
        Job::Fit { norm, rows, traces } => fit(norm, rows, traces)?,
    };
    serde_json::to_writer(io::stdout().lock(), &reply)?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gradient() {
        let x: Vec<_> = (0..6).map(|i| vec![i as f64, 1.]).collect();
        let f = |v| objective(&[v, 0.], &x, &[2]);
        let g = (f(0.300001).0 - f(0.299999).0) / 2e-6;
        assert!((g - f(0.3).1[0]).abs() < 1e-7);
    }
    #[test]
    fn refusal() {
        assert!(fit(vec![1.; D], vec![vec![1.; D]; 6], vec![]).is_err());
        assert!(menu([0; 6], [vec![[0, 0]; 67], vec![[0, 0]; 67]]).is_err());
        assert!(
            serde_json::from_str::<Job>(
                r#"{"kind":"menu","rule":[1,0,0,0,0,0],"history":[[],[]],"answer":4}"#
            )
            .is_err()
        );
    }
    #[test]
    fn action() {
        let mut h = vec![[0, 0]; 67];
        h[3] = [2, 5];
        let v = menu([1, 0, 0, 0, 0, 0], [h.clone(), h]).unwrap();
        assert_eq!(v[2]["action"], 3);
        assert_eq!(v[2]["rule"], json!([1, 0, 2, 0, 0, 0]));
    }
}
