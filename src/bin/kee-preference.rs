//! Pairwise logistic optimization of Qwen's last RMSNorm. Each input is a
//! standalone action description. A/B denote approval/rejection, never slots.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, Read};

const D: usize = 2048;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Task {
    hidden: Vec<Vec<f64>>,
    reward: Vec<[i64; 2]>,
    actions: Vec<usize>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    norm: Vec<f64>,
    rows: [Vec<f64>; 2],
    tasks: Vec<Task>,
}
struct Pair {
    features: Vec<f64>,
    weight: f64,
}
fn pairs(task: &Task) -> Vec<[usize; 2]> {
    let mut result = vec![];
    for (i, a) in task.reward.iter().enumerate() {
        if a[0] <= 0 || a[1] <= 0 {
            continue;
        }
        for (j, b) in task.reward.iter().enumerate() {
            if a[0] > b[0] && a[1] > b[1] {
                result.push([i, j]);
            }
        }
    }
    result
}

fn objective(w: &[f64], data: &[Pair]) -> (f64, Vec<f64>) {
    let mut g = vec![0.; w.len()];
    let mut loss = 0.;
    let mut total = 0.;
    for p in data {
        let z = p.features.iter().zip(w).map(|(x, v)| x * v).sum::<f64>();
        loss += p.weight * ((-z).max(0.) + (-z.abs()).exp().ln_1p());
        let grad = -p.weight / (1. + z.exp());
        for (v, x) in g.iter_mut().zip(&p.features) {
            *v += grad * x;
        }
        total += p.weight;
    }
    for v in &mut g {
        *v /= total;
    }
    (loss / total, g)
}
fn fit(req: Request) -> Result<Value> {
    let valid = |x: &[f64]| x.len() == D && x.iter().all(|v| v.is_finite() && v.abs() < 1000.);
    let mut data = vec![];
    let mut used = vec![];
    let w = req.norm;
    ensure!(
        valid(&w) && w.iter().all(|v| v.abs() > 1e-6) && req.rows.iter().all(|v| valid(v)),
        "readout"
    );
    ensure!((1..=12).contains(&req.tasks.len()), "task budget");
    let diff: Vec<_> = (0..D)
        .map(|i| (req.rows[0][i] - req.rows[1][i]) / w[i])
        .collect();
    for t in req.tasks {
        let n = t.hidden.len();
        ensure!(
            (1..=7).contains(&n)
                && t.actions.len() == n
                && t.reward.len() == n
                && t.actions.windows(2).all(|x| x[0] < x[1])
                && t.actions[n - 1] < 67
                && t.hidden.iter().all(|r| valid(r)),
            "invalid or duplicate action"
        );
        let edges = pairs(&t);
        for &[i, j] in &edges {
            let features = (0..D)
                .map(|k| (t.hidden[i][k] - t.hidden[j][k]) * diff[k])
                .collect();
            data.push(Pair {
                features,
                weight: 1. / edges.len() as f64,
            });
        }
        used.push(edges);
    }
    ensure!(!data.is_empty(), "no supervised preferences");
    let mut v = w.clone();
    let mut losses = vec![objective(&v, &data).0];
    for _ in 0..24 {
        let (loss, g) = objective(&v, &data);
        let mut rate = 1.;
        let mut moved = false;
        for _ in 0..15 {
            let attempt: Vec<_> = (0..D)
                .map(|i| {
                    let bound = 0.12 * w[i].abs();
                    f64::from((v[i] - g[i] * rate).clamp(w[i] - bound, w[i] + bound) as f32)
                })
                .collect();
            let next = objective(&attempt, &data).0;
            if next + 1e-10 < loss {
                v = attempt;
                losses.push(next);
                moved = true;
                break;
            }
            rate *= 0.5;
        }
        if !moved {
            break;
        }
    }
    ensure!(
        losses.len() > 1 && losses.iter().all(|x| x.is_finite()),
        "no descent"
    );
    Ok(json!({"norm":v,"losses":losses,"pairs":used}))
}
fn main() -> Result<()> {
    let mut buf = Vec::new();
    io::stdin().lock().take(8_000_001).read_to_end(&mut buf)?;
    ensure!(buf.len() <= 8_000_000, "oversize");
    serde_json::to_writer(io::stdout().lock(), &fit(serde_json::from_slice(&buf)?)?)?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strict() {
        let t = Task {
            actions: vec![0, 1, 2, 3],
            hidden: vec![],
            reward: vec![[0, 0], [2, 2], [3, -1], [2, 1]],
        };
        assert_eq!(pairs(&t), vec![[1, 0], [3, 0]]);
    }
    #[test]
    fn derivative() {
        let data = vec![
            Pair {
                features: vec![3.],
                weight: 0.5,
            },
            Pair {
                features: vec![-0.5],
                weight: 1.,
            },
        ];
        let f = |s| objective(&[s], &data);
        assert!(((f(0.400001).0 - f(0.399999).0) / 2e-6 - f(0.4).1[0]).abs() < 1e-8);
        assert!(f(1e4).0.is_finite() && f(-1e4).0.is_finite());
    }
    #[test]
    fn reject() {
        let req = |ids| Request {
            norm: vec![1.; D],
            rows: [vec![1.; D], vec![2.; D]],
            tasks: vec![Task {
                actions: ids,
                hidden: vec![vec![1.; D], vec![2.; D]],
                reward: vec![[1, 1], [1, 2]],
            }],
        };
        assert!(fit(req(vec![1, 2])).is_err());
        let mut dup = req(vec![1, 1]);
        dup.tasks[0].reward[1] = [2, 2];
        assert!(fit(dup).is_err());
    }
}
