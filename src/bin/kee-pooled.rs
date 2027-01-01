//! Compare only measured edits. Undo the six cyclic rotations *before* the loss.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, Read};

const D: usize = 2048;
type Gain = [i64; 2];
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Task {
    hidden: [Vec<f64>; 6],
    logits: [[f64; 6]; 6],
    first: [Gain; 6],
    second: [Option<Gain>; 6],
    pair: [usize; 2],
    challenge: [Gain; 2],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    norm: Vec<f64>,
    rows: [Vec<f64>; 6],
    tasks: Vec<Task>,
}

fn pairs(t: &Task) -> Result<Vec<[usize; 2]>> {
    let [a, b] = t.pair;
    ensure!(a < b && b < 6, "pair");
    let mut order = [0, 1, 2, 3, 4, 5];
    order.sort_by_key(|&i| {
        (
            std::cmp::Reverse(t.first[i][1]),
            std::cmp::Reverse(t.first[i][0]),
            i,
        )
    });
    ensure!(
        order
            .iter()
            .enumerate()
            .all(|(pos, &i)| t.second[i].is_some() == (pos < 3)),
        "coverage"
    );
    let add = |x: Gain, y: Gain| {
        [
            i128::from(x[0]) + i128::from(y[0]),
            i128::from(x[1]) + i128::from(y[1]),
        ]
    };
    let mut rewards: Vec<_> = (0..6)
        .filter_map(|i| Some((i, add(t.first[i], t.second[i]?))))
        .collect();
    rewards.push((6, add(t.challenge[0], t.challenge[1])));
    let mut edges = vec![];
    for &(i, x) in &rewards {
        for &(j, y) in &rewards {
            if (0..2).all(|k| x[k] > y[k].max(0)) {
                edges.push([i, j]);
            }
        }
    }
    Ok(edges)
}

struct Edge {
    at_parent: f64,
    dx: Vec<f64>,
    mass: f64,
}

fn objective(step: &[f64], edges: &[Edge]) -> (f64, Vec<f64>) {
    let mut grad = vec![0.; step.len()];
    let mut loss = 0.;
    let mut mass = 0.;
    for e in edges {
        let z = e.at_parent + e.dx.iter().zip(step).map(|(a, b)| a * b).sum::<f64>();
        loss += e.mass * ((-z).max(0.) + (-z.abs()).exp().ln_1p());
        mass += e.mass;
        let dz = -e.mass / (1. + z.exp());
        for (g, x) in grad.iter_mut().zip(&e.dx) {
            *g += x * dz;
        }
    }
    for g in &mut grad {
        *g /= mass;
    }
    (loss / mass, grad)
}

fn fit(r: Request) -> Result<Value> {
    let valid = |v: &Vec<f64>| v.len() == D && v.iter().all(|x| x.is_finite() && x.abs() < 1000.);
    ensure!(
        valid(&r.norm) && r.norm.iter().all(|x| x.abs() > 1e-6) && r.rows.iter().all(valid),
        "weights"
    );
    ensure!((1..=8).contains(&r.tasks.len()), "task count");
    let mut edges = vec![];
    let mut selected = vec![];
    for t in &r.tasks {
        ensure!(
            t.hidden.iter().all(valid)
                && t.logits
                    .iter()
                    .flatten()
                    .all(|x| x.is_finite() && x.abs() < 1000.),
            "readout"
        );
        let ids = pairs(t)?;
        // A single seed is represented twice so a crossover has the same scale.
        let indices = |i: usize| if i == 6 { t.pair } else { [i, i] };
        for &[a, b] in &ids {
            let mut dx = vec![0.; D];
            let mut at_parent = 0.;
            for shift in 0..6 {
                for (id, sign) in [(a, 1.), (b, -1.)] {
                    for seed in indices(id) {
                        let j = (seed + 6 - shift) % 6;
                        at_parent += sign * t.logits[shift][j] / 12.;
                        for (k, x) in dx.iter_mut().enumerate() {
                            // Derivative wrt fractional change in the scale.
                            *x += sign * t.hidden[shift][k] * r.rows[j][k] / 12.;
                        }
                    }
                }
            }
            edges.push(Edge {
                at_parent,
                dx,
                mass: 1. / ids.len() as f64,
            });
        }
        selected.push(ids);
    }
    ensure!(!edges.is_empty(), "no observed preferences");
    let mut step = vec![0.; D];
    let mut losses = vec![objective(&step, &edges).0];
    for _ in 0..24 {
        let (loss, g) = objective(&step, &edges);
        let mut rate = 0.025;
        let mut moved = false;
        for _ in 0..14 {
            let next: Vec<_> = step
                .iter()
                .zip(&g)
                .map(|(s, x)| {
                    (s - rate * if *x == 0. { 0. } else { x.signum() }).clamp(-0.12, 0.12)
                })
                .collect();
            let val = objective(&next, &edges).0;
            if val + 1e-9 < loss {
                losses.push(val);
                step = next;
                moved = true;
                break;
            }
            rate *= 0.5;
        }
        if !moved {
            break;
        }
    }
    ensure!(losses.len() > 1, "no descent");
    let norm: Vec<_> = r
        .norm
        .iter()
        .zip(step)
        .map(|(w, x)| f64::from((w * (1. + x)) as f32))
        .collect();
    Ok(json!({"norm":norm,"losses":losses,"edges":selected}))
}

fn main() -> Result<()> {
    let mut buf = vec![];
    io::stdin().take(8_000_001).read_to_end(&mut buf)?;
    ensure!(buf.len() <= 8_000_000, "request size");
    serde_json::to_writer(io::stdout(), &fit(serde_json::from_slice(&buf)?)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn derivative() {
        let edges = [Edge {
            dx: vec![-2.],
            at_parent: 1.2,
            mass: 0.5,
        }];
        let loss = |v| objective(&[v], &edges);
        assert!(((loss(0.001001).0 - loss(0.000999).0) / 2e-6 - loss(0.001).1[0]).abs() < 1e-7);
    }
    #[test]
    fn missing_never_loses() {
        let mut t = Task {
            hidden: Default::default(),
            logits: [[0.; 6]; 6],
            first: [[0, 0]; 6],
            second: [Some([1, 1]), Some([0, 1]), Some([2, 2]), None, None, None],
            pair: [0, 1],
            challenge: [[2, 2]; 2],
        };
        assert_eq!(
            pairs(&t).unwrap(),
            vec![[2, 0], [2, 1], [6, 0], [6, 1], [6, 2]]
        );
        t.second.swap(0, 3);
        assert!(pairs(&t).is_err());
    }
    #[test]
    fn no_future_fields() {
        let data = json!({"norm":[],"rows":[[],[],[],[],[],[]],"tasks":[],"annual":1});
        assert!(serde_json::from_value::<Request>(data).is_err());
    }
}
