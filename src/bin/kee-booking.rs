//! Monthly offline learner. No query outcomes, dates or customer identifiers enter the worker.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::collections::HashMap;
use std::io::{self, Read};

type X = [u8; 9];
const N: usize = 6;
// Hotel, lead band, stay band, weekday, arrival month, exact lead,
// exact nights, arrival day of month, booking weekday.
const EXPERTS: [([usize; 5], f64); N] = [
    ([0, 1, 2, 3, 4], 50.0),
    ([0, 1, 3, 2, 4], 15.0),
    ([0, 5, 2, 3, 6], 25.0),
    ([0, 1, 6, 8, 4], 15.0),
    ([0, 4, 1, 2, 7], 35.0),
    ([0, 8, 1, 2, 3], 20.0),
];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Feedback {
    month: u32,
    experts: [f64; N],
    rules: [f64; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    month: u32,
    // Compressed identical feature rows with population and positive counts.
    train: Vec<(X, u32, u32)>,
    queries: Vec<X>,
    feedback: Vec<Feedback>,
}

fn keys(row: &X, order: [usize; 5]) -> [u64; 5] {
    let mut k = 1u64;
    order.map(|i| {
        k = (k << 8) | u64::from(row[i]);
        k
    })
}

fn weights<const K: usize>(
    rewards: impl Iterator<Item = [f64; K]>,
    decay: f64,
    rate: f64,
) -> [f64; K] {
    let mut w = [0.0; K];
    for reward in rewards {
        for i in 0..K {
            w[i] = decay * w[i] + rate * reward[i];
        }
    }
    let peak = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let raw = w.map(|s| (s - peak).exp());
    let total = raw.iter().sum::<f64>();
    raw.map(|s| s / total)
}

fn run(input: Frame) -> Result<serde_json::Value> {
    ensure!(
        !input.train.is_empty()
            && !input.queries.is_empty()
            && input.queries.len() <= 100_000
            && input.train.len() <= 100_000,
        "frame size"
    );
    ensure!(
        input.feedback.len() <= 32 && input.feedback.windows(2).all(|p| p[0].month < p[1].month),
        "history order"
    );
    for f in &input.feedback {
        ensure!(
            f.month.checked_add(4).is_some_and(|m| m <= input.month)
                && f.experts
                    .iter()
                    .chain(&f.rules)
                    .all(|v| (-1.0..=1.0).contains(v)),
            "immature or invalid feedback"
        );
    }
    let mut count = 0u64;
    let mut positives = 0u64;
    let mut tables: [HashMap<u64, (u64, u64)>; N] = Default::default();
    for (x, n, y) in &input.train {
        ensure!(*n > 0 && y <= n, "invalid counts");
        count += u64::from(*n);
        positives += u64::from(*y);
        for (table, (order, _)) in tables.iter_mut().zip(EXPERTS) {
            for k in keys(x, order) {
                let stats = table.entry(k).or_default();
                stats.0 += u64::from(*n);
                stats.1 += u64::from(*y);
            }
        }
    }
    let policies = [
        [1. / N as f64; N],
        weights(input.feedback.iter().map(|f| f.experts), 0.4, 12.0),
        weights(input.feedback.iter().map(|f| f.experts), 0.95, 12.0),
    ];
    // The second update learns how much to trust each learning rule.
    let meta = weights(input.feedback.iter().map(|f| f.rules), 0.85, 30.0);
    let mut scores = Vec::new();
    for x in &input.queries {
        let estimates: [f64; N] = std::array::from_fn(|i| {
            let (order, shrink) = EXPERTS[i];
            let mut p = positives as f64 / count as f64;
            for key in keys(x, order) {
                let Some(&(n, y)) = tables[i].get(&key) else {
                    break;
                };
                let w = n as f64 / (n as f64 + shrink);
                p = w * (y as f64 / n as f64) + (1. - w) * p;
            }
            p
        });
        let rules = policies.map(|weights| {
            weights
                .iter()
                .zip(estimates)
                .map(|(w, v)| w * v)
                .sum::<f64>()
        });
        let adaptive = meta.iter().zip(rules).map(|(w, v)| w * v).sum::<f64>();
        scores.push((estimates, rules, adaptive));
    }
    Ok(json!({"policies":policies,"meta":meta,"scores":scores,"production_authorized":false}))
}
fn main() -> Result<()> {
    let mut raw = Vec::new();
    io::stdin().take(12_000_001).read_to_end(&mut raw)?;
    ensure!(raw.len() <= 12_000_000, "oversize");
    let out = run(serde_json::from_slice(&raw)?)?;
    serde_json::to_writer(io::stdout().lock(), &out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn example() -> Frame {
        Frame {
            month: 10,
            train: vec![([0; 9], 7, 3), ([1; 9], 3, 0)],
            queries: vec![[2; 9]],
            feedback: vec![Feedback {
                month: 6,
                experts: [0.5, 0., 0., 0., 0., 0.],
                rules: [0., 0., 0.1],
            }],
        }
    }
    #[test]
    fn delayed_meta_update() -> Result<()> {
        let r = run(example())?;
        assert!(r["meta"][2].as_f64().unwrap() > 0.8);
        assert!(r["policies"][1][0].as_f64().unwrap() > 0.9);
        assert_eq!(r["scores"][0][0][0], 0.3);
        Ok(())
    }
    #[test]
    fn reject_future_and_repeated() {
        let mut f = example();
        f.feedback[0].month = 7;
        assert!(run(f).is_err());
        let mut f = example();
        f.feedback.extend(example().feedback);
        assert!(run(f).is_err());
    }
    #[test]
    fn reject_query_labels() {
        let payload = json!({"month":12,"train":[],"queries":[],"feedback":[],"labels":[0]});
        assert!(serde_json::from_value::<Frame>(payload).is_err());
    }
}
