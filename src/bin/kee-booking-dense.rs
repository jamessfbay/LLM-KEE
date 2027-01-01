//! Offline replay with shared dense prefix counts and optional property-specific feedback.
//! Default output must exactly match the pinned kee-booking comparator.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::json;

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

// Unique column sets, in prefix order. Each key uses a single canonical order
// even when two hierarchies reach the set by different paths.
const WIDTH: [usize; 9] = [2, 3, 3, 7, 12, 61, 21, 31, 7];
const MIN: [u8; 9] = [0, 0, 0, 0, 1, 0, 1, 1, 0];
const PATHS: [[usize; 5]; N] = [
    [0, 1, 2, 3, 4],
    [0, 1, 5, 3, 4],
    [0, 6, 7, 8, 9],
    [0, 1, 10, 11, 12],
    [0, 13, 14, 15, 16],
    [0, 17, 18, 19, 20],
];
const EDGES: [(usize, usize); 21] = [
    (0, 0),
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (1, 3),
    (0, 5),
    (6, 2),
    (7, 3),
    (8, 6),
    (1, 6),
    (10, 8),
    (11, 4),
    (0, 4),
    (13, 1),
    (14, 2),
    (15, 7),
    (0, 8),
    (17, 1),
    (18, 2),
    (19, 3),
];

fn tables() -> [Vec<(u64, u64)>; 21] {
    let mut sizes = [1; 21];
    std::array::from_fn(|i| {
        let (parent, field) = EDGES[i];
        sizes[i] = sizes[parent] * WIDTH[field];
        vec![(0, 0); sizes[i]]
    })
}

fn indices(x: &X) -> Result<[usize; 21]> {
    let mut digits = [0; 9];
    for i in 0..9 {
        ensure!(
            x[i] >= MIN[i] && usize::from(x[i] - MIN[i]) < WIDTH[i],
            "invalid feature"
        );
        digits[i] = usize::from(x[i] - MIN[i]);
    }
    let mut keys = [0; 21];
    for (i, (parent, field)) in EDGES.iter().copied().enumerate() {
        keys[i] = keys[parent] * WIDTH[field] + digits[field];
    }
    Ok(keys)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Property {
    experts: [f64; N],
    // Uniform, global long-memory, local long-memory.
    rules: [f64; 3],
    slots: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Feedback {
    month: u32,
    experts: [f64; N],
    rules: [f64; 3],
    property: Option<[Property; 2]>,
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

fn run(input: Frame, local: bool) -> Result<serde_json::Value> {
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

    let mut by_hotel = Vec::new();
    if local {
        for h in 0..2 {
            let mut experts = Vec::new();
            let mut rules = Vec::new();
            for f in &input.feedback {
                let p = &f
                    .property
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("missing property"))?[h];
                ensure!(
                    (0.0..=100000.).contains(&p.slots)
                        && p.experts
                            .iter()
                            .chain(&p.rules)
                            .all(|v| (-1.0..=1.0).contains(v)),
                    "property reward"
                );
                // Reduce the influence of low-capacity months.
                let trust = p.slots / (p.slots + 50.);
                experts.push(p.experts.map(|v| v * trust));
                rules.push(p.rules.map(|v| v * trust));
            }
            by_hotel.push((
                weights(experts.into_iter(), 0.95, 12.),
                weights(rules.into_iter(), 0.85, 30.),
            ));
        }
    } else {
        ensure!(
            input.feedback.iter().all(|r| r.property.is_none()),
            "unexpected property feedback"
        );
    }
    let mut count = 0u64;
    let mut positives = 0u64;
    let mut tables = tables();
    for (x, n, y) in &input.train {
        ensure!(*n > 0 && y <= n, "invalid counts");
        count += u64::from(*n);
        positives += u64::from(*y);
        for (table, k) in tables.iter_mut().zip(indices(x)?) {
            table[k].0 += u64::from(*n);
            table[k].1 += u64::from(*y);
        }
    }
    let policies = [
        [1. / N as f64; N],
        weights(input.feedback.iter().map(|f| f.experts), 0.4, 12.0),
        weights(input.feedback.iter().map(|f| f.experts), 0.95, 12.0),
    ];
    // The second update learns how much to trust each learning rule.
    let meta = weights(input.feedback.iter().map(|f| f.rules), 0.85, 30.0);
    let mut scores = Vec::with_capacity(input.queries.len());
    let mut property = Vec::new();
    for x in &input.queries {
        let keys = indices(x)?;
        let estimates: [f64; N] = std::array::from_fn(|i| {
            let (_, shrink) = EXPERTS[i];
            let mut p = positives as f64 / count as f64;
            for table in PATHS[i] {
                let (n, y) = tables[table][keys[table]];
                if n == 0 {
                    break;
                }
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
        if local {
            let (w, meta) = by_hotel[x[0] as usize];
            let specialist = w.iter().zip(estimates).map(|(a, b)| a * b).sum::<f64>();
            let ensemble = meta
                .iter()
                .zip([rules[0], rules[2], specialist])
                .map(|(a, b)| a * b)
                .sum::<f64>();
            property.push((specialist, ensemble));
        }
        scores.push((estimates, rules, adaptive));
    }
    let mut result =
        json!({"policies":policies,"meta":meta,"scores":scores,"production_authorized":false});
    if local {
        result["property"] = json!(property);
        result["weights"] = json!(by_hotel);
    }
    Ok(result)
}
fn main() -> Result<()> {
    let mut raw = Vec::new();
    io::stdin().take(12_000_001).read_to_end(&mut raw)?;
    ensure!(raw.len() <= 12_000_000, "oversize");
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.is_empty() || args == ["--property"], "mode");
    let out = run(serde_json::from_slice(&raw)?, !args.is_empty())?;
    serde_json::to_writer(io::stdout().lock(), &out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn example() -> Frame {
        Frame {
            month: 10,
            train: vec![(MIN, 7, 3), ([1; 9], 3, 0)],
            queries: vec![MIN],
            feedback: vec![Feedback {
                month: 6,
                property: None,
                experts: [0.5, 0., 0., 0., 0., 0.],
                rules: [0., 0., 0.1],
            }],
        }
    }
    #[test]
    fn delayed_meta_update() -> Result<()> {
        let r = run(example(), false)?;
        assert!(r["meta"][2].as_f64().unwrap() > 0.8);
        assert!(r["policies"][1][0].as_f64().unwrap() > 0.9);
        assert!(r["scores"][0][0][0].as_f64().unwrap() > 0.3);
        Ok(())
    }
    #[test]
    fn reject_future_and_repeated() {
        let mut f = example();
        f.feedback[0].month = 7;
        assert!(run(f, false).is_err());
        let mut f = example();
        f.feedback.extend(example().feedback);
        assert!(run(f, false).is_err());
    }
    #[test]
    fn reject_query_labels() {
        let payload = json!({"month":12,"train":[],"queries":[],"feedback":[],"labels":[0]});
        assert!(serde_json::from_value::<Frame>(payload).is_err());
    }

    #[test]
    fn shared_prefix_sets() {
        for (i, (order, _)) in EXPERTS.iter().enumerate() {
            for (depth, &id) in PATHS[i].iter().enumerate() {
                let mut actual = vec![];
                let mut j = id;
                loop {
                    actual.push(EDGES[j].1);
                    if j == 0 {
                        break;
                    }
                    j = EDGES[j].0;
                }
                actual.sort();
                let mut expected = order[..=depth].to_vec();
                expected.sort();
                assert_eq!(actual, expected);
            }
        }
        assert!(indices(&[0; 9]).is_err());
        assert!(indices(&[2, 0, 0, 0, 1, 0, 1, 1, 0]).is_err());
        for (t, k) in tables()
            .iter()
            .zip(indices(&[1, 2, 2, 6, 12, 60, 21, 31, 6]).unwrap())
        {
            assert_eq!(t.len(), k + 1);
        }
    }
    #[test]
    fn property_isolated() {
        assert!(run(example(), true).is_err());
        let mut f = example();
        f.feedback[0].property = Some(std::array::from_fn(|h| Property {
            slots: if h == 1 { 0. } else { 100. },
            experts: [1., 0., 0., 0., 0., 0.],
            rules: [0., 0., 1.],
        }));
        let v = run(f, true).unwrap();
        assert!(v["weights"][0][0][0].as_f64().unwrap() > 0.99);
        assert_eq!(v["weights"][1][0][0], 1. / 6.);
    }
}
