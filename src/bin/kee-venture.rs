//! Offline, cohort-blocked selection of smoothed category rates.
//! The controller, not this process, owns query labels and entity identifiers.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::HashMap, io};

type Features = [String; 2];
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
    parent: usize,
    rejected: Vec<usize>,
}

#[derive(Default)]
struct Counts {
    total: usize,
    positive: usize,
}
impl Counts {
    fn add(&mut self, y: u8) {
        self.total += 1;
        self.positive += usize::from(y);
    }
}

#[derive(Default)]
struct Model<'a> {
    global: Counts,
    categories: [HashMap<&'a str, Counts>; 2],
}

impl<'a> Model<'a> {
    fn extend(&mut self, rows: &'a [Row]) {
        for row in rows {
            self.global.add(row.y);
            for (values, feature) in self.categories.iter_mut().zip(&row.x) {
                values.entry(feature).or_default().add(row.y);
            }
        }
    }

    // Recipe zero is the global prior. Remaining recipes choose a feature
    // or their mean and a prior strength. Reuse counts across all recipes.
    fn predict(&self, x: &Features, recipe: usize) -> f64 {
        let prior = (self.global.positive as f64 + 1.) / (self.global.total as f64 + 2.);
        if recipe == 0 {
            return prior;
        }
        let weight = [2., 10., 50.][(recipe - 1) / 3];
        let rate = |i: usize| {
            self.categories[i].get(x[i].as_str()).map_or(prior, |c| {
                (c.positive as f64 + weight * prior) / (c.total as f64 + weight)
            })
        };
        match (recipe - 1) % 3 {
            0 => rate(0),
            1 => rate(1),
            _ => (rate(0) + rate(1)) / 2.,
        }
    }
}

fn run(req: Request) -> Result<Value> {
    let rows = &req.train;
    ensure!(
        (12..=100_000).contains(&rows.len()) && (1..=100_000).contains(&req.queries.len()),
        "bad size"
    );
    ensure!(
        req.parent <= 9 && req.rejected.iter().all(|i| *i <= 9) && req.rejected.len() <= 9,
        "bad recipe"
    );
    ensure!(
        rows.windows(2).all(|p| p[0].cohort <= p[1].cohort) && rows.iter().all(|r| r.y <= 1),
        "invalid history"
    );
    let budget = rows.len() * 20 / 21;
    let reduced = &rows[rows.len() - budget..];
    let mut groups: Vec<_> = reduced.iter().map(|r| r.cohort).collect();
    groups.dedup();
    ensure!(groups.len() >= 4, "insufficient cohorts");
    let mut loss = [0.; 10];
    let mut n = 0;
    // A single expanding history. Each validation cohort is scored before it
    // becomes available to the next split.
    let mut model = Model::default();
    let mut seen = 0;
    for &cohort in &groups[groups.len() - 3..] {
        let start = reduced.partition_point(|r| r.cohort < cohort);
        let end = reduced.partition_point(|r| r.cohort <= cohort);
        model.extend(&reduced[seen..start]);
        seen = start;
        for row in &reduced[start..end] {
            for (recipe, total) in loss.iter_mut().enumerate() {
                *total += (model.predict(&row.x, recipe) - f64::from(row.y)).powi(2);
            }
            n += 1;
        }
    }
    let chosen = (1..=9)
        .filter(|i| *i != req.parent && !req.rejected.contains(i))
        .min_by(|&a, &b| loss[a].total_cmp(&loss[b]))
        .ok_or_else(|| anyhow::anyhow!("no remaining edits"))?;
    model.extend(&reduced[seen..]);
    let scores = |m: &Model, rule| {
        req.queries
            .iter()
            .map(|x| m.predict(x, rule))
            .collect::<Vec<_>>()
    };
    let matched = scores(&model, req.parent);
    let proposed = scores(&model, chosen);
    model.extend(&rows[..rows.len() - budget]);
    Ok(
        json!({"candidate":chosen,"budget":budget,"validation_cases":n,
        "validation_gain":(loss[req.parent]-loss[chosen])/n as f64,
        "prior":scores(&model,0),"parent":scores(&model,req.parent),
        "matched":matched,"proposed":proposed,
        "production_authorized":false}),
    )
}

fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--source-id") {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        hash.update(include_bytes!("kee-venture.rs"));
        hash.update(include_bytes!("../../Cargo.toml"));
        hash.update(include_bytes!("../../Cargo.lock"));
        println!("{:x}", hash.finalize());
        return Ok(());
    }
    let result = run(serde_json::from_reader(io::stdin().lock())?)?;
    serde_json::to_writer(io::stdout().lock(), &result)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> Request {
        Request {
            train: (0..42)
                .map(|i| Row {
                    cohort: i / 6,
                    x: [(i % 2).to_string(), "same".into()],
                    y: (i % 2) as u8,
                })
                .collect(),
            queries: vec![["0".into(), "same".into()], ["1".into(), "same".into()]],
            parent: 0,
            rejected: vec![],
        }
    }
    #[test]
    fn respects_budget_and_veto() -> Result<()> {
        let a = run(request())?;
        assert_eq!(a["budget"], 40);
        assert_eq!(a["candidate"], 1);
        assert!(a["proposed"][1].as_f64() > a["proposed"][0].as_f64());
        let mut b = request();
        b.rejected.push(1);
        assert_ne!(run(b)?["candidate"], 1);
        Ok(())
    }
    #[test]
    fn refuses_query_labels_and_unordered_training() {
        assert!(
            serde_json::from_value::<Request>(
                json!({"queries":[{"x":["a","b"],"y":1}],"parent":0,"rejected":[],"train":[]})
            )
            .is_err()
        );
        let mut bad = request();
        bad.train.reverse();
        assert!(run(bad).is_err());
    }
}
