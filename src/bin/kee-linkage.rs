//! Development-only induction of ordered matching rules on masked filing pairs.
//! A genome controls how a rule is fitted. It contains no fitted field IDs.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::io::{self, Read};

const BITS: u16 = 15;
const ROOT: Gene = Gene {
    width: 1,
    penalty: 1,
    unique: false,
};
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Gene {
    width: u32,
    penalty: i32,
    unique: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    year: u16,
    options: Vec<u16>,
    label: i32,
}

#[derive(Deserialize)]
#[serde(tag = "mode", deny_unknown_fields)]
enum Request {
    Search {
        train: Vec<Row>,
        parent: Vec<Gene>,
        #[serde(default)]
        lossless: bool,
    },
    Fit {
        train: Vec<Row>,
        genome: Vec<Gene>,
        queries: Vec<Vec<u16>>,
    },
}

#[derive(Serialize)]
struct Fit {
    rules: Vec<u16>,
    predictions: Vec<usize>,
}

fn valid(xs: &[u16]) -> bool {
    (2..=64).contains(&xs.len()) && xs.iter().all(|&x| x < 1 << BITS)
}

fn validate(train: &[Row], genome: &[Gene]) -> Result<()> {
    ensure!(
        !train.is_empty()
            && train.len() <= 100000
            && train.iter().all(|r| valid(&r.options)
                && (-1..r.options.len() as i32).contains(&r.label)
                && (2011..=2014).contains(&r.year)),
        "invalid development row"
    );
    ensure!(
        (1..=4).contains(&genome.len())
            && genome[0] == ROOT
            && genome[1..]
                .iter()
                .all(|g| matches!(g.width, 2 | 3) && matches!(g.penalty, 4 | 16 | 100001)),
        "invalid induction policy"
    );
    Ok(())
}

fn apply(xs: &[u16], mask: u16, unique: bool, prior: usize) -> usize {
    if mask == 0 {
        return prior;
    }
    let mut matches = xs.iter().enumerate().filter(|(_, x)| **x & mask == mask);
    match matches.next() {
        Some((i, _)) if !unique || matches.next().is_none() => i,
        _ => prior,
    }
}

fn predict(xs: &[u16], genome: &[Gene], rules: &[u16]) -> usize {
    genome.iter().zip(rules).fold(0, |prior, (gene, &mask)| {
        apply(xs, mask, gene.unique, prior)
    })
}

// Evaluate each conjunction by its incremental correct and incorrect answers.
// A zero mask preserves the fitted parent when no edit earns positive utility.
fn fit(rows: &[Row], genome: &[Gene]) -> Vec<u16> {
    let mut prior = vec![0; rows.len()];
    let mut rules = Vec::new();
    for g in genome {
        let mut best = (0, 0);
        for m in 1u16..1 << BITS {
            if m.count_ones() > g.width || (*g == ROOT && m >= 4096) {
                continue;
            }
            let mut utility = 0i64;
            for (r, &old) in rows.iter().zip(&prior) {
                let next = apply(&r.options, m, g.unique, old);
                if old != next {
                    utility += i64::from(next as i32 == r.label)
                        - i64::from(g.penalty) * i64::from(old as i32 == r.label);
                }
            }
            if utility > best.0 {
                best = (utility, m);
            }
        }
        rules.push(best.1);
        for (r, old) in rows.iter().zip(&mut prior) {
            *old = apply(&r.options, best.1, g.unique, *old);
        }
    }
    rules
}

fn search(rows: &[Row], parent: &[Gene], lossless: bool) -> Result<serde_json::Value> {
    validate(rows, parent)?;
    ensure!(
        parent.len() < 4
            && rows.windows(2).all(|p| p[0].year <= p[1].year)
            && rows.iter().all(|r| r.year <= 2014),
        "search boundary"
    );
    let mut trials = Vec::new();
    let mut winner = None;
    for width in [2, 3] {
        // A penalty larger than the entire training set vetoes any training regression.
        let penalties: &[i32] = if lossless { &[100001] } else { &[4, 16] };
        for &penalty in penalties {
            for unique in [false, true] {
                let g = Gene {
                    width,
                    penalty,
                    unique,
                };
                let mut genome = parent.to_vec();
                genome.push(g);
                let (mut wins, mut losses) = (0i32, 0i32);
                for year in 2013..=2014 {
                    let cut = rows.partition_point(|r| r.year < year);
                    let end = rows.partition_point(|r| r.year <= year);
                    ensure!(cut > 0 && end > cut, "missing time fold");
                    let rules = fit(&rows[..cut], &genome);
                    for r in &rows[cut..end] {
                        let old = predict(&r.options, parent, &rules);
                        let new = predict(&r.options, &genome, &rules);
                        if old != new {
                            wins += i32::from(new as i32 == r.label);
                            losses += i32::from(old as i32 == r.label);
                        }
                    }
                }
                // Search can explore tradeoffs. Only the independent gate can accept.
                let net = wins - 4 * losses;
                trials.push((g, wins, losses));
                if winner.as_ref().is_none_or(|(v, _)| net > *v) {
                    winner = Some((net, genome));
                }
            }
        }
    }
    let (utility, genome) = winner.unwrap();
    Ok(serde_json::json!({"genome":genome,"utility":utility,"trials":trials}))
}

fn main() -> Result<()> {
    let mut raw = Vec::new();
    io::stdin().take(16000001).read_to_end(&mut raw)?;
    ensure!(raw.len() <= 16000000, "oversize");
    let req: Request = serde_json::from_slice(&raw)?;
    let out = io::stdout().lock();
    match req {
        Request::Search {
            train,
            parent,
            lossless,
        } => serde_json::to_writer(out, &search(&train, &parent, lossless)?)?,
        Request::Fit {
            train,
            genome,
            queries,
        } => {
            validate(&train, &genome)?;
            ensure!(
                !queries.is_empty() && queries.len() <= 100000 && queries.iter().all(|q| valid(q)),
                "queries"
            );
            let rules = fit(&train, &genome);
            let predictions = queries
                .iter()
                .map(|q| predict(q, &genome, &rules))
                .collect();
            serde_json::to_writer(out, &Fit { rules, predictions })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ambiguity_falls_back() {
        assert_eq!(apply(&[1, 3, 3], 3, true, 0), 0);
        assert_eq!(apply(&[1, 3, 3], 3, false, 0), 1);
        assert_eq!(apply(&[1, 3, 0], 3, true, 0), 1);
        assert_eq!(apply(&[1, 3], 0, true, 1), 1);
    }
    #[test]
    fn fit_learns_and_freezes_parent() {
        let rows = [Row {
            year: 2012,
            options: vec![1, 3],
            label: 1,
        }];
        assert_eq!(fit(&rows, &[ROOT]), vec![2]);
        assert_eq!(
            fit(
                &rows,
                &[
                    ROOT,
                    Gene {
                        width: 2,
                        penalty: 4,
                        unique: true
                    }
                ]
            ),
            vec![2, 0]
        );
        assert!(search(&rows, &[ROOT], false).is_err());
        assert!(validate(&rows, &[]).is_err());
    }
    #[test]
    fn training_veto_rejects_a_net_gain_with_one_loss() {
        let rows: Vec<_> = (0..12)
            .map(|i| Row {
                year: 2013,
                // Only the added rule may see the filing type bit.
                options: vec![0, 4096],
                label: if i == 0 { 0 } else { 1 },
            })
            .collect();
        let mut gene = Gene {
            width: 2,
            penalty: 4,
            unique: false,
        };
        assert_eq!(fit(&rows, &[ROOT, gene]), vec![0, 4096]);
        gene.penalty = 100001;
        assert_eq!(fit(&rows, &[ROOT, gene]), vec![0, 0]);
    }
    #[test]
    fn reject_labeled_queries_and_future_training() {
        assert!(
            serde_json::from_str::<Request>(
                r#"{"mode":"Fit","train":[],"genome":[],"queries":[[0,1]],"labels":[1]}"#
            )
            .is_err()
        );
        assert!(
            validate(
                &[Row {
                    year: 2016,
                    options: vec![2, 1],
                    label: 0
                }],
                &[ROOT]
            )
            .is_err()
        );
        assert!(!valid(&[0, 32768]));
    }
}
