//! Offline, bounded rule search. No evaluation labels or external capabilities.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, Read};

const D: usize = 7;
type Weights = [i64; D];
type Row = (u8, i64);

#[derive(Deserialize)]
#[serde(deny_unknown_fields, tag = "kind", rename_all = "snake_case")]
enum Job {
    Fit {
        train: Vec<Row>,
        valid: Vec<Row>,
        order: Vec<u8>,
        divisor: usize,
    },
    Rank {
        bits: Vec<u8>,
        weights: Weights,
        divisor: usize,
    },
}

fn fit(train: &[Row]) -> Weights {
    std::array::from_fn(|k| {
        let mut count = [0i64; 2];
        let mut sum = [0i64; 2];
        for &(bits, y) in train {
            let i = ((bits >> k) & 1) as usize;
            count[i] += 1;
            sum[i] += y;
        }
        if count[0].min(count[1]) < 30 {
            return 0;
        }
        sum[1] / count[1] - sum[0] / count[0]
    })
}

fn rank(bits: &[u8], weights: Weights, divisor: usize) -> Result<Vec<usize>> {
    ensure!(
        matches!(divisor, 5 | 10) && (divisor..=100_000).contains(&bits.len()),
        "capacity"
    );
    ensure!(
        bits.iter().all(|x| *x < 128) && weights.iter().all(|w| w.unsigned_abs() <= 2_000_000_000),
        "inputs"
    );
    let scores: Vec<i64> = bits
        .iter()
        .map(|x| {
            weights
                .iter()
                .enumerate()
                .filter(|(i, _)| x & (1 << i) != 0)
                .map(|(_, w)| *w)
                .sum()
        })
        .collect();
    let mut ids: Vec<_> = (0..bits.len()).collect();
    ids.sort_unstable_by_key(|&i| (-scores[i], i));
    ids.truncate(bits.len() / divisor);
    Ok(ids)
}

fn solve(job: Job) -> Result<Value> {
    match job {
        Job::Rank {
            bits,
            weights,
            divisor,
        } => Ok(json!(rank(&bits, weights, divisor)?)),
        Job::Fit {
            train,
            valid,
            order,
            divisor,
        } => {
            ensure!(
                (60..=100_000).contains(&train.len()) && (1..=127).contains(&order.len()),
                "size"
            );
            let mut seen = [false; 128];
            for &mask in &order {
                ensure!(
                    (1..128).contains(&mask) && !seen[mask as usize],
                    "duplicate or invalid rule"
                );
                seen[mask as usize] = true;
            }
            ensure!(
                train
                    .iter()
                    .chain(&valid)
                    .all(|&(x, y)| x < 128 && y.unsigned_abs() <= 1_000_000_000),
                "invalid row"
            );
            let learned = fit(&train);
            let bits: Vec<_> = valid.iter().map(|x| x.0).collect();
            let mut trials = vec![];
            let mut winner = 0;
            let mut best = i64::MIN;
            for (i, mask) in order.into_iter().enumerate() {
                let weights: Weights =
                    std::array::from_fn(|k| if mask & (1 << k) != 0 { learned[k] } else { 0 });
                let picks = rank(&bits, weights, divisor)?;
                let total: i64 = picks.iter().map(|&j| valid[j].1).sum();
                if total > best {
                    best = total;
                    winner = i;
                }
                trials.push(json!({"mask":mask,"weights":weights,"total":total,"winner":winner}));
            }
            Ok(json!(trials))
        }
    }
}

fn main() -> Result<()> {
    let mut buf = vec![];
    io::stdin().take(6_000_001).read_to_end(&mut buf)?;
    ensure!(buf.len() <= 6_000_000, "size");
    serde_json::to_writer(io::stdout(), &solve(serde_json::from_slice(&buf)?)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_future() {
        assert!(
            serde_json::from_value::<Job>(
                json!({"kind":"rank","bits":[],"weights":[0,0,0,0,0,0,0],"divisor":5,"test":[]})
            )
            .is_err()
        );
    }
    #[test]
    fn fixed_capacity() {
        let mut x = vec![0; 23];
        x[20] = 1;
        assert_eq!(rank(&x, [10; D], 10).unwrap(), vec![20, 0]);
        assert!(rank(&x, [i64::MIN; D], 5).is_err());
    }
    #[test]
    fn training_only() {
        let mut train = vec![(0, 10); 30];
        train.extend(vec![(1, -5); 30]);
        assert_eq!(fit(&train), [-15, 0, 0, 0, 0, 0, 0]);
        let sample = |order| Job::Fit {
            train: train.clone(),
            valid: train.clone(),
            order,
            divisor: 5,
        };
        assert!(solve(sample(vec![1, 1])).is_err());
        assert_eq!(
            solve(sample(vec![1, 2])).unwrap()[0],
            solve(sample(vec![1])).unwrap()[0]
        );
    }
}
