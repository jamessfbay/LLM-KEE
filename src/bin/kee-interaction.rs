//! Rank feasible pairs using the exact quadratic cross term of an additive forecast.
//! Only the first practice window is available here. No observed combined outcomes.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::io::{self, Read};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    scores: [Vec<i64>; 7],
    gains: [[i64; 2]; 6],
    allowed: Vec<[usize; 2]>,
    prior: Vec<i32>,
}

fn choose(r: Input) -> Result<Value> {
    let n = r.scores[0].len();
    ensure!(
        n > 0
            && n <= 100_000
            && r.scores
                .iter()
                .all(|v| v.len() == n && v.iter().all(|x| (0..=100_000).contains(x))),
        "scores"
    );
    ensure!(
        !r.allowed.is_empty() && r.allowed.len() <= 15 && r.prior.len() == r.allowed.len(),
        "pairs"
    );
    let mut used = BTreeSet::new();
    let mut terms = vec![];
    let mut metrics = vec![];
    for &[a, b] in &r.allowed {
        ensure!(a < b && b < 6 && used.insert([a, b]), "indices");
        let cross: i128 = (0..n)
            .map(|k| {
                let d = |i: usize| i128::from(r.scores[i + 1][k] - r.scores[0][k]);
                -2 * d(a) * d(b)
            })
            .sum();
        terms.push(cross);
        metrics.push([0, 1].map(|i| i128::from(r.gains[a][i]) + i128::from(r.gains[b][i])));
    }
    let rank = |use_interaction: bool| {
        let points: Vec<_> = metrics
            .iter()
            .zip(&terms)
            .map(|(m, c)| [m[0], m[1] + if use_interaction { *c } else { 0 }])
            .collect();
        let best = (0..points.len())
            .max_by_key(|&i| {
                // Maximize the weaker ordinal, then total rank and inherited preference.
                let [a, b] =
                    [0, 1].map(|k| points.iter().filter(|row| row[k] < points[i][k]).count());
                (a.min(b), a + b, r.prior[i], std::cmp::Reverse(r.allowed[i]))
            })
            .unwrap();
        r.allowed[best]
    };
    Ok(json!({"additive":rank(false),"interaction":rank(true),"terms":terms}))
}

fn main() -> Result<()> {
    let mut buf = vec![];
    io::stdin().take(6000001).read_to_end(&mut buf)?;
    ensure!(buf.len() <= 6000000, "size");
    serde_json::to_writer(io::stdout(), &choose(serde_json::from_slice(&buf)?)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn opposing_residuals() {
        let mut r = Input {
            scores: [10, 11, 12, 9, 10, 10, 10].map(|s| vec![s]),
            gains: [[0, 0]; 6],
            allowed: vec![[0, 1], [0, 2]],
            prior: vec![1, 0],
        };
        let out = choose(Input {
            scores: r.scores.clone(),
            allowed: r.allowed.clone(),
            prior: r.prior.clone(),
            gains: r.gains,
        })
        .unwrap();
        assert_eq!(
            out,
            json!({"additive":[0,1],"interaction":[0,2],"terms":[-4,2]})
        );
        r.allowed[1] = [0, 1];
        assert!(choose(r).is_err());
    }
}
