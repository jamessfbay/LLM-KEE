//! Rank qualified crossovers without changing the unweighted admission test.
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::io::{self, Read};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Contest {
    early: Vec<[i64; 2]>,
    late: Vec<[i64; 2]>,
    incumbent: [i64; 2],
    eligible: Vec<bool>,
    guard: bool,
}

fn select(c: &Contest, weight: i128) -> Result<Option<usize>> {
    let n = c.early.len();
    ensure!(
        (1..=8).contains(&n) && c.late.len() == n && c.eligible.len() == n,
        "invalid coverage"
    );
    ensure!(
        c.incumbent == [0, 0] || c.incumbent.iter().all(|v| *v > 0),
        "invalid incumbent"
    );
    let mut scores = Vec::<[i128; 2]>::new();
    for i in 0..n {
        let eligible = (0..2).all(|k| {
            i128::from(c.early[i][k]) + i128::from(c.late[i][k]) > i128::from(c.incumbent[k])
        });
        ensure!(eligible == c.eligible[i], "admission mismatch");
        scores.push(std::array::from_fn(|k| {
            i128::from(c.early[i][k]) + weight * i128::from(c.late[i][k])
        }));
    }
    let mut best: Option<usize> = None;
    for stop in [1, 2, 4, 8] {
        let leader = (0..stop.min(n))
            .rev()
            .filter(|&i| c.eligible[i])
            .max_by_key(|&i| scores[i]);
        if let Some(i) = leader
            && (!c.guard || best.is_none_or(|j| (0..2).all(|k| scores[i][k] > scores[j][k])))
        {
            best = Some(i);
        }
    }
    Ok(best)
}

fn main() -> Result<()> {
    let mut bytes = Vec::new();
    io::stdin().take(4097).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 4096, "oversize");
    let c: Contest = serde_json::from_slice(&bytes)?;
    serde_json::to_writer(io::stdout(), &[select(&c, 1)?, select(&c, 2)?])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn contest() -> Contest {
        Contest {
            early: vec![[5, 2], [-1, 2], [-7, -7]],
            late: vec![[1, 2], [6, 4], [7, 10]],
            eligible: vec![true, true, false],
            incumbent: [0, 0],
            guard: true,
        }
    }
    #[test]
    fn late_feedback_only_changes_ranking() {
        let mut c = contest();
        assert_eq!(select(&c, 1).unwrap(), Some(0));
        assert_eq!(select(&c, 2).unwrap(), Some(1));
        c.eligible[2] = true;
        assert!(select(&c, 2).is_err());
    }
    #[test]
    fn strict_incumbent_and_complete_coverage() {
        let mut c = contest();
        c.incumbent = [5, 4];
        c.eligible.fill(false);
        assert_eq!(select(&c, 2).unwrap(), None);
        c.late.pop();
        assert!(select(&c, 1).is_err());
    }
    #[test]
    fn wide_arithmetic_and_earliest_tie() {
        let mut c = contest();
        c.guard = false;
        c.early.fill([i64::MAX; 2]);
        c.late.fill([i64::MAX; 2]);
        c.eligible.fill(true);
        assert_eq!(select(&c, 2).unwrap(), Some(0));
    }
}
