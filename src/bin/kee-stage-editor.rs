//! Rewrite a stage-local proposal generator from settled paired practice.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, Read};

type Gain = [i64; 2];
type Rule = [usize; 6];
type Scores = [[[Gain; 2]; 5]; 6];
type Program = [[usize; 3]; 6];

#[derive(Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum Job {
    Generate {
        rule: Rule,
        diagnosis: [[Gain; 6]; 2],
    },
    Revise {
        rule: Rule,
        scores: Box<Scores>,
    },
}

fn generate(rule: Rule, diagnosis: [[Gain; 6]; 2]) -> Result<[Program; 6]> {
    ensure!(rule.iter().all(|&j| j < 5), "invalid generator");
    Ok(std::array::from_fn(|i| {
        let failed = diagnosis.iter().any(|d| d[i].iter().any(|&gain| gain < 0));
        let mut seed = [[0, 1, 2]; 6];
        seed[i] = match rule[i] {
            0 => [0, 1, if failed { 1 } else { 3 }],
            1 => [0, 1, if failed { 3 } else { 1 }],
            2 => [0, if failed { 2 } else { 0 }, 2],
            3 => [0, if failed { 0 } else { 2 }, 2],
            _ => [if i == 0 || failed { 1 } else { 2 }, 1, 2],
        };
        seed
    }))
}

fn revise(rule: Rule, scores: &Scores) -> Result<Rule> {
    ensure!(rule.iter().all(|&j| j < 5), "invalid generator");
    let mut candidates = Vec::new();
    for (i, stage) in scores.iter().enumerate() {
        let old = stage[rule[i]];
        // Protect stages with a strict win in both windows.
        if old.iter().flatten().all(|&v| v > 0) {
            continue;
        }
        for (j, alt) in stage.iter().enumerate() {
            let delta: [i128; 2] = std::array::from_fn(|k| {
                (0..2)
                    .map(|s| i128::from(alt[s][k]) - i128::from(old[s][k]))
                    .sum()
            });
            if (0..2).all(|k| delta[k] > 0 && alt[1][k] >= old[1][k]) {
                candidates.push((std::cmp::Reverse(delta), i, j));
            }
        }
    }
    candidates.sort();
    let mut new = rule;
    let mut count = 0;
    for (_, i, j) in candidates {
        if new[i] == rule[i] {
            new[i] = j;
            count += 1;
            if count == 2 {
                break;
            }
        }
    }
    Ok(new)
}

fn run(job: Job) -> Result<Value> {
    Ok(match job {
        Job::Generate { rule, diagnosis } => json!(generate(rule, diagnosis)?),
        Job::Revise { rule, scores } => json!(revise(rule, &scores)?),
    })
}

fn main() -> Result<()> {
    let mut input = Vec::new();
    io::stdin().take(16385).read_to_end(&mut input)?;
    ensure!(input.len() <= 16384, "oversize");
    serde_json::to_writer(io::stdout(), &run(serde_json::from_slice(&input)?)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn failure_changes_rate_and_conditioning() {
        let mut d = [[[1, 1]; 6]; 2];
        d[1][3][0] = -1;
        let seeds = generate([0; 6], d).unwrap();
        assert_eq!(seeds[3][3], [0, 1, 1]);
        assert_eq!(seeds[2][2], [0, 1, 3]);
        assert_eq!(generate([4; 6], d).unwrap()[0][0], [1, 1, 2]);
        assert!(generate([5; 6], d).is_err());
    }
    #[test]
    fn cap_ties_protection_and_late_regression() {
        let mut s = [[[[0; 2]; 2]; 5]; 6];
        for row in &mut s {
            row[1] = [[3, 4]; 2];
        }
        s[0][0] = [[1, 1]; 2];
        s[1][1][1][0] = -1;
        s[2][2] = s[2][1];
        assert_eq!(revise([0; 6], &s).unwrap(), [0, 0, 1, 1, 0, 0]);
    }
    #[test]
    fn preserves_rule_without_joint_evidence() {
        let mut s = [[[[0; 2]; 2]; 5]; 6];
        s[0][1] = [[i64::MAX, 0]; 2];
        assert_eq!(revise([0; 6], &s).unwrap(), [0; 6]);
        s[0][1][0][1] = 1;
        assert_eq!(revise([0; 6], &s).unwrap(), [1, 0, 0, 0, 0, 0]);
    }
}
