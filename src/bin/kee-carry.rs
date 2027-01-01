//! Bounded inheritance of a sequence of residual programs. No evaluation labels.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, Read};

type Program = [[u8; 3]; 6];
type Lineage = Vec<Program>;
type Stages = [Vec<i64>; 7];

#[derive(Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum Job {
    Combine {
        quarters: i64,
        members: Vec<Stages>,
        edits: Vec<Stages>,
    },
    Advance {
        quarters: i64,
        parent: Lineage,
        edits: [Program; 6],
        gains: [[i64; 2]; 7],
    },
}

fn mix(a: &Stages, b: &Stages, q: i64) -> Stages {
    std::array::from_fn(|i| {
        a[i].iter()
            .zip(&b[i])
            .map(|(x, y)| ((4 - q) * x + q * y + 2) / 4)
            .collect()
    })
}

fn step(job: Job) -> Result<Value> {
    match job {
        Job::Combine {
            quarters: q,
            members,
            edits,
        } => {
            ensure!(
                (1..=4).contains(&q)
                    && (1..=4).contains(&members.len())
                    && matches!(edits.len(), 0 | 1 | 6),
                "limits"
            );
            let n = members[0][0].len();
            ensure!((1..=20000).contains(&n), "rows");
            for stages in members.iter().chain(&edits) {
                ensure!(
                    stages[0] == members[0][0]
                        && stages
                            .iter()
                            .all(|v| v.len() == n && v.iter().all(|&x| (0..=100000).contains(&x))),
                    "inconsistent start, shape or range"
                );
            }
            let parent = members.into_iter().reduce(|a, b| mix(&a, &b, q)).unwrap();
            let mut result = vec![];
            for edit in &edits {
                result.push(mix(&parent, edit, q));
            }
            Ok(json!({"parent":parent,"children":result}))
        }
        Job::Advance {
            quarters: q,
            mut parent,
            edits,
            gains,
        } => {
            ensure!(
                (1..=4).contains(&q) && (1..=3).contains(&parent.len()) && gains[0] == [0, 0],
                "transition"
            );
            for program in parent.iter().chain(&edits) {
                ensure!(
                    program
                        .iter()
                        .all(|&[m, a, r]| m < 3 && a < 3 && (1..=3).contains(&r)),
                    "program"
                );
            }
            let mut selected = 0;
            for i in 1..=6 {
                ensure!(
                    edits[i - 1] != *parent.last().unwrap()
                        && !edits[..i - 1].contains(&edits[i - 1]),
                    "repeated edit"
                );
                if gains[i][0] > 0 && gains[i][1] > 0 && gains[i] > gains[selected] {
                    selected = i;
                }
            }
            if selected != 0 {
                if q == 4 {
                    parent.clear();
                }
                parent.push(edits[selected - 1]);
            }
            Ok(json!({"selected":selected,"lineage":parent}))
        }
    }
}

fn main() -> Result<()> {
    let mut input = Vec::new();
    io::stdin().take(16_000_001).read_to_end(&mut input)?;
    ensure!(input.len() <= 16_000_000, "frame");
    println!("{}", step(serde_json::from_slice(&input)?)?);
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn stages(v: i64) -> Stages {
        std::array::from_fn(|i| vec![if i == 0 { 0 } else { v }])
    }
    #[test]
    fn inherited_scores() {
        let result = step(Job::Combine {
            quarters: 2,
            members: vec![stages(12), stages(20), stages(40)],
            edits: vec![stages(80)],
        })
        .unwrap();
        assert_eq!(result["parent"][6][0], 28);
        assert_eq!(result["children"][0][6][0], 54);
    }
    #[test]
    fn bad_frames() {
        let mut altered = stages(3);
        altered[0][0] = 2;
        for wrong in [altered, stages(-1), stages(100001)] {
            assert!(
                step(Job::Combine {
                    quarters: 2,
                    members: vec![stages(1)],
                    edits: vec![wrong]
                })
                .is_err()
            );
        }
        assert!(
            serde_json::from_str::<Job>(
                r#"{"kind":"Combine","members":[],"quarters":2,"edits":[],"labels":[]}"#
            )
            .is_err()
        );
    }
    #[test]
    fn strict_lineage() {
        let base = [[0, 1, 2]; 6];
        let edits = std::array::from_fn(|i| {
            let mut p = base;
            p[i][0] = 1;
            p
        });
        let run = |quarters, gains| {
            step(Job::Advance {
                quarters,
                parent: vec![base],
                edits,
                gains,
            })
            .unwrap()
        };
        assert_eq!(run(1, [[0, 0]; 7])["lineage"], json!([base]));
        let gains = [[0, 0], [0, 9], [9, -1], [2, 3], [2, 3], [1, 8], [0, 0]];
        assert_eq!(run(2, gains)["lineage"], json!([base, edits[2]]));
        assert_eq!(run(4, gains)["lineage"], json!([edits[2]]));
    }
}
