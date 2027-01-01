//! Offline editor. The same bounded rank program chooses task updates and
//! ranks changes to the editor itself. It cannot alter the admission test.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    io::{self, Read},
};

type X = [u32; 12];
type Gain = [i64; 2];
type Program = [u16; 6];
#[cfg(test)]
const SEED: Program = [0, 1, 0, 0, 0, 0];
const SCALE: i64 = 100_000;
const ACTIONS: usize = 67;

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Predict {
        train: Vec<(X, u8)>,
        queries: Vec<X>,
        actions: Vec<usize>,
    },
    Revise {
        history: Vec<Vec<Gain>>,
        program: Program,
        outer: Program,
        paired: bool,
    },
}

// 0 is the industry prior. Alternate between field-only and within-industry
// estimates for each field. Each has a 1/4, 1/2 and 3/4 update.
fn key(x: &X, j: usize) -> (u32, u32) {
    if j == 0 {
        (x[0], 0)
    } else {
        (x[j.div_ceil(2)], if j % 2 == 1 { 0 } else { x[0] })
    }
}

fn predict(train: &[(X, u8)], queries: &[X], actions: &[usize]) -> Result<Value> {
    ensure!(
        (1..=50000).contains(&train.len()) && (1..=20000).contains(&queries.len()),
        "size"
    );
    ensure!(
        !actions.is_empty()
            && actions.len() <= ACTIONS
            && actions.iter().all(|&a| a < ACTIONS)
            && actions.windows(2).all(|w| w[0] < w[1]),
        "actions"
    );
    let mut active = [false; 23];
    active[0] = true;
    for a in actions {
        active[a.div_ceil(3)] = true;
    }
    let mut tables: Vec<HashMap<_, (i64, i64)>> = vec![HashMap::new(); 23];
    let mut positive = 0;
    for (x, y) in train {
        ensure!(*y <= 1, "target");
        positive += i64::from(*y);
        for (j, table) in tables.iter_mut().enumerate() {
            if active[j] {
                let bin = table.entry(key(x, j)).or_default();
                bin.0 += i64::from(*y);
                bin.1 += 1;
            }
        }
    }
    let mean = positive * SCALE / train.len() as i64;
    let mut scores = vec![Vec::with_capacity(queries.len()); actions.len()];
    for x in queries {
        let estimate = |j: usize, prior: i64| {
            let (s, n) = tables[j].get(&key(x, j)).copied().unwrap_or_default();
            (s * SCALE + 32 * prior) / (n + 32)
        };
        let base = estimate(0, mean);
        for (&a, row) in actions.iter().zip(&mut scores) {
            let j = a.div_ceil(3);
            let w = if a == 0 { 0 } else { ((a - 1) % 3 + 1) as i64 };
            let proposed = if j == 0 { base } else { estimate(j, base) };
            row.push(((4 - w) * base + w * proposed + 2) / 4);
        }
    }
    Ok(json!({"scores":scores,"tables":active.iter().filter(|&&v|v).count()}))
}

fn summarize(values: impl Iterator<Item = Gain>) -> [i64; 6] {
    let mut out = [0, 0, i64::MAX, i64::MAX, 0, 0];
    for pair in values {
        for i in 0..2 {
            out[i] += pair[i];
            out[i + 2] = out[i + 2].min(pair[i]);
            out[i + 4] = pair[i];
        }
    }
    out
}

// Ordinal comparisons make the same instructions usable at either level.
fn ranks(rule: Program, rows: &[[i64; 6]]) -> Vec<i64> {
    rows.iter()
        .map(|a| {
            rows.iter()
                .map(|b| {
                    (0..6)
                        .map(|i| i64::from(rule[i]) * (a[i].cmp(&b[i]) as i64))
                        .sum::<i64>()
                })
                .sum()
        })
        .collect()
}
fn pick(rule: Program, rows: &[[i64; 6]]) -> usize {
    let scores = ranks(rule, rows);
    (0..rows.len())
        .max_by_key(|&i| (scores[i], std::cmp::Reverse(i)))
        .unwrap()
}
fn revise(
    history: Vec<Vec<Gain>>,
    program: Program,
    outer: Program,
    paired: bool,
) -> Result<Value> {
    ensure!(
        history.len() == 6
            && history.iter().all(|v| v.len() == ACTIONS
                && v[0] == [0, 0]
                && v.iter()
                    .flatten()
                    .all(|x| x.unsigned_abs() <= 1_000_000_000_000)),
        "history"
    );
    ensure!(
        (1..=64).contains(&outer.iter().map(|&w| u32::from(w)).sum::<u32>()),
        "outer program"
    );
    let mass = program.iter().map(|&w| u32::from(w)).sum::<u32>();
    ensure!((1..=64).contains(&mass), "program");
    // One new term outweighs the entire inherited program on a single
    // pairwise comparison. Old terms still resolve disagreements and ties.
    let mut variants = vec![program];
    for j in 0..6 {
        let mut rule = program;
        if paired {
            // After a stall, combine opposite metrics on adjacent time scales.
            rule[j] += 1;
            rule[(2 * ((j / 2 + 1) % 3)) + (1 - j % 2)] += 1;
        } else {
            rule[j] += mass as u16 + 1;
        }
        variants.push(rule);
    }
    let menus: Vec<Vec<_>> = (2..=6)
        .map(|end| {
            (0..ACTIONS)
                .map(|a| summarize(history[end - 2..end].iter().map(|r| r[a])))
                .collect()
        })
        .collect();
    let paths: Vec<Vec<_>> = variants
        .iter()
        .map(|&rule| menus.iter().map(|m| pick(rule, m)).collect())
        .collect();
    let outcomes: Vec<_> = paths
        .iter()
        .map(|path| summarize((0..4).map(|i| history[i + 2][path[i]])))
        .collect();
    let points = ranks(outer, &outcomes);
    let chosen = (1..variants.len())
        .filter(|&i| outcomes[i][0] > outcomes[0][0] && outcomes[i][1] > outcomes[0][1])
        .max_by_key(|&i| (points[i], std::cmp::Reverse(i)))
        .unwrap_or(0);
    Ok(
        json!({"variants":variants,"paths":paths,"outcomes":outcomes,"points":points,
              "chosen":chosen,"next":variants[chosen],"action":paths[chosen][4],"parent_action":paths[0][4]}),
    )
}
fn main() -> Result<()> {
    let mut buf = Vec::new();
    io::stdin().lock().take(16_000_001).read_to_end(&mut buf)?;
    ensure!(buf.len() <= 16_000_000, "oversize");
    let response = match serde_json::from_slice(&buf)? {
        Request::Predict {
            train,
            queries,
            actions,
        } => predict(&train, &queries, &actions)?,
        Request::Revise {
            history,
            program,
            outer,
            paired,
        } => revise(history, program, outer, paired)?,
    };
    serde_json::to_writer(io::stdout().lock(), &response)?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_bad_inputs() {
        assert!(predict(&[([0; 12], 2)], &[[0; 12]], &[0]).is_err());
        assert!(predict(&[([0; 12], 1)], &[[0; 12]], &[2, 2]).is_err());
        assert!(revise(vec![vec![[0, 0]; 67]; 5], SEED, SEED, false).is_err());
        assert!(revise(vec![vec![[0, 0]; 67]; 6], [0; 6], SEED, false).is_err());
        assert!(
            serde_json::from_str::<Request>(
                r#"{"kind":"predict","train":[],"queries":[],"actions":[],"labels":[]}"#
            )
            .is_err()
        );
    }
    #[test]
    fn hold_and_stable_ties() {
        let r = revise(vec![vec![[0, 0]; 67]; 6], SEED, SEED, false).unwrap();
        assert_eq!(r["chosen"], 0);
        assert_eq!(r["action"], 0);
    }
    #[test]
    fn current_result_is_not_used_to_choose_current_action() {
        let mut h = vec![vec![[0, 0]; 67]; 6];
        let before = revise(h.clone(), SEED, SEED, false).unwrap();
        h[5][3] = [300, 1000];
        let after = revise(h, SEED, SEED, false).unwrap();
        for j in 0..7 {
            assert_eq!(before["paths"][j][3], after["paths"][j][3]);
            assert_eq!(after["paths"][j][4], 3);
        }
    }
    #[test]
    fn unseen_uses_prior() {
        let r = predict(&[([0; 12], 1), ([1; 12], 0)], &[[9; 12]], &[0, 1, 66]).unwrap();
        assert_eq!(r["scores"], json!([[50000], [50000], [50000]]));
    }
}
