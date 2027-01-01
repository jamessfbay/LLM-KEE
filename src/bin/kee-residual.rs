//! Local compositional probability editor. No annual outcomes in this protocol.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    io::{self, Read},
};

const S: i64 = 100_000;
type X = [u32; 12];
type Op = [usize; 3]; // conditioning, shrinkage index, numerator over four
type Program = [Op; 6];
type Key = (u32, u32);
type Bin = (i64, i64);

#[derive(Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum Job {
    Fit {
        train: Vec<(X, u8)>,
        queries: Vec<X>,
        programs: Vec<Program>,
    },
    Expand {
        parent: Program,
        failures: [[i64; 6]; 2],
    },
}

fn valid(p: &Program) -> bool {
    p.iter()
        .all(|&[a, b, c]| a < 3 && b < 3 && (1..=3).contains(&c))
}

// Rewrite the least transferable stages first. Grow the mutation radius
// when both feedback folds regress. All six proposals have distinct syntax.
fn expand(parent: Program, failures: [[i64; 6]; 2]) -> Result<Vec<Program>> {
    ensure!(valid(&parent), "program");
    let mut order = [0, 1, 2, 3, 4, 5];
    order.sort_by_key(|&i| std::cmp::Reverse(failures[0][i].max(failures[1][i])));
    let mut out = vec![];
    for j in 0..6 {
        let mut p = parent;
        let axis = j / 2;
        let step = j % 2 + 1;
        for &i in &order {
            let base = usize::from(axis == 2);
            p[i][axis] = base + (p[i][axis] - base + step) % 3;
            if failures[0][i] <= 0 || failures[1][i] <= 0 {
                break;
            }
        }
        out.push(p);
    }
    Ok(out)
}

fn key(x: &X, field: usize, pivot: usize) -> Key {
    (x[field], if pivot == 12 { 0 } else { x[pivot] })
}

fn delta(sum: i64, n: i64, prior: i64, rate: i64) -> i64 {
    (sum * rate).div_euclid(4 * (n + prior))
}

// Both caches are scoped to one Fit request and one immutable panel.
// No target, fitted score or category index can cross a panel boundary.
#[derive(Clone)]
struct Stage {
    fitted: Vec<i64>,
    pred: Vec<i64>,
    winner: usize,
    trace: Value,
}
#[derive(Default)]
struct Workspace {
    groups: HashMap<(usize, usize), (Vec<u32>, usize)>,
    prefixes: HashMap<Vec<Op>, Stage>,
}
fn fit(train: &[(X, u8)], q: &[X], p: &Program, work: &mut Workspace) -> Result<Value> {
    ensure!(valid(p), "program");
    let mean = train.iter().map(|x| i64::from(x.1) * S).sum::<i64>() / train.len() as i64;
    let mut industry: HashMap<u32, Bin> = HashMap::new();
    for (x, y) in train {
        let b = industry.entry(x[0]).or_default();
        b.0 += i64::from(*y) * S;
        b.1 += 1;
    }
    let start = |x: &X| {
        let (s, n) = industry.get(&x[0]).copied().unwrap_or_default();
        (s + 32 * mean) / (n + 32)
    };
    let mut fitted: Vec<_> = train.iter().map(|r| start(&r.0)).collect();
    let mut pred: Vec<_> = q.iter().map(start).collect();
    let mut stages = vec![pred.clone()];
    let mut trace = vec![];
    let mut last = 0;
    for (depth, &[mode, index, numerator]) in p.iter().enumerate() {
        let prefix = &p[..=depth];
        if let Some(saved) = work.prefixes.get(prefix) {
            fitted.clone_from(&saved.fitted);
            pred.clone_from(&saved.pred);
            last = saved.winner;
            trace.push(saved.trace.clone());
            stages.push(pred.clone());
            continue;
        }
        let prior = [8, 32, 128][index];
        let rate = numerator as i64;
        let pivot = [12, 0, last][mode];
        let residual: Vec<_> = train
            .iter()
            .zip(&fitted)
            .map(|(row, z)| i64::from(row.1) * S - z)
            .collect();
        let mut best = i64::MIN;
        let mut winner = 0;
        let mut table = Vec::new();
        for field in 1..12 {
            let (groups, size) = work.groups.entry((field, pivot)).or_insert_with(|| {
                let mut map = HashMap::new();
                let mut groups = Vec::with_capacity(train.len() + q.len());
                for (x, _) in train {
                    let id = map.len() as u32;
                    groups.push(*map.entry(key(x, field, pivot)).or_insert(id));
                }
                // One empty bin for all unseen query values.
                let unseen = map.len() as u32;
                groups.extend(
                    q.iter()
                        .map(|x| *map.get(&key(x, field, pivot)).unwrap_or(&unseen)),
                );
                (groups, map.len() + 1)
            });
            let mut bins = vec![(0_i64, 0_i64); *size];
            for (&id, &r) in groups.iter().zip(&residual) {
                let e = &mut bins[id as usize];
                e.0 += r;
                e.1 += 1;
            }
            let gain = groups
                .iter()
                .zip(&residual)
                .map(|(&id, &r)| {
                    let (sum, n) = bins[id as usize];
                    let d = delta(sum - r, n - 1, prior, rate);
                    d * (2 * r - d)
                })
                .sum::<i64>();
            if gain > best {
                best = gain;
                winner = field;
                table = bins;
            }
        }
        let (groups, _) = &work.groups[&(winner, pivot)];
        for (&id, z) in groups.iter().zip(fitted.iter_mut().chain(&mut pred)) {
            let (sum, n) = table[id as usize];
            *z = (*z + delta(sum, n, prior, rate)).clamp(0, S);
        }
        let step = json!([winner, pivot, best]);
        work.prefixes.insert(
            prefix.to_vec(),
            Stage {
                fitted: fitted.clone(),
                pred: pred.clone(),
                winner,
                trace: step.clone(),
            },
        );
        trace.push(step);
        stages.push(pred.clone());
        last = winner;
    }
    Ok(json!({"trace":trace,"stages":stages}))
}

fn run(job: Job) -> Result<Value> {
    match job {
        Job::Expand { parent, failures } => Ok(json!(expand(parent, failures)?)),
        Job::Fit {
            train,
            queries,
            programs,
        } => {
            ensure!(
                (1..=100_000).contains(&train.len()) && train.iter().all(|r| r.1 <= 1),
                "training"
            );
            ensure!(
                (1..=20000).contains(&queries.len()) && (1..=8).contains(&programs.len()),
                "budget"
            );
            let mut work = Workspace::default();
            Ok(Value::Array(
                programs
                    .iter()
                    .map(|p| fit(&train, &queries, p, &mut work))
                    .collect::<Result<_>>()?,
            ))
        }
    }
}
fn main() -> Result<()> {
    let mut input = Vec::new();
    io::stdin().take(32_000_001).read_to_end(&mut input)?;
    ensure!(input.len() <= 32_000_000, "frame");
    println!("{}", run(serde_json::from_slice(&input)?)?);
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    const P: Program = [[0, 1, 2]; 6];
    #[test]
    fn mutation() {
        let mut f = [[0; 6]; 2];
        f[0][3] = 4;
        f[1][3] = 2;
        let children = expand(P, f).unwrap();
        assert_eq!(
            children
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            6
        );
        assert!(
            children
                .iter()
                .all(|p| valid(p) && p[3] != P[3] && p[0] != P[0] && p[1] == P[1])
        );
    }
    #[test]
    fn no_query_labels() {
        assert!(
            serde_json::from_str::<Job>(
                r#"{"kind":"Fit","train":[],"queries":[],"programs":[],"labels":[]}"#
            )
            .is_err()
        );
    }
    #[test]
    fn constant_and_unseen() {
        let out = fit(
            &[([0; 12], 0), ([1; 12], 1)],
            &[[2; 12]],
            &P,
            &mut Workspace::default(),
        )
        .unwrap();
        assert_eq!(out["stages"], json!(vec![[50000]; 7]));
    }
    #[test]
    fn shared_prefix_preserves_outputs() {
        let data: Vec<_> = (0..60)
            .map(|i| ([i % 7; 12], u8::from(i % 7 == 2)))
            .collect();
        let mut work = Workspace::default();
        let mut child = P;
        child[5] = [2, 0, 3];
        let q = [[0; 12], [2; 12], [8; 12]];
        let first = fit(&data, &q, &P, &mut work).unwrap();
        let next = fit(&data, &q, &child, &mut work).unwrap();
        assert_eq!(work.prefixes.len(), 7);
        assert_eq!(
            next,
            fit(&data, &q, &child, &mut Workspace::default()).unwrap()
        );
        assert_eq!(first, fit(&data, &q, &P, &mut work).unwrap());
    }
    #[test]
    fn bounds() {
        assert!(expand([[3, 1, 1]; 6], [[0; 6]; 2]).is_err());
        assert_eq!(delta(-1, 1, 32, 1), -1);
    }
}
