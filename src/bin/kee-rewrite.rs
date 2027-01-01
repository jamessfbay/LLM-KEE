//! Budgeted residual-program proposals from matured development feedback only.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::{
    cmp::Reverse,
    io::{self, Read},
};

type Program = [[u8; 3]; 6];
type Pair = [i64; 2];
#[derive(Debug, Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Spread,
    Credit,
    Cross,
}
#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Round {
    parent: Program,
    edits: [Program; 6],
    gains: [Pair; 6],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    mode: Mode,
    parent: Program,
    losses: [[Pair; 6]; 2],
    history: Vec<Round>,
}

fn valid(p: &Program) -> bool {
    p.iter()
        .all(|&[m, b, r]| m < 3 && b < 3 && (1..=3).contains(&r))
}

fn canonical(mut p: Program) -> Program {
    // The previous field at stage zero is always industry.
    if p[0][0] == 2 {
        p[0][0] = 1;
    }
    p
}

fn propose(req: &Request) -> Result<Vec<Program>> {
    let p = req.parent;
    ensure!(req.history.len() <= 2 && valid(&p), "invalid request");
    // Estimate transferable credit for assigning a particular setting, across
    // positions. One setting earns credit only on a single-coordinate edit.
    let mut tally = [[(0_i32, 0_i32); 4]; 3];
    for row in &req.history {
        ensure!(valid(&row.parent), "invalid parent");
        for (edit, [h, b]) in row.edits.iter().zip(row.gains) {
            ensure!(valid(edit), "invalid edit");
            let mut changed = vec![];
            for (new, old) in edit.iter().zip(row.parent) {
                for j in 0..3 {
                    if new[j] != old[j] {
                        changed.push((j, new[j] as usize));
                    }
                }
            }
            if let &[(j, v)] = changed.as_slice() {
                let stats = &mut tally[j][v];
                stats.0 += if h > 0 && b > 0 {
                    1
                } else if h <= 0 && b <= 0 {
                    -1
                } else {
                    0
                };
                stats.1 += 1;
            }
        }
    }
    let mut risk = [0_i32; 6];
    for fold in req.losses {
        for (i, a) in fold.iter().enumerate() {
            for b in fold {
                for k in 0..2 {
                    risk[i] += i32::from(a[k] > b[k]);
                }
            }
        }
    }
    let mut pool = vec![];
    for (i, op) in p.iter().enumerate() {
        for (axis, &old) in op.iter().enumerate() {
            for shift in 1..=2 {
                let first = u8::from(axis == 2);
                let value = first + (old - first + shift) % 3;
                let mut variant = p;
                variant[i][axis] = value;
                if i == 0 && axis == 0 && value == 2 {
                    continue;
                }
                let (wins, n) = tally[axis][usize::from(value)];
                let credit = if req.mode == Mode::Spread {
                    0
                } else {
                    8 * wins / (n + 2)
                };
                pool.push((Reverse(risk[i] + credit), Reverse(i), axis, shift, variant));
            }
        }
    }
    pool.sort();
    let mut result = Vec::new();
    let mut add = |edit: Program| {
        if canonical(edit) == canonical(p)
            || result.iter().any(|e| canonical(*e) == canonical(edit))
        {
            return false;
        }
        result.push(edit);
        true
    };
    let mut used = 0;
    if req.mode == Mode::Cross
        && let Some(last) = req.history.last()
    {
        // Crossover consumes proposal slots, including previously rejected parents.
        let best = |axis: usize| {
            (0..6)
                .filter(|&j| last.gains[j][axis] > 0)
                .max_by_key(|&j| (last.gains[j][axis], last.gains[j][1 - axis], Reverse(j)))
                .map(|j| last.edits[j])
        };
        if let (Some(a), Some(b)) = (best(0), best(1))
            && a != b
        {
            for (x, y) in [(a, b), (b, a)] {
                let child =
                    std::array::from_fn(|i| if x[i] != last.parent[i] { x[i] } else { y[i] });
                if add(child) {
                    used += 1;
                }
            }
        }
    }
    let mut depth = [0; 6];
    let mut axes = [0; 3];
    for (_, Reverse(i), axis, _, child) in pool {
        if depth[i] < 2 && axes[axis] < 2 && add(child) {
            used += 1;
            depth[i] += 1;
            axes[axis] += 1;
            if used == 6 {
                break;
            }
        }
    }
    ensure!(used == 6, "insufficient unique programs");
    Ok(result)
}
fn main() -> Result<()> {
    let mut raw = Vec::new();
    io::stdin().take(32769).read_to_end(&mut raw)?;
    ensure!(raw.len() <= 32768, "request size");
    println!("{}", json!(propose(&serde_json::from_slice(&raw)?)?));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const BASE: Program = [[0, 1, 2]; 6];
    fn sample() -> Request {
        Request {
            mode: Mode::Spread,
            parent: BASE,
            losses: [[[0, 0]; 6]; 2],
            history: vec![],
        }
    }
    #[test]
    fn diversify() {
        for m in 0..3 {
            let mut request = sample();
            request.parent[0][0] = m;
            request.losses[0][0] = [1, 1];
            let pool = propose(&request).unwrap();
            for (j, p) in pool.iter().enumerate() {
                assert!(valid(p) && canonical(*p) != canonical(request.parent));
                assert!(pool[..j].iter().all(|v| canonical(*v) != canonical(*p)));
            }
        }
    }
    #[test]
    fn recombine() {
        let mut req = sample();
        let edits = propose(&req).unwrap().try_into().unwrap();
        req.history.push(Round {
            parent: BASE,
            edits,
            gains: [[5, -1], [0, 0], [-1, 3], [0, 0], [0, 0], [0, 0]],
        });
        req.mode = Mode::Cross;
        let result = propose(&req).unwrap();
        assert_eq!(result[0].iter().filter(|x| **x != BASE[0]).count(), 2);
    }
    #[test]
    fn reject_evaluation() {
        let mut r = serde_json::json!({"mode":"spread","losses":sample().losses,"parent":BASE,"history":[]});
        r["labels"] = json!([]);
        assert!(serde_json::from_value::<Request>(r).is_err());
    }
}
