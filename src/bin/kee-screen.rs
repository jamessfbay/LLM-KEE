//! Select candidates from early scores and only previously observed feedback.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::cmp::Reverse;
use std::io::{self, Read};

type Gain = [i64; 2];
type Stage = [Gain; 5];
type Row = [f64; 12];
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Frame {
    early: [Stage; 6],
    parent: [usize; 6],
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct History {
    frame: Frame,
    late: [[Option<Gain>; 5]; 6],
}
#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Mode {
    Fixed,
    Ridge,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    mode: Mode,
    k: usize,
    current: Frame,
    history: Vec<History>,
}

// Count strictly smaller gains across all five slots, including the parent.
fn ranks(stage: &Stage, j: usize) -> [usize; 2] {
    [0, 1].map(|k| stage.iter().filter(|row| row[k] < stage[j][k]).count())
}

fn features(s: &Stage, i: usize, old: usize, j: usize) -> Row {
    let mut x = [0.0; 12];
    x[0] = 1.0;
    for (k, rank) in ranks(s, j).into_iter().enumerate() {
        x[1 + k] = rank as f64 / 4.0;
        x[3 + k] = match s[j][k].cmp(&s[old][k]) {
            std::cmp::Ordering::Less => -1.0,
            std::cmp::Ordering::Equal => 0.0,
            std::cmp::Ordering::Greater => 1.0,
        };
    }
    x[5] = x[1].min(x[2]);
    x[6] = i as f64 / 5.0;
    x[7 + j] = 1.0;
    x
}

fn eligible(a: Gain, b: Gain, x: Gain, y: Gain) -> bool {
    a.iter().chain(&b).any(|&v| v <= 0)
        && (0..2).all(|k| {
            y[k] >= b[k]
                && i128::from(x[k]) + i128::from(y[k]) > i128::from(a[k]) + i128::from(b[k])
        })
}

// Solve (I + X'X)w = X'y by elimination. Positive regularization bounds pivots.
fn train(history: &[History]) -> Result<(Row, usize)> {
    let mut a = [[0.0; 13]; 12];
    for (i, row) in a.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let mut n = 0;
    for h in history {
        for i in 0..6 {
            let old = h.frame.parent[i];
            ensure!(old < 5, "parent");
            let Some(b) = h.late[i][old] else {
                anyhow::bail!("missing parent")
            };
            let s = &h.frame.early[i];
            for (j, late) in h.late[i].iter().enumerate() {
                let Some(y) = late else { continue };
                if j == old {
                    continue;
                }
                let x = features(s, i, old, j);
                let label = f64::from(eligible(s[old], b, s[j], *y));
                for (k, row) in a.iter_mut().enumerate() {
                    for (col, v) in x.iter().enumerate() {
                        row[col] += x[k] * v;
                    }
                    row[12] += x[k] * label;
                }
                n += 1;
            }
        }
    }
    ensure!(n > 0, "no observations");
    for i in 0..12 {
        let d = a[i][i];
        ensure!(d > 0.0, "pivot");
        for v in &mut a[i] {
            *v /= d;
        }
        let pivot = a[i];
        for (j, row) in a.iter_mut().enumerate() {
            if i != j {
                let factor = row[i];
                for (v, p) in row.iter_mut().zip(pivot) {
                    *v -= factor * p;
                }
            }
        }
    }
    Ok((a.map(|row| row[12]), n))
}

fn run(req: Request) -> Result<serde_json::Value> {
    ensure!((1..=2).contains(&req.k), "budget");
    let (weights, n) = match req.mode {
        Mode::Fixed => {
            ensure!(req.history.is_empty(), "history");
            ([0.0; 12], 0)
        }
        Mode::Ridge => {
            ensure!(matches!(req.history.len(), 2 | 4), "history");
            train(&req.history)?
        }
    };
    let mut chosen = Vec::new();
    for (i, stage) in req.current.early.iter().enumerate() {
        let old = req.current.parent[i];
        ensure!(old < 5, "parent");
        let mut ids: Vec<_> = (0..5).filter(|&j| j != old).collect();
        match req.mode {
            Mode::Fixed => {
                ids.sort_by_key(|&j| Reverse(ranks(stage, j).into_iter().sum::<usize>()))
            }
            Mode::Ridge => {
                let prediction: [f64; 5] = std::array::from_fn(|j| {
                    let x = features(stage, i, old, j);
                    (x.iter().zip(weights).map(|(a, b)| a * b).sum::<f64>() * 1e9).round()
                });
                ids.sort_by_key(|&j| {
                    (0..5)
                        .filter(|&k| k != old && prediction[k] > prediction[j])
                        .count()
                });
            }
        }
        ids.truncate(req.k);
        chosen.push(ids);
    }
    Ok(json!({"chosen":chosen,"weights":weights,"observed":n}))
}

fn main() -> Result<()> {
    let mut bytes = Vec::new();
    io::stdin().take(65537).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 65536, "input length");
    serde_json::to_writer(io::stdout(), &run(serde_json::from_slice(&bytes)?)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unseen_is_not_failure() {
        let mut h = History {
            frame: Frame {
                early: [[[0; 2]; 5]; 6],
                parent: [0; 6],
            },
            late: [[None; 5]; 6],
        };
        for row in &mut h.late {
            row[0] = Some([0, 0]);
            row[1] = Some([1, 1]);
        }
        let (w, n) = train(&[h]).unwrap();
        assert_eq!(n, 6);
        assert!(w[8] > 0.0);
        assert_eq!(w[9], 0.0);
    }
    #[test]
    fn strict_late_protection() {
        assert!(eligible([0, 0], [0, 0], [i64::MAX, 1], [1, 1]));
        assert!(!eligible([0, 0], [0, 0], [4, 5], [-1, 0]));
        assert!(!eligible([1, 1], [1, 1], [4, 5], [4, 5]));
    }

    fn fixed() -> serde_json::Value {
        let stage = [[0, 0], [0, 1], [0, 2], [0, 3], [1, 1]];
        json!({
            "mode":"fixed", "k":2, "history":[],
            "current":{"early":vec![stage; 6], "parent":vec![0; 6]}
        })
    }

    fn screen(input: serde_json::Value) -> Result<serde_json::Value> {
        run(serde_json::from_value(input)?)
    }

    #[test]
    fn fixed_counts_parent_but_never_selects_it() {
        let mut input = fixed();
        input["current"]["early"][0] = json!(vec![[0, 0]; 5]);
        input["current"]["parent"][0] = json!(1);
        // Slot 4 beats slot 3 by rank sum (5 vs 4), despite a lower raw sum.
        assert_eq!(
            screen(input).unwrap(),
            json!({
                "chosen":[[0,2],[4,3],[4,3],[4,3],[4,3],[4,3]],
                "observed":0, "weights":vec![0.0; 12]
            })
        );
    }

    #[test]
    fn ridge_uses_only_observed_history_with_stable_ties() {
        let mut input = fixed();
        input["mode"] = json!("ridge");
        input["current"]["early"] = json!(vec![[[0, 0]; 5]; 6]);
        let late = [Some([0, 0]), None, None, Some([1, 1]), None];
        let h = json!({"frame":input["current"], "late":vec![late; 6]});
        for n in 0..=5 {
            input["history"] = json!(vec![&h; n]);
            let result = screen(input.clone());
            if matches!(n, 2 | 4) {
                let output = result.unwrap();
                assert_eq!(output["observed"], 6 * n);
                assert_eq!(output["chosen"], json!(vec![[3, 1]; 6]));
                assert_eq!(output["weights"].as_array().unwrap().len(), 12);
            } else {
                assert!(result.is_err());
            }
        }
    }

    #[test]
    fn ridge_requires_parent_feedback_and_some_challenger_evidence() {
        let mut input = fixed();
        input["mode"] = json!("ridge");
        input["k"] = json!(1);
        let late = [Some([0, 0]), None, None, None, None];
        let h = json!({"frame":input["current"], "late":vec![late; 6]});
        input["history"] = json!([h, h]);
        assert!(screen(input.clone()).is_err());
        input["history"][0]["late"][0][4] = json!([1, 1]);
        let result = screen(input.clone()).unwrap();
        assert_eq!(result["observed"], 1);
        assert_eq!(result["chosen"][0], json!([4]));
        input["history"][1]["late"][5][0] = json!(null);
        assert!(screen(input).is_err());
    }

    #[test]
    fn reject_model_modes_and_inputs_even_when_null() {
        for mode in ["qwen", "blend"] {
            let mut input = fixed();
            input["mode"] = json!(mode);
            assert!(serde_json::from_value::<Request>(input).is_err());
        }
        for field in ["qwen", "readouts"] {
            for scores in [json!(null), json!(vec![[0.0; 5]; 6])] {
                let mut input = fixed();
                input[field] = scores;
                assert!(serde_json::from_value::<Request>(input).is_err());
            }
        }
    }

    #[test]
    fn reject_invalid_budget_parent_and_fixed_history() {
        for k in [0, 3] {
            let mut input = fixed();
            input["k"] = json!(k);
            assert!(screen(input).is_err());
        }
        let mut input = fixed();
        input["current"]["parent"][5] = json!(5);
        assert!(screen(input).is_err());
        let mut input = fixed();
        input["history"] = json!([{"frame":input["current"],"late":vec![[[0,0]; 5]; 6]}]);
        assert!(screen(input).is_err());
    }
}
