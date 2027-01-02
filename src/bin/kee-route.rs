//! Choose challengers in one pass using only local stage ranks.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::cmp::Reverse;
use std::io::{self, Read};

#[derive(Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Policy {
    #[default]
    Fixed,
    Expand,
    LocalTie,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    #[serde(default)]
    policy: Policy,
    early: [[[i64; 2]; 5]; 6],
    parent: [usize; 6],
    ridge: Option<[usize; 6]>,
    // Older callers send an empty array. Reject any rows during decoding.
    #[serde(rename = "readouts")]
    _readouts: Option<[(); 0]>,
}

fn route(r: Request) -> Result<Value> {
    ensure!(r.ridge.is_some() == (r.policy == Policy::LocalTie), "ridge");
    let mut chosen = Vec::new();
    for (i, stage) in r.early.iter().enumerate() {
        let old = r.parent[i];
        ensure!(old < 5, "incumbent");
        // The parent contributes to both ranks but cannot be chosen.
        let scores = stage.map(|gain| {
            (0..2)
                .map(|k| stage.iter().filter(|row| row[k] < gain[k]).count())
                .sum::<usize>()
        });
        let mut ids: Vec<_> = (0..5).filter(|&j| j != old).collect();
        ids.sort_by_key(|&j| Reverse(scores[j]));
        let best = ids[0];
        let mut picks = vec![best];
        if let Some(ridge) = r.ridge {
            let local = ridge[i];
            ensure!(ids.contains(&local), "invalid ridge candidate");
            if scores[local] == scores[best] {
                picks[0] = local;
            }
        } else if r.policy == Policy::Expand && scores[ids[1]] == scores[best] {
            picks.push(ids[1]);
        }
        chosen.push(picks);
    }
    Ok(json!({"demand": [], "chosen": chosen}))
}

fn main() -> Result<()> {
    let mut bytes = Vec::new();
    io::stdin().take(16385).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 16384, "oversize");
    serde_json::to_writer(io::stdout(), &route(serde_json::from_slice(&bytes)?)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> Value {
        let tied = [[0, 0], [2, 3], [3, 2], [0, 1], [1, 0]];
        json!({"early": vec![tied; 6], "parent": vec![0; 6]})
    }

    fn select(input: Value) -> Result<Value> {
        route(serde_json::from_value(input)?)
    }

    #[test]
    fn fixed_is_immediate_even_on_ties_and_stalls() {
        let mut input = request();
        input["early"][0] = json!([[9, 9], [1, 2], [2, 1], [3, 3], [0, 0]]);
        input["early"][1] = json!(vec![[0, 0]; 5]);
        input["parent"][1] = json!(1);
        input["early"][2] = json!([[0, 0], [0, 1], [0, 2], [0, 3], [1, 1]]);
        let expected = json!({"demand":[],"chosen":[[3],[0],[4],[1],[1],[1]]});
        assert_eq!(select(input.clone()).unwrap(), expected);
        input["policy"] = json!("fixed");
        for empty in [json!([]), json!(null)] {
            input["readouts"] = empty;
            assert_eq!(select(input.clone()).unwrap(), expected);
        }
    }

    #[test]
    fn expand_only_adds_the_second_tied_challenger() {
        let mut input = request();
        input["policy"] = json!("expand");
        input["early"][0] = json!(vec![[0, 0]; 5]);
        input["parent"][0] = json!(1);
        input["early"][1][3] = json!([4, 4]);
        let expected = json!({"demand":[],"chosen":[[0,2],[3],[1,2],[1,2],[1,2],[1,2]]});
        assert_eq!(select(input.clone()).unwrap(), expected);
        input["readouts"] = json!([]);
        assert_eq!(select(input).unwrap(), expected);
    }

    #[test]
    fn local_tie_must_match_the_top_rank() {
        let mut input = request();
        input["policy"] = json!("local_tie");
        input["early"][0] = json!(vec![[0, 0]; 5]);
        input["ridge"] = json!([4, 2, 3, 4, 1, 2]);
        assert_eq!(
            select(input).unwrap(),
            json!({"demand":[],"chosen":[[4],[2],[1],[1],[1],[2]]})
        );
    }

    #[test]
    fn reject_invalid_parents_and_ridge_candidates() {
        let mut input = request();
        input["parent"][5] = json!(5);
        assert!(select(input).is_err());
        let mut input = request();
        input["policy"] = json!("local_tie");
        assert!(select(input.clone()).is_err());
        for j in [0, 5] {
            input["ridge"] = json!(vec![j; 6]);
            assert!(select(input.clone()).is_err());
        }
        input["policy"] = json!("expand");
        input["ridge"] = json!(vec![1; 6]);
        assert!(select(input).is_err());
    }

    #[test]
    fn reject_model_policies_and_scores_at_decode_time() {
        for policy in ["ask_tie", "cascade", "fallback", "qwen", "blend"] {
            let mut input = request();
            input["policy"] = json!(policy);
            assert!(serde_json::from_value::<Request>(input).is_err());
        }
        for (field, value) in [
            ("readouts", json!([[0, 0, 0, 0, 0]])),
            ("qwen", json!(vec![[0.0; 5]; 6])),
            ("qwen", json!(null)),
        ] {
            let mut input = request();
            input["policy"] = json!("expand");
            input[field] = value;
            assert!(serde_json::from_value::<Request>(input).is_err());
        }
    }
}
