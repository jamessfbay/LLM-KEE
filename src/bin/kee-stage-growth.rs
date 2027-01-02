//! Read one JSON job (up to 16 KiB) and write one array.
//! Generate edits one stage per program. Menu lists five operation IDs per
//! stage using the caller's stale flags, with the incumbent first if stale.
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::io::{self, Read, Write};

const LIMIT: usize = 16_384;
const BASE: [u8; 3] = [0, 1, 2];
type Rule = [u8; 6];
type Diagnosis = [[[i64; 2]; 6]; 2];
type Program = [[u8; 3]; 6];

#[derive(Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
enum Job {
    Generate { rule: Rule, diagnosis: Diagnosis },
    Menu { parent: Rule, stale: [bool; 6] },
}

fn validate(rule: Rule) -> Result<()> {
    ensure!(rule.iter().all(|&id| id <= 8), "invalid generator");
    Ok(())
}

fn generate(rule: Rule, diagnosis: Diagnosis) -> Result<[Program; 6]> {
    validate(rule)?;
    Ok(std::array::from_fn(|i| {
        let failed = diagnosis.iter().any(|d| d[i].iter().any(|&gain| gain < 0));
        let mut program = [BASE; 6];
        program[i] = match rule[i] {
            0 => [0, 1, if failed { 1 } else { 3 }],
            1 => [0, 1, if failed { 3 } else { 1 }],
            2 => [0, if failed { 2 } else { 0 }, 2],
            3 => [0, if failed { 0 } else { 2 }, 2],
            4 => [if i == 0 || failed { 1 } else { 2 }, 1, 2],
            5 => [0, 0, 1],
            6 => [0, 2, 1],
            7 => [0, 0, 3],
            8 => [0, 2, 3],
            _ => unreachable!(),
        };
        program
    }))
}

fn menu(parent: Rule, stale: [bool; 6]) -> Result<[[u8; 5]; 6]> {
    validate(parent)?;
    Ok(std::array::from_fn(|i| {
        let id = parent[i];
        if !stale[i] {
            return if id <= 4 {
                [0, 1, 2, 3, 4]
            } else {
                [id, 0, 1, 2, 3]
            };
        }
        let mut row = [id; 5];
        let choices = (5..=8).chain(0..=4).filter(|&op| op != id);
        for (slot, op) in row[1..].iter_mut().zip(choices) {
            *slot = op;
        }
        row
    }))
}

fn run(reader: impl Read) -> Result<Vec<u8>> {
    let mut input = Vec::new();
    reader.take((LIMIT + 1) as u64).read_to_end(&mut input)?;
    ensure!(input.len() <= LIMIT, "oversize");
    // Serde also accepts positional arrays for internally tagged enums.
    ensure!(
        input.trim_ascii_start().starts_with(b"{"),
        "expected job object"
    );
    Ok(match serde_json::from_slice(&input)? {
        Job::Generate { rule, diagnosis } => serde_json::to_vec(&generate(rule, diagnosis)?)?,
        Job::Menu { parent, stale } => serde_json::to_vec(&menu(parent, stale)?)?,
    })
}

fn main() -> Result<()> {
    let output = run(io::stdin().lock())?;
    io::stdout().lock().write_all(&output)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::collections::HashSet;

    #[test]
    fn exact_menus_for_every_incumbent_and_flag() {
        let stale = [
            [0, 5, 6, 7, 8],
            [1, 5, 6, 7, 8],
            [2, 5, 6, 7, 8],
            [3, 5, 6, 7, 8],
            [4, 5, 6, 7, 8],
            [5, 6, 7, 8, 0],
            [6, 5, 7, 8, 0],
            [7, 5, 6, 8, 0],
            [8, 5, 6, 7, 0],
        ];
        let fresh = [
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
            [0, 1, 2, 3, 4],
            [5, 0, 1, 2, 3],
            [6, 0, 1, 2, 3],
            [7, 0, 1, 2, 3],
            [8, 0, 1, 2, 3],
        ];
        for id in 0..=8 {
            assert_eq!(menu([id; 6], [true; 6]).unwrap(), [stale[id as usize]; 6]);
            assert_eq!(menu([id; 6], [false; 6]).unwrap(), [fresh[id as usize]; 6]);
        }
        let job = json!({"kind":"Menu", "parent":[8,7,1,2,5,6],
                         "stale":[true,false,true,false,false,true]});
        let expected = [stale[8], fresh[7], stale[1], fresh[2], fresh[5], stale[6]];
        assert_eq!(
            run(job.to_string().as_bytes()).unwrap(),
            serde_json::to_vec(&expected).unwrap()
        );
    }

    #[test]
    fn legacy_and_fixed_edits_are_distinct_and_stage_local() {
        for mask in 0..64 {
            let mut diagnosis = [[[0, i64::MAX]; 6]; 2];
            for i in 0..6 {
                if mask & (1 << i) != 0 {
                    diagnosis[i % 2][i][i / 2 % 2] = i64::MIN;
                }
            }
            let mut programs = HashSet::new();
            for id in 0..=8 {
                let seeds = generate([id; 6], diagnosis).unwrap();
                for (i, seed) in seeds.into_iter().enumerate() {
                    let mut edits = [
                        [0, 1, 3],
                        [0, 1, 1],
                        [0, 0, 2],
                        [0, 2, 2],
                        [2, 1, 2],
                        [0, 0, 1],
                        [0, 2, 1],
                        [0, 0, 3],
                        [0, 2, 3],
                    ];
                    let failed = mask & (1 << i) != 0;
                    if failed {
                        edits.swap(0, 1);
                        edits.swap(2, 3);
                    }
                    if i == 0 || failed {
                        edits[4] = [1, 1, 2];
                    }
                    let mut expected = [[0, 1, 2]; 6];
                    expected[i] = edits[id as usize];
                    assert_ne!(seed[i], BASE);
                    assert_eq!(seed, expected);
                    assert!(programs.insert(seed));
                }
            }
            assert_eq!(programs.len(), 54);
        }
    }

    #[test]
    fn any_single_negative_gain_triggers_only_its_stage() {
        let rule = [0, 1, 2, 3, 4, 5];
        let clean = generate(rule, [[[0; 2]; 6]; 2]).unwrap();
        let failed = generate(rule, [[[-1; 2]; 6]; 2]).unwrap();
        for window in 0..2 {
            for axis in 0..2 {
                for i in 0..6 {
                    let mut diagnosis = [[[0; 2]; 6]; 2];
                    diagnosis[window][i][axis] = -1;
                    let mut expected = clean;
                    expected[i] = failed[i];
                    let job = json!({"kind":"Generate", "rule":rule, "diagnosis":diagnosis});
                    assert_eq!(
                        run(job.to_string().as_bytes()).unwrap(),
                        serde_json::to_vec(&expected).unwrap()
                    );
                }
            }
        }
    }

    fn reject_field(job: &Value, key: &str, values: &[Value]) {
        let mut bad = job.clone();
        bad.as_object_mut().unwrap().remove(key);
        assert!(run(bad.to_string().as_bytes()).is_err());
        for value in values {
            bad[key] = value.clone();
            assert!(run(bad.to_string().as_bytes()).is_err(), "{bad}");
        }
    }

    #[test]
    fn strict_fields_types_shapes_and_ids() {
        let diagnosis = [[[0; 2]; 6]; 2];
        let flags = [false; 6];
        let rule = [0; 6];
        for array in [
            json!(["Menu", rule, flags]),
            json!(["Generate", rule, diagnosis]),
        ] {
            assert!(run(array.to_string().as_bytes()).is_err());
        }
        let generate = json!({"kind":"Generate", "rule":[0,1,2,3,4,8], "diagnosis":diagnosis});
        let menu = json!({"kind":"Menu", "parent":[0,1,2,3,4,8], "stale":flags});
        for (job, key) in [(&generate, "rule"), (&menu, "parent")] {
            reject_field(
                job,
                "kind",
                &[json!("Revise"), json!("menu"), json!(0), Value::Null],
            );
            reject_field(
                job,
                key,
                &[
                    json!([0, 1, 2, 3, 4]),
                    json!([0, 1, 2, 3, 4, 5, 6]),
                    json!([0, 1, 2, 3, 4, 9]),
                    json!([-1, 1, 2, 3, 4, 5]),
                    json!([0, 1, 256, 3, 4, 5]),
                    json!([0, 1, 2.0, 3, 4, 5]),
                    json!([0, "1", 2, 3, 4, 5]),
                    json!([0, 1, true, 3, 4, 5]),
                    Value::Null,
                ],
            );
            let mut extra = job.clone();
            extra["scores"] = json!([]);
            assert!(run(extra.to_string().as_bytes()).is_err());
        }
        reject_field(
            &menu,
            "stale",
            &[
                json!([true, false]),
                json!([true, false, true, false, true, false, true]),
                json!([true, false, true, false, true, 0]),
                json!([true, false, true, false, true, "false"]),
            ],
        );
        reject_field(
            &generate,
            "diagnosis",
            &[
                json!([diagnosis[0]]),
                json!([diagnosis[0], diagnosis[1], diagnosis[0]]),
                json!([diagnosis[0], []]),
                json!([diagnosis[0], [[1, 2], [1, 2], [1, 2], [1, 2], [1, 2], [1]]]),
            ],
        );
        for gain in [
            json!(false),
            json!("0"),
            json!(0.5),
            json!(u64::MAX),
            Value::Null,
        ] {
            let mut bad = generate.clone();
            bad["diagnosis"][1][5][1] = gain;
            assert!(run(bad.to_string().as_bytes()).is_err());
        }
    }

    #[test]
    fn exactly_one_bounded_job() {
        let job =
            r#"{"kind":"Menu","parent":[0,1,2,3,4,5],"stale":[true,true,true,true,true,true]}"#;
        for bad in [
            String::new(),
            "[".into(),
            format!("{job}{job}"),
            format!("{job}x"),
            job.replace(r#""kind":"Menu""#, r#""kind":"Menu","kind":"Menu""#),
            job.replace(r#""parent":"#, r#""parent":[0,1,2,3,4,5],"parent":"#),
        ] {
            assert!(run(bad.as_bytes()).is_err(), "{bad}");
        }
        let mut input = job.as_bytes().to_vec();
        input.resize(LIMIT, b' ');
        assert!(run(input.as_slice()).is_ok());
        input.push(b' ');
        assert!(run(input.as_slice()).is_err());
    }
}
