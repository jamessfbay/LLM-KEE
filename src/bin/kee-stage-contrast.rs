//! Generate six one-stage residual proposals from a five-operation rule.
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
}

fn generate(rule: Rule, diagnosis: Diagnosis) -> Result<[Program; 6]> {
    ensure!(rule.iter().all(|&id| id < 5), "invalid generator");
    Ok(std::array::from_fn(|i| {
        let failed = diagnosis.iter().any(|d| d[i].iter().any(|&gain| gain < 0));
        let rate = if failed { 1 } else { 3 };
        // At stage zero the two conditioning modes are equivalent.
        let a = if i == 0 || failed { 1 } else { 2 };
        let b = if i == 0 { 1 } else { 3 - a };
        let mut program = [BASE; 6];
        program[i] = match rule[i] {
            0 => [0, 1, rate],
            1 => [0, 1, 4 - rate],
            2 => [a, 2, rate],
            3 => [b, 0, 4 - rate],
            4 => [a, 1, 2],
            _ => unreachable!(),
        };
        program
    }))
}

fn run(reader: impl Read) -> Result<[Program; 6]> {
    let mut input = Vec::new();
    reader.take((LIMIT + 1) as u64).read_to_end(&mut input)?;
    ensure!(input.len() <= LIMIT, "oversize");
    // Serde also accepts positional arrays for internally tagged enums.
    ensure!(
        input.trim_ascii_start().starts_with(b"{"),
        "expected job object"
    );
    let Job::Generate { rule, diagnosis } = serde_json::from_slice(&input)?;
    generate(rule, diagnosis)
}

fn main() -> Result<()> {
    let programs = run(io::stdin().lock())?;
    io::stdout()
        .lock()
        .write_all(&serde_json::to_vec(&programs)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use std::collections::HashSet;

    #[test]
    fn mixed_job_returns_six_ordered_single_edits() {
        let mut diagnosis = [[[0, i64::MAX]; 6]; 2];
        diagnosis[0][1][1] = i64::MIN;
        diagnosis[1][3][0] = -1;
        let job = json!({"kind":"Generate", "rule":[3,0,1,3,2,4], "diagnosis":diagnosis});
        let edits = [
            [1, 0, 1],
            [0, 1, 1],
            [0, 1, 1],
            [2, 0, 3],
            [2, 2, 3],
            [2, 1, 2],
        ];
        let expected: [Program; 6] = std::array::from_fn(|i| {
            let mut program = [[0, 1, 2]; 6];
            program[i] = edits[i];
            program
        });
        assert_eq!(run(job.to_string().as_bytes()).unwrap(), expected);
    }

    #[test]
    fn legacy_rates_and_canonical_modes_give_thirty_distinct_programs() {
        for mask in 0..64 {
            let mut diagnosis = [[[0, 0]; 6]; 2];
            for (i, pair) in diagnosis[0].iter_mut().enumerate() {
                if mask & (1 << i) != 0 {
                    pair[0] = -1;
                }
            }
            let mut seen = HashSet::new();
            for id in 0..5 {
                for (i, program) in generate([id; 6], diagnosis)
                    .unwrap()
                    .into_iter()
                    .enumerate()
                {
                    let edits = match (i == 0, mask & (1 << i) != 0) {
                        (true, false) => [[0, 1, 3], [0, 1, 1], [1, 2, 3], [1, 0, 1], [1, 1, 2]],
                        (true, true) => [[0, 1, 1], [0, 1, 3], [1, 2, 1], [1, 0, 3], [1, 1, 2]],
                        (false, false) => [[0, 1, 3], [0, 1, 1], [2, 2, 3], [1, 0, 1], [2, 1, 2]],
                        (false, true) => [[0, 1, 1], [0, 1, 3], [1, 2, 1], [2, 0, 3], [1, 1, 2]],
                    };
                    let mut expected = [[0, 1, 2]; 6];
                    expected[i] = edits[id as usize];
                    assert_eq!(program, expected);
                    assert!(seen.insert(program));
                }
            }
            assert_eq!(seen.len(), 30);
        }
    }

    #[test]
    fn any_one_negative_component_fails_only_its_stage() {
        let clean = [[[0, i64::MAX]; 6]; 2];
        let mut expected = generate([2; 6], clean).unwrap();
        for i in 0..6 {
            let old = expected[i][i];
            expected[i][i] = [1, 2, 1];
            for window in 0..2 {
                for metric in 0..2 {
                    let mut diagnosis = clean;
                    diagnosis[window][i][metric] = i64::MIN;
                    assert_eq!(generate([2; 6], diagnosis).unwrap(), expected);
                }
            }
            expected[i][i] = old;
        }
    }

    fn job() -> Value {
        let diagnosis = [[[0; 2]; 6]; 2];
        json!({"kind":"Generate", "rule":[0,1,2,3,4,0], "diagnosis":diagnosis})
    }

    #[test]
    fn strict_generate_object_and_integer_ranges() {
        let valid = job();
        let reject = |bad: Value| assert!(run(bad.to_string().as_bytes()).is_err(), "{bad}");
        reject(json!(["Generate", valid["rule"], valid["diagnosis"]]));
        for field in ["kind", "rule", "diagnosis"] {
            let mut bad = valid.clone();
            bad.as_object_mut().unwrap().remove(field);
            reject(bad);
        }
        let mut extra = valid.clone();
        extra["scores"] = json!([]);
        reject(extra);
        for kind in [json!("Revise"), json!("generate"), json!(0), Value::Null] {
            let mut bad = valid.clone();
            bad["kind"] = kind;
            reject(bad);
        }
        for value in [
            json!(5),
            json!(-1),
            json!(256),
            json!(1.0),
            json!(true),
            json!("2"),
            Value::Null,
        ] {
            let mut bad = valid.clone();
            bad["rule"][5] = value;
            reject(bad);
        }
        for value in [
            json!(0.5),
            json!(false),
            json!("0"),
            json!(u64::MAX),
            Value::Null,
        ] {
            let mut bad = valid.clone();
            bad["diagnosis"][1][5][1] = value;
            reject(bad);
        }
        let underflow = valid
            .to_string()
            .replacen("[0,0]", "[-9223372036854775809,0]", 1);
        assert!(run(underflow.as_bytes()).is_err());
    }

    #[test]
    fn exact_lengths_at_every_depth() {
        for path in ["/rule", "/diagnosis", "/diagnosis/1", "/diagnosis/1/5"] {
            let mut bad = job();
            let array = bad.pointer_mut(path).unwrap().as_array_mut().unwrap();
            array.push(array[0].clone());
            assert!(run(bad.to_string().as_bytes()).is_err());
            let array = bad.pointer_mut(path).unwrap().as_array_mut().unwrap();
            array.truncate(array.len() - 2);
            assert!(run(bad.to_string().as_bytes()).is_err());
        }
    }

    #[test]
    fn exactly_one_object_with_bounded_reads() {
        let job = job().to_string();
        for bad in [
            String::new(),
            "{".into(),
            format!("{job}{job}"),
            format!("{job}x"),
            job.replacen('{', r#"{"kind":"Generate","#, 1),
            job.replacen('{', r#"{"rule":[0,1,2,3,4,0],"#, 1),
        ] {
            assert!(run(bad.as_bytes()).is_err());
        }
        let mut bytes = job.into_bytes();
        bytes.resize(LIMIT, b' ');
        assert!(run(bytes.as_slice()).is_ok());
        bytes.extend_from_slice(b"  ");
        let mut reader = bytes.as_slice();
        assert!(run(&mut reader).is_err());
        assert_eq!(reader.len(), 1);
    }
}
