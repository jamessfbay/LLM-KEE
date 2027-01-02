//! Project parent scores onto the child's per-group top-decile queue.
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::cmp::Ordering;
use std::io::{self, Read, Write};

const MAX_BYTES: usize = 12_000_000;
const MAX_ROWS: usize = 100_000;
const MAX_SCORE: u32 = 100_000;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Job {
    parent: Vec<u32>,
    child: Vec<u32>,
    groups: Vec<u32>,
}

fn cutoff(scores: &[u32]) -> u32 {
    let mut scratch = scores.to_vec();
    let k = scores.len() / 10;
    *scratch.select_nth_unstable(scores.len() - k).1
}

fn project_group(parent: &mut [u32], child: &[u32]) {
    let ca = cutoff(parent);
    let cb = cutoff(child);
    if parent
        .iter()
        .zip(child)
        .all(|(a, b)| a.cmp(&ca) == b.cmp(&cb))
    {
        return;
    }

    // Leave room for both strict comparisons, even at either score boundary.
    let pivot = ca.clamp(1, MAX_SCORE - 1);
    for (a, b) in parent.iter_mut().zip(child) {
        *a = match b.cmp(&cb) {
            Ordering::Greater => (*a).max(pivot + 1),
            Ordering::Less => (*a).min(pivot - 1),
            Ordering::Equal => pivot,
        };
    }
}

fn run(reader: impl Read) -> Result<Vec<u32>> {
    let mut input = Vec::new();
    reader
        .take((MAX_BYTES + 1) as u64)
        .read_to_end(&mut input)?;
    ensure!(input.len() <= MAX_BYTES, "input too large");
    // Derived struct deserialization also accepts a positional array.
    ensure!(
        input.trim_ascii_start().starts_with(b"{"),
        "expected object"
    );
    let Job {
        mut parent,
        child,
        groups,
    } = serde_json::from_slice(&input)?;
    let n = groups.len();
    ensure!((10..=MAX_ROWS).contains(&n), "invalid booking count");
    ensure!(parent.len() == n && child.len() == n, "length mismatch");
    ensure!(
        parent.iter().chain(&child).all(|&x| x <= MAX_SCORE),
        "invalid score"
    );
    ensure!(groups.is_sorted(), "groups out of order");

    let mut start = 0;
    for group in groups.chunk_by(|a, b| a == b) {
        ensure!(group.len() >= 10, "group too small");
        let end = start + group.len();
        project_group(&mut parent[start..end], &child[start..end]);
        start = end;
    }
    Ok(parent)
}

fn main() -> Result<()> {
    let output = run(io::stdin().lock())?;
    io::stdout()
        .lock()
        .write_all(&serde_json::to_vec(&output)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // Independent sorted reference. Each booking's share is in units of 1 / ties.
    fn queue(scores: &[u32]) -> (usize, Vec<usize>) {
        let k = scores.len() / 10;
        let mut sorted = scores.to_vec();
        sorted.sort_unstable_by(|x, y| y.cmp(x));
        let boundary = sorted[k - 1];
        let above = scores.iter().filter(|&&x| x > boundary).count();
        let ties = scores.iter().filter(|&&x| x == boundary).count();
        let units: Vec<_> = scores
            .iter()
            .map(|x| match x.cmp(&boundary) {
                Ordering::Greater => ties,
                Ordering::Equal => k - above,
                Ordering::Less => 0,
            })
            .collect();
        assert_eq!(units.iter().sum::<usize>(), k * ties);
        (ties, units)
    }

    fn check(mut parent: Vec<u32>, child: &[u32], expected: &[u32]) {
        project_group(&mut parent, child);
        assert_eq!(parent, expected);
        assert_eq!(queue(&parent), queue(child));
        project_group(&mut parent, child);
        assert_eq!(parent, expected);
    }

    #[test]
    fn fractional_ties_at_both_clipped_pivots() {
        let mut child = [0; 20];
        child[..4].copy_from_slice(&[8, 7, 7, 7]);
        let mut low = [0; 20];
        low[..4].copy_from_slice(&[2, 1, 1, 1]);
        check(vec![0; 20], &child, &low);
        let mut high = [99_998; 20];
        high[..4].copy_from_slice(&[100_000, 99_999, 99_999, 99_999]);
        check(vec![MAX_SCORE; 20], &child, &high);
    }

    #[test]
    fn unchanged_relations_keep_boundary_scores_and_lower_ranks() {
        let mut parent = vec![0; 19];
        parent[..3].copy_from_slice(&[MAX_SCORE, MAX_SCORE, 42]);
        let mut child = [1; 19];
        child[..2].fill(5);
        check(parent.clone(), &child, &parent);
        check(vec![0; 10], &[7; 10], &[0; 10]);
    }

    #[test]
    fn changed_membership_preserves_already_strict_scores() {
        let mut parent = vec![0; 31];
        parent[..4].copy_from_slice(&[99, 1, 50, 80]);
        let mut child = [0; 31];
        child[..4].copy_from_slice(&[9, 8, 7, 6]);
        let mut expected = [0; 31];
        expected[..4].copy_from_slice(&[99, 51, 50, 49]);
        check(parent, &child, &expected);
        check(vec![9, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[5; 10], &[9; 10]);
    }

    #[test]
    fn equal_full_shares_still_require_matching_cutoff_relations() {
        let mut parent = vec![0; 20];
        parent[..2].copy_from_slice(&[90, 80]);
        let mut child = [0; 20];
        child[..2].fill(7);
        let mut expected = [0; 20];
        expected[..2].fill(80);
        check(parent, &child, &expected);
    }

    #[test]
    fn independent_groups_keep_row_order_and_floor_capacity() {
        let mut parent = vec![0; 29];
        parent[0] = 90;
        parent[19] = 30;
        let mut child = vec![0; 29];
        child[18] = 10;
        child[19] = 20;
        let mut groups = vec![0; 29];
        groups[19..].fill(u32::MAX);
        let request = json!({"parent":parent, "child":child, "groups":groups});
        let result = run(request.to_string().as_bytes()).unwrap();
        parent[0] = 89;
        parent[18] = 90;
        assert_eq!(result, parent);
        for range in [0..19, 19..29] {
            assert_eq!(queue(&result[range.clone()]), queue(&child[range]));
        }
    }

    #[test]
    fn requires_exactly_one_strict_object() {
        let a = "[0,0,0,0,0,0,0,0,0,0]";
        let valid = format!(r#"{{"parent":{a},"child":{a},"groups":{a}}}"#);
        assert_eq!(run(valid.as_bytes()).unwrap(), [0; 10]);
        for input in [
            String::new(),
            format!("[{a},{a},{a}]"),
            format!("{valid} {valid}"),
            valid.replace("parent", "labels"),
            valid.replace("{", r#"{"labels":[],"#),
            valid.replace("{", &format!(r#"{{"parent":{a},"#)),
            valid.replace(&format!(r#","child":{a}"#), ""),
            valid.replace(a, "[]"),
        ] {
            assert!(run(input.as_bytes()).is_err(), "{input}");
        }
    }

    #[test]
    fn rejects_invalid_numbers_lengths_and_group_runs() {
        let mut job = json!({"parent":vec![0;20],"child":vec![0;20],"groups":vec![0;20]});
        for key in ["parent", "child", "groups"] {
            for bad in [
                json!(-1),
                json!(1.0),
                json!("1"),
                json!(true),
                json!(null),
                json!(4_294_967_296_u64),
            ] {
                job[key] = json!(vec![bad; 20]);
                assert!(run(job.to_string().as_bytes()).is_err());
            }
            if key != "groups" {
                job[key] = json!(vec![MAX_SCORE + 1; 20]);
                assert!(run(job.to_string().as_bytes()).is_err());
            }
            job[key] = json!(vec![0; 19]);
            assert!(run(job.to_string().as_bytes()).is_err());
            job[key] = json!(vec![0; 20]);
        }
        for split in [9, 11] {
            job["groups"] = json!((0..20).map(|i| u32::from(i >= split)).collect::<Vec<_>>());
            assert!(run(job.to_string().as_bytes()).is_err());
        }
        job["groups"] = json!([[1; 10], [0; 10]].concat());
        assert!(run(job.to_string().as_bytes()).is_err());
    }

    #[test]
    fn enforces_row_and_byte_bounds() {
        let job = |n| {
            let a = vec![0; n];
            json!({"parent":a,"child":a,"groups":a})
                .to_string()
                .into_bytes()
        };
        assert!(run(job(MAX_ROWS + 1).as_slice()).is_err());
        let mut input = job(MAX_ROWS);
        input.resize(MAX_BYTES, b' ');
        assert_eq!(run(input.as_slice()).unwrap().len(), MAX_ROWS);
        input.push(b' ');
        assert!(run(input.as_slice()).is_err());
    }
}
