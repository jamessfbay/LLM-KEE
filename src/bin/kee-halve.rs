//! Allocate the second feedback window before its labels are supplied.
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::{
    cmp::Reverse,
    io::{self, Read},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    adaptive: bool,
    first: [[i64; 2]; 6],
}
fn keep(req: Request) -> Vec<usize> {
    let gains = req.first;
    let mut ids = [0, 1, 2, 3, 4, 5];
    // Equal votes for queue yield and probability quality. Resolve ties by
    // preferring candidates with wins on both, then the original order.
    ids.sort_by_key(|&i| {
        let [h, e] = gains[i];
        let rank = gains
            .iter()
            .map(|&[x, y]| usize::from(h < x) + usize::from(e < y))
            .sum::<usize>();
        (rank, Reverse(h > 0 && e > 0), i)
    });
    let mut chosen = ids[..3].to_vec();
    if req.adaptive {
        // Keep specialists whenever the two metrics disagree.
        for &i in &ids[3..] {
            if gains[i].iter().any(|v| *v > 0) {
                chosen.push(i);
            }
        }
    }
    chosen.sort();
    chosen
}
fn main() -> Result<()> {
    let mut raw = Vec::new();
    io::stdin().take(2049).read_to_end(&mut raw)?;
    ensure!(raw.len() <= 2048, "frame");
    println!(
        "{}",
        serde_json::to_string(&keep(serde_json::from_slice(&raw)?))?
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stable() {
        assert_eq!(
            keep(Request {
                adaptive: true,
                first: [[0, 0]; 6]
            }),
            vec![0, 1, 2]
        );
    }
    #[test]
    fn keep_specialist() {
        let first = [[4, 4], [3, 3], [2, 2], [1, -1], [-1, 1], [-2, -2]];
        assert_eq!(
            keep(Request {
                adaptive: false,
                first
            }),
            vec![0, 1, 2]
        );
        assert_eq!(
            keep(Request {
                adaptive: true,
                first
            }),
            vec![0, 1, 2, 3, 4]
        );
    }
    #[test]
    fn no_second_window() {
        let raw = serde_json::json!({"adaptive":true,"first":vec![[0,0];6],"second":[]});
        assert!(serde_json::from_value::<Request>(raw).is_err());
    }
}
