//! Post-selection check on the actual two-window contest, before inheritance.
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::io::{self, Read};

type Gain = [i64; 2];
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Contest {
    first: [Gain; 6],
    second: [Option<Gain>; 6],
    challenge: [Gain; 2],
    incumbent: Option<usize>,
    take: bool,
}
fn total(a: Gain, b: Gain) -> [i128; 2] {
    std::array::from_fn(|k| i128::from(a[k]) + i128::from(b[k]))
}

fn veto(c: &Contest) -> Result<bool> {
    use std::cmp::Reverse;
    let mut ids = [0, 1, 2, 3, 4, 5];
    ids.sort_by_key(|&i| (Reverse(c.first[i][1]), Reverse(c.first[i][0]), i));
    ensure!(
        ids.iter()
            .enumerate()
            .all(|(j, &i)| c.second[i].is_some() == (j < 3)),
        "invalid shortlist"
    );
    let best = (0..6)
        .filter_map(|i| {
            let gain = total(c.first[i], c.second[i]?);
            (gain[0] > 0 && gain[1] > 0).then_some((gain, Reverse(i)))
        })
        .max();
    ensure!(best.map(|v| v.1.0) == c.incumbent, "incorrect incumbent");
    let target = best.map_or([0, 0], |v| v.0);
    let gain = total(c.challenge[0], c.challenge[1]);
    ensure!(
        c.take == ((0..2).all(|k| gain[k] > target[k])),
        "incorrect crossover result"
    );
    Ok(!c.take
        && c.incumbent
            .is_some_and(|i| c.second[i].is_some_and(|row| row.iter().any(|v| *v <= 0))))
}

fn main() -> Result<()> {
    let mut input = Vec::new();
    io::stdin().take(4097).read_to_end(&mut input)?;
    ensure!(input.len() <= 4096, "oversize");
    serde_json::to_writer(io::stdout(), &veto(&serde_json::from_slice(&input)?)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Contest {
        Contest {
            first: [[4, 6], [2, 5], [0, 4], [0, 3], [0, 2], [0, 1]],
            second: [
                Some([-1, 1]),
                Some([-1, -1]),
                Some([-1, -1]),
                None,
                None,
                None,
            ],
            challenge: [[0, 0]; 2],
            incumbent: Some(0),
            take: false,
        }
    }
    #[test]
    fn only_confirmed_singles_pass() {
        let mut c = sample();
        assert!(veto(&c).unwrap());
        c.second[0] = Some([1, 0]);
        assert!(veto(&c).unwrap());
        c.second[0] = Some([1, 1]);
        assert!(!veto(&c).unwrap());
    }
    #[test]
    fn preserve_crossover() {
        let mut c = sample();
        c.challenge = [[4, 4]; 2];
        assert!(veto(&c).is_err());
        c.take = true;
        assert!(!veto(&c).unwrap());
    }
    #[test]
    fn reject_false_winner_and_missing_scores() {
        let mut c = sample();
        c.incumbent = Some(1);
        assert!(veto(&c).is_err());
        c.second[0] = None;
        assert!(veto(&c).is_err());
    }
}
