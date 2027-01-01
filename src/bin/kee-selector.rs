//! Select a ranking policy from settled practice feedback. No annual labels.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::io::{self, Read};

type Gain = [i64; 2];
type Table = [Gain; 6];
const RULES: [&str; 4] = ["equal", "hits", "error", "worst_rank"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Feedback {
    input: Table,
    observed: [Option<Gain>; 6],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    first: Table,
    history: Vec<Feedback>,
}

#[derive(Serialize)]
struct Choice {
    rule: &'static str,
    credits: [i32; 4],
    keep: [usize; 3],
}

fn wins([h, e]: Gain) -> bool {
    h > 0 && e > 0
}

fn order(table: &Table, rule: usize) -> [usize; 6] {
    let mut ids = [0, 1, 2, 3, 4, 5];
    ids.sort_by_key(|&i| {
        let [h, e] = table[i];
        let a = table.iter().filter(|p| p[0] > h).count();
        let b = table.iter().filter(|p| p[1] > e).count();
        let priority = match rule {
            0 => (a + b, 0),
            1 => (a, b),
            2 => (b, a),
            _ => (a.max(b), a + b),
        };
        (priority, !wins(table[i]), i)
    });
    ids
}

fn choose(req: Request) -> Result<Choice> {
    ensure!(matches!(req.history.len(), 1 | 3 | 5), "incomplete history");
    let mut credits = [0; 4];
    for (step, row) in req.history.iter().enumerate() {
        let count = row.observed.iter().flatten().count();
        ensure!(
            count == if step % 2 == 0 { 6 } else { 3 },
            "invalid feedback coverage"
        );
        for (rule, score) in credits.iter_mut().enumerate() {
            let ids = order(&row.input, rule);
            // Only compare observed winners against observed non-winners.
            // Pruned candidates have unknown outcomes, not losses.
            for (pos, &i) in ids.iter().enumerate() {
                let Some(a) = row.observed[i] else { continue };
                for &j in &ids[pos + 1..] {
                    if let Some(b) = row.observed[j] {
                        *score += i32::from(wins(a)) - i32::from(wins(b));
                    }
                }
            }
        }
    }
    let best = (0..RULES.len()).min_by_key(|&r| -credits[r]).unwrap();
    let [a, b, c, ..] = order(&req.first, best);
    let mut keep = [a, b, c];
    keep.sort();
    Ok(Choice {
        rule: RULES[best],
        credits,
        keep,
    })
}

fn main() -> Result<()> {
    let mut bytes = Vec::new();
    io::stdin().take(16385).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 16384, "input too large");
    let result = choose(serde_json::from_slice(&bytes)?)?;
    serde_json::to_writer(io::stdout(), &result)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const X: Table = [[1, 6], [2, 5], [3, 4], [4, 3], [5, 2], [6, 1]];
    fn frame() -> Feedback {
        Feedback {
            input: X,
            observed: [Some([0, 0]); 6],
        }
    }

    #[test]
    fn learns_and_falls_back() {
        let fixed = choose(Request {
            first: X,
            history: vec![frame()],
        })
        .unwrap();
        assert_eq!(fixed.keep, [0, 1, 2]);
        let mut row = frame();
        row.observed[3..].fill(Some([1, 1]));
        let learned = choose(Request {
            first: X,
            history: vec![row],
        })
        .unwrap();
        assert_eq!(learned.rule, "hits");
        assert_eq!(learned.keep, [3, 4, 5]);
        assert_eq!(learned.credits[1], 9);
    }
    #[test]
    fn missing_is_not_failure() {
        let mut row = frame();
        row.observed[..3].fill(None);
        row.observed[3..].fill(Some([1, 1]));
        let choice = choose(Request {
            first: X,
            history: vec![frame(), row, frame()],
        })
        .unwrap();
        assert_eq!(choice.credits, [0; 4]);
    }
    #[test]
    fn reject_incomplete_or_extra_feedback() {
        let mut row = frame();
        row.observed[2] = None;
        assert!(
            choose(Request {
                first: X,
                history: vec![row]
            })
            .is_err()
        );
        let data = serde_json::json!({"first":X,"history":[],"annual":1});
        assert!(serde_json::from_value::<Request>(data).is_err());
    }
}
