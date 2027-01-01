//! Offline comparison of a challenger filing against a frozen incumbent.
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::io::{self, Read};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    year: u16,
    options: Vec<u32>,
    label: i32,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    #[serde(default)]
    select: bool,
    train: Vec<Row>,
    queries: Vec<Vec<u32>>,
}
type Table = BTreeMap<(u32, u32), (usize, usize)>;
fn parent(xs: &[u32]) -> usize {
    xs.iter().position(|m| m & 1 == 1).unwrap_or(0)
}
// Encode both gains and losses of matching fields. Shared fields cancel.
fn delta(base: u32, other: u32) -> (u32, u32) {
    (other & !base, base & !other)
}
fn fit(rows: &[Row]) -> Table {
    let mut table = Table::new();
    for row in rows {
        let p = parent(&row.options);
        let mut seen = std::collections::BTreeSet::new();
        for (i, &x) in row.options.iter().enumerate() {
            if i == p {
                continue;
            }
            let key = delta(row.options[p], x);
            if key == (0, 0) {
                continue;
            }
            if i as i32 == row.label {
                table.entry(key).or_default().0 += 1;
            }
            if p as i32 == row.label && seen.insert(key) {
                table.entry(key).or_default().1 += 1;
            }
        }
    }
    table
}
fn predict(xs: &[u32], table: &Table, support: usize, penalty: usize) -> usize {
    let old = parent(xs);
    let mut choice = None;
    for (i, &x) in xs.iter().enumerate() {
        if let Some(&(wins, losses)) = table.get(&delta(xs[old], x))
            && wins >= support
            && wins > penalty * losses
        {
            if choice.is_some() {
                return old;
            }
            choice = Some(i);
        }
    }
    choice.unwrap_or(old)
}
const GRID: [(usize, usize); 9] = [
    (2, 4),
    (2, 16),
    (2, 100001),
    (5, 4),
    (5, 16),
    (5, 100001),
    (10, 4),
    (10, 16),
    (10, 100001),
];
type Scores = [(i64, i64); 9];

fn reference(train: &[Row], mask: u32) -> Result<Scores> {
    let subset: Vec<_> = train
        .iter()
        .map(|r| Row {
            year: r.year,
            label: r.label,
            options: r.options.iter().map(|m| m & mask).collect(),
        })
        .collect();
    let mut scores = [(0, 0); 9];
    for year in [2013, 2014] {
        let cut = subset.partition_point(|r| r.year < year);
        let end = subset.partition_point(|r| r.year <= year);
        ensure!(cut > 0 && cut < end, "missing fold");
        let table = fit(&subset[..cut]);
        for ((support, penalty), (wins, losses)) in GRID.into_iter().zip(&mut scores) {
            for r in &subset[cut..end] {
                let old = parent(&r.options);
                let new = predict(&r.options, &table, support, penalty);
                if old != new {
                    *wins += i64::from(new as i32 == r.label);
                    *losses += i64::from(old as i32 == r.label);
                }
            }
        }
    }
    Ok(scores)
}

// A bit denotes one support/penalty pair. Multiple matches are ambiguous,
// even if they are identical, so exclude any bit encountered twice.
fn scan(train: &[Row], mask: u32) -> Result<Scores> {
    ensure!(mask & 1 == 1, "parent field missing");
    let mut scores = [(0, 0); 9];
    let mut table = Table::new();
    let mut start = 0;
    let mut seen = Vec::new();
    for year in [2013, 2014] {
        let cut = train.partition_point(|r| r.year < year);
        let end = train.partition_point(|r| r.year <= year);
        ensure!(cut > start && cut < end, "missing fold");
        for row in &train[start..cut] {
            if row.label < 0 {
                continue;
            }
            let p = parent(&row.options);
            let base = row.options[p] & mask;
            if p != row.label as usize {
                let key = delta(base, row.options[row.label as usize] & mask);
                if key != (0, 0) {
                    table.entry(key).or_default().0 += 1;
                }
            } else {
                seen.clear();
                for x in &row.options {
                    let key = delta(base, x & mask);
                    if key != (0, 0) && !seen.contains(&key) {
                        seen.push(key);
                        table.entry(key).or_default().1 += 1;
                    }
                }
            }
        }
        start = cut;
        let mut enabled = BTreeMap::new();
        for (&key, &(wins, losses)) in &table {
            if wins < 2 {
                continue;
            }
            let mut flags = 0u16;
            for (i, (support, penalty)) in GRID.iter().enumerate() {
                if wins >= *support && wins > penalty * losses {
                    flags |= 1 << i;
                }
            }
            if flags != 0 {
                enabled.insert(key, flags);
            }
        }
        if enabled.is_empty() {
            continue;
        }
        for r in &train[cut..end] {
            if r.label < 0 {
                continue;
            }
            let p = parent(&r.options);
            let base = r.options[p] & mask;
            let (mut hit, mut multiple, mut correct) = (0u16, 0u16, 0u16);
            for (i, &x) in r.options.iter().enumerate() {
                if let Some(&bits) = enabled.get(&delta(base, x & mask)) {
                    multiple |= hit & bits;
                    hit |= bits;
                    if i as i32 == r.label {
                        correct = bits;
                    }
                }
            }
            let mut changed = hit & !multiple;
            while changed != 0 {
                let i = changed.trailing_zeros() as usize;
                scores[i].0 += i64::from(correct & (1 << i) != 0);
                scores[i].1 += i64::from(p as i32 == r.label);
                changed &= changed - 1;
            }
        }
    }
    Ok(scores)
}
fn run(request: Request, baseline: bool) -> Result<serde_json::Value> {
    let Request {
        train,
        queries,
        select,
    } = request;
    let valid = |xs: &Vec<u32>| (2..=64).contains(&xs.len()) && xs.iter().all(|x| *x < 1 << 27);
    ensure!(
        (1..=100000).contains(&train.len())
            && (1..=100000).contains(&queries.len())
            && train.windows(2).all(|w| w[0].year <= w[1].year)
            && train.iter().all(|r| (2011..=2014).contains(&r.year)
                && valid(&r.options)
                && (-1..r.options.len() as i32).contains(&r.label))
            && queries.iter().all(valid),
        "invalid fold"
    );
    let masks = if select {
        // Always retain the first-sale bit so the incumbent never changes.
        let timing = 7 << 12;
        let finance = (7 << 15) | (3 << 25);
        let terms = 63;
        vec![
            1 | timing,
            terms,
            terms | timing,
            1 | finance,
            terms | finance,
            1 | timing | finance,
            terms | timing | finance,
            32767,
            (1 << 27) - 1,
        ]
    } else {
        vec![(1 << 27) - 1]
    };
    let mut trials = Vec::new();
    let mut best = None;
    for mask in masks {
        let scores = if baseline {
            reference(&train, mask)?
        } else {
            scan(&train, mask)?
        };
        for ((support, penalty), (wins, losses)) in GRID.into_iter().zip(scores) {
            trials.push((mask, support, penalty, wins, losses));
            let score = (wins - 4 * losses, -losses);
            if best.is_none_or(|(s, _, _, _)| score > s) {
                best = Some((score, mask, support, penalty));
            }
        }
    }
    let (_, mask, support, penalty) = best.unwrap();
    let mut train = train;
    for r in &mut train {
        for x in &mut r.options {
            *x &= mask;
        }
    }
    let table = fit(&train);
    let predictions: Vec<_> = queries
        .into_iter()
        .map(|mut q| {
            for x in &mut q {
                *x &= mask;
            }
            predict(&q, &table, support, penalty)
        })
        .collect();
    Ok(
        serde_json::json!({"trials":trials,"policy":[mask,support,penalty],"predictions":predictions}),
    )
}
fn main() -> Result<()> {
    let mut data = Vec::new();
    io::stdin().take(16000001).read_to_end(&mut data)?;
    ensure!(data.len() <= 16000000, "oversize");
    let args: Vec<_> = std::env::args().skip(1).collect();
    ensure!(args.is_empty() || args == ["--reference"], "unknown option");
    serde_json::to_writer(
        io::stdout(),
        &run(serde_json::from_slice(&data)?, !args.is_empty())?,
    )?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ambiguity_and_regressions() {
        let rows: Vec<_> = (0..6)
            .map(|i| Row {
                year: 2012,
                options: vec![4, 2, 2],
                label: i32::from(i > 0),
            })
            .collect();
        let table = fit(&rows);
        assert_eq!(table[&(2, 4)], (5, 1));
        assert_eq!(predict(&[4, 2], &table, 5, 4), 1);
        assert_eq!(predict(&[4, 2], &table, 5, 16), 0);
        assert_eq!(predict(&[4, 2, 2], &table, 5, 4), 0);
        assert_eq!(predict(&[2, 4], &table, 5, 4), 0);
    }
    #[test]
    fn compare_forward_folds() {
        // Repeated challengers, disappearing fields and a sign reversal.
        let rows: Vec<_> = (0..360)
            .map(|i| Row {
                year: 2011 + i / 90,
                options: match i % 5 {
                    0 => vec![0, 4, 4],
                    1 => vec![0, 5, 4],
                    2 => vec![3, 2, 0],
                    3 => vec![0, 4],
                    _ => vec![2, 0, 4],
                },
                label: if i % 13 == 0 {
                    -1
                } else if i < 210 {
                    1
                } else {
                    0
                },
            })
            .collect();
        for m in [1, 3, 5, 7, 134217727] {
            assert_eq!(scan(&rows, m).unwrap(), reference(&rows, m).unwrap());
        }
        assert!(scan(&rows, 6).is_err());
        assert!(scan(&rows[..270], 7).is_err());
        assert!(
            scan(&rows, 7)
                .unwrap()
                .iter()
                .any(|(_, losses)| *losses > 0)
        );
    }
    #[test]
    fn reject_future_or_labelled() {
        let req = Request {
            select: false,
            train: vec![Row {
                year: 2015,
                options: vec![2, 3],
                label: 1,
            }],
            queries: vec![vec![2, 3]],
        };
        assert!(run(req, false).is_err());
        assert!(
            serde_json::from_str::<Request>(r#"{"train":[],"queries":[{"label":1}]}"#).is_err()
        );
    }
}
