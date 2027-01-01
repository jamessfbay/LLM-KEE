//! Conditional amendment repair. Each impure region learns its own next test.
//! Rows carry a fixed per-case budget distributed across comparable rivals.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::io;

type Row = (u64, u8, u16);
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    train: Vec<Row>,
    queries: Vec<u64>,
}
#[derive(Serialize)]
struct Node {
    mass: [u64; 2],
    split: Option<(usize, Box<Node>, Box<Node>)>,
}
fn quality([a, b]: [u64; 2]) -> u64 {
    // A symmetric 1/2-case prior. Use integer arithmetic, including for ties.
    (b + 512).pow(2) / (a + b + 1024)
}
fn learn(rows: &[Row], depth: usize, work: &mut u64) -> Node {
    let mut mass = [0; 2];
    for &(_, y, w) in rows {
        mass[y as usize] += u64::from(w);
    }
    let mut node = Node { mass, split: None };
    if depth == 9 || rows.len() < 6 || mass.contains(&0) {
        return node;
    }
    let mut best = quality(mass);
    let mut pick = None;
    for bit in 0..64 {
        let mut left = [0; 2];
        let mut n = 0;
        for &(x, y, w) in rows {
            if x & (1 << bit) == 0 {
                left[y as usize] += u64::from(w);
                n += 1;
            }
        }
        *work += rows.len() as u64;
        if n < 3 || rows.len() - n < 3 {
            continue;
        }
        let right = [mass[0] - left[0], mass[1] - left[1]];
        let score = quality(left) + quality(right);
        if score > best {
            best = score;
            pick = Some(bit);
        }
    }
    if let Some(bit) = pick {
        let (l, r): (Vec<_>, Vec<_>) = rows
            .iter()
            .copied()
            .partition(|&(x, _, _)| x & (1 << bit) == 0);
        node.split = Some((
            bit,
            Box::new(learn(&l, depth + 1, work)),
            Box::new(learn(&r, depth + 1, work)),
        ));
    }
    node
}
fn predict(mut node: &Node, x: u64, depth: usize) -> u32 {
    for _ in 0..depth {
        let Some((b, l, r)) = &node.split else { break };
        node = if x & (1 << b) == 0 { l } else { r };
    }
    let [neg, pos] = node.mass;
    (1_000_000 * (pos + 512) / (pos + neg + 1024)) as u32
}
#[derive(Serialize)]
struct Output {
    tree: Node,
    work: u64,
    predictions: Vec<Vec<u32>>,
}
fn fit(data: Input) -> Result<Output> {
    ensure!(
        (1..=300_000).contains(&data.train.len())
            && data.queries.len() <= 1_000_000
            && data
                .train
                .iter()
                .all(|&(_, y, w)| y < 2 && (1..=1024).contains(&w)),
        "invalid fit"
    );
    let mut work = 0;
    let tree = learn(&data.train, 0, &mut work);
    let predictions = [3, 5, 7, 9]
        .iter()
        .map(|&d| data.queries.iter().map(|&x| predict(&tree, x, d)).collect())
        .collect();
    Ok(Output {
        tree,
        work,
        predictions,
    })
}
fn main() -> Result<()> {
    serde_json::to_writer(
        io::stdout().lock(),
        &fit(serde_json::from_reader(io::stdin().lock())?)?,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pure_or_rare_regions_stop() {
        let mut cost = 0;
        let leaf = learn(&[(1, 0, 1024); 50], 0, &mut cost);
        assert!(leaf.split.is_none());
        assert_eq!(cost, 0);
        assert!(
            learn(&[(0, 0, 10), (1, 1, 1024)], 0, &mut cost)
                .split
                .is_none()
        );
    }
    #[test]
    fn prefers_first_equivalent_split_and_handles_high_bit() {
        let mut rows = vec![(0, 0, 1024); 8];
        rows.extend([(1 << 63, 1, 1024); 8]);
        let mut cost = 0;
        let tree = learn(&rows, 0, &mut cost);
        assert_eq!(tree.split.as_ref().unwrap().0, 63);
        assert!(predict(&tree, 1 << 63, 1) > 500000 && predict(&tree, 0, 1) < 500000);
        assert_eq!(cost, 16 * 64);
        rows.iter_mut().for_each(|r| r.0 |= r.0 >> 63);
        assert_eq!(learn(&rows, 0, &mut cost).split.unwrap().0, 0);
    }
    #[test]
    fn invalid_weights_and_labels_fail() {
        for row in [(1, 2, 1), (0, 0, 0), (1, 1, 1025)] {
            assert!(
                fit(Input {
                    train: vec![row],
                    queries: vec![]
                })
                .is_err()
            );
        }
    }
}
