//! Offline transfer of method comparisons, never feature or label identities.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::io;

const N: usize = 12;
const ORDER: [usize; N] = [5, 2, 8, 6, 0, 9, 4, 1, 10, 7, 3, 11];
type Rank = [i32; N];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    train: Vec<(Vec<usize>, i64)>,
    tune: Vec<(Vec<usize>, i64)>,
    queries: Vec<Vec<usize>>,
    history: Vec<Rank>,
    budget: usize,
    diverse: bool,
}
#[derive(Serialize)]
struct Output {
    feedback: Option<Rank>,
    comparisons: Rank,
    chosen: usize,
    losses: [u64; N],
    orders: Vec<[usize; N]>,
    scores: Vec<Vec<i64>>,
    pairs: usize,
}
fn update(loss: &[u64; N]) -> Rank {
    std::array::from_fn(|j| loss.iter().map(|x| x.cmp(&loss[j]) as i32).sum())
}
fn prioritize(history: &[Rank]) -> [usize; N] {
    let mut ids = ORDER;
    ids.sort_by_key(|&i| -history.iter().map(|v| v[i]).sum::<i32>());
    ids
}
// Once a source already has a strong option, spend the next slot on the
// largest remaining improvement across the historical task rankings.
fn portfolio(history: &[Rank], diverse: bool) -> [usize; N] {
    let mut ids = prioritize(history);
    let mut priority = [0; N];
    for (pos, &i) in ids.iter().enumerate() {
        priority[i] = pos;
    }
    if diverse {
        let mut best = vec![-12; history.len()];
        for k in 0..N {
            ids[k..].sort_by_key(|&i| {
                -history
                    .iter()
                    .zip(&best)
                    .map(|(v, b)| (v[i] - b).max(0))
                    .sum::<i32>()
            });
            for (v, b) in history.iter().zip(&mut best) {
                *b = (*b).max(v[ids[k]]);
            }
            // Preserve the frozen global rank as the deterministic tie break.
            ids[k + 1..].sort_by_key(|&i| priority[i]);
        }
    }
    ids
}
fn run(job: Input) -> Result<Output> {
    let Input {
        train,
        tune,
        queries,
        history,
        budget,
        diverse,
    } = job;
    ensure!(
        !train.is_empty() && !tune.is_empty() && train.len() + tune.len() + queries.len() <= 200000,
        "size"
    );
    let width = train[0].0.len();
    ensure!(
        (2..=10).contains(&width) && train.iter().chain(&tune).all(|(_, y)| matches!(y, 0 | 1)),
        "invalid data"
    );
    ensure!(
        train
            .iter()
            .chain(&tune)
            .map(|(x, _)| x)
            .chain(&queries)
            .all(|x| x.len() == width && x.iter().all(|&v| v < 8)),
        "features"
    );
    ensure!(
        history.len() <= 32
            && history
                .iter()
                .all(|v| v.iter().all(|i| (-11..=11).contains(i)) && v.iter().sum::<i32>() == 0),
        "credit"
    );
    let mut pairs = vec![];
    for i in 0..width {
        for j in 0..i {
            pairs.push((i, j));
        }
    }
    let mut hist = vec![[(0i64, 0i64); 64]; pairs.len()];
    let mut positives = 0;
    for (xs, y) in &train {
        positives += y;
        for (row, &(a, b)) in hist.iter_mut().zip(&pairs) {
            let cell = &mut row[8 * xs[a] + xs[b]];
            cell.0 += y;
            cell.1 += 1;
        }
    }
    let mean = 10000 * positives / train.len() as i64;
    ensure!(matches!(budget, 1 | 3 | 12), "budget");
    let order = portfolio(&history, diverse);
    let active = &order[..budget];
    let predict = |xs: &[usize]| -> [i64; N] {
        let mut sums = [0i64; N];
        for (row, &(a, b)) in hist.iter().zip(&pairs) {
            let (y, n) = row[8 * xs[a] + xs[b]];
            for &id in active {
                let k = [1, 8, 64, 512][id % 4];
                sums[id] += (10000 * y + mean * k) / (n + k);
            }
        }
        for &id in active {
            let marginal = sums[id] / pairs.len() as i64;
            sums[id] = (mean + (marginal - mean) * [1, 2, 4][id / 4]).clamp(0, 10000);
        }
        sums
    };
    let mut losses = [0; N];
    for (xs, y) in &tune {
        let scores = predict(xs);
        for &id in active {
            losses[id] += (10000 * y - scores[id]).unsigned_abs().pow(2);
        }
    }
    let chosen = *active.iter().min_by_key(|&&i| (losses[i], i)).unwrap();
    let mut scores = vec![Vec::new(); N];
    for x in &queries {
        let predictions = predict(x);
        for &id in active {
            scores[id].push(predictions[id]);
        }
    }
    let orders = (0..=history.len())
        .map(|i| portfolio(&history[..i], diverse))
        .collect();
    let mut comparisons = [0; N];
    for &j in active {
        comparisons[j] = active
            .iter()
            .map(|&i| losses[i].cmp(&losses[j]) as i32)
            .sum();
    }
    Ok(Output {
        comparisons,
        feedback: (budget == N).then(|| update(&losses)),
        chosen,
        losses,
        orders,
        scores,
        pairs: pairs.len(),
    })
}
fn main() -> Result<()> {
    let job = serde_json::from_reader(io::stdin().lock())?;
    serde_json::to_writer(io::stdout().lock(), &run(job)?)?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn job() -> Input {
        Input {
            train: vec![(vec![0, 1], 0), (vec![1, 0], 1)],
            tune: vec![(vec![0, 1], 0)],
            queries: vec![vec![7, 7]],
            history: vec![],
            budget: N,
            diverse: false,
        }
    }
    #[test]
    fn unobserved_cell() {
        let out = run(job()).unwrap();
        assert!(out.scores.iter().all(|v| v == &[5000]));
    }
    #[test]
    fn symmetric_and_stable() {
        let mut loss = [22; N];
        loss[11] = 1;
        let f = update(&loss);
        assert_eq!(f[11], 11);
        assert_eq!(f.iter().sum::<i32>(), 0);
        assert_eq!(prioritize(&[f])[0], 11);
        assert_eq!(prioritize(&[f, f.map(|i| -i)]), ORDER);
    }
    #[test]
    fn cap_prevents_feedback_leaks() {
        let mut req = job();
        req.budget = 3;
        let out = run(req).unwrap();
        assert!(out.feedback.is_none());
        for &j in &ORDER[3..] {
            assert_eq!(out.comparisons[j], 0);
        }
        assert_eq!(out.comparisons.iter().sum::<i32>(), 0);
        assert_eq!(out.scores.iter().filter(|p| !p.is_empty()).count(), 3);
        assert!(ORDER[..3].contains(&out.chosen));
    }
    #[test]
    fn complementary_methods() {
        let mut a = [0; N];
        a[0] = 9;
        a[1] = 8;
        a[2] = -1;
        let mut b = [0; N];
        b[0] = 1;
        b[1] = 1;
        b[2] = 7;
        assert_eq!(&portfolio(&[a, b], false)[..2], &[0, 1]);
        assert_eq!(&portfolio(&[a, b], true)[..2], &[0, 2]);
    }
    #[test]
    fn reject() {
        let mut req = job();
        req.queries[0][0] = 8;
        assert!(run(req).is_err());
        let mut req = job();
        req.history.push([1; N]);
        assert!(run(req).is_err());
    }
    #[test]
    fn future_blind() {
        let mut a = job();
        let baseline = run(job()).unwrap();
        a.queries.clear();
        let other = run(a).unwrap();
        assert_eq!(baseline.feedback, other.feedback);
        assert_eq!(baseline.losses, other.losses);
    }
}
