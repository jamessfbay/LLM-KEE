//! Search a fixed grid of weekly order-up-to rules using completed weeks only.
use anyhow::{Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::io::{self, Read};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    demand: Vec<Vec<u32>>,
    rules: Vec<[u64; 3]>,
    penalty: u64,
}

fn target(history: &[u32], scale: u64, safety: u64) -> u64 {
    let n = history.len() as u64;
    let total = history.iter().map(|&x| u64::from(x)).sum::<u64>();
    let mad = history
        .iter()
        .map(|&x| (u64::from(x) * n).abs_diff(total))
        .sum::<u64>();
    (scale * total * n + 2 * safety * mad).div_ceil(4 * n * n)
}

fn search(r: Input) -> Result<Vec<u64>> {
    ensure!(
        (1..=64).contains(&r.rules.len()) && (1..=12).contains(&r.penalty),
        "grid"
    );
    ensure!(
        (1..=500).contains(&r.demand.len())
            && r.demand
                .iter()
                .all(|s| s.len() == 32 && s.iter().all(|&v| v <= 10_000_000)),
        "shape"
    );
    let mut costs = vec![];
    for [width, scale, safety] in r.rules {
        ensure!(
            matches!(width, 2 | 4 | 8 | 12) && (3..=6).contains(&scale) && safety <= 3,
            "rule"
        );
        let mut cost = 0;
        for sku in &r.demand {
            let mut stock = 0;
            for t in 20..32 {
                let level = target(&sku[t - width as usize..t], scale, safety);
                let available = stock.max(level);
                let sold = u64::from(sku[t]);
                stock = available.saturating_sub(sold);
                cost += stock + r.penalty * sold.saturating_sub(available);
            }
        }
        costs.push(cost);
    }
    Ok(costs)
}

fn main() -> Result<()> {
    let mut buf = vec![];
    io::stdin().take(500001).read_to_end(&mut buf)?;
    ensure!(buf.len() <= 500000, "size");
    let costs = search(serde_json::from_slice(&buf)?)?;
    serde_json::to_writer(io::stdout(), &json!(costs))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rounding_and_buffer() {
        assert_eq!(target(&[1, 2], 4, 0), 2);
        assert_eq!(target(&[0, 10], 4, 1), 8);
    }
    #[test]
    fn exclude_future() {
        let sample = |n| Input {
            demand: vec![vec![4; n]],
            rules: vec![[4, 4, 0]],
            penalty: 4,
        };
        assert!(search(sample(33)).is_err());
        assert_eq!(search(sample(32)).unwrap(), vec![0]);
    }
}
