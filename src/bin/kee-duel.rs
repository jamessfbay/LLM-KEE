//! Train a crossover policy only from settled practice contests.
//! The six original options and their three comparison slots are protected.
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    cmp::Reverse,
    collections::BTreeSet,
    io::{self, Read},
};

type Program = [[u8; 3]; 6];
type Gain = [i64; 2];
type Net = [i128; 2];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Context {
    parent: Program,
    seeds: [Program; 6],
    // Optional ordinal support from the current Qwen readout. Original seed
    // indices and the protected three comparison slots never move.
    #[serde(default)]
    support: Option<[u8; 6]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Round {
    context: Context,
    first: [Gain; 6],
    second: [Option<Gain>; 6],
    challenge: Option<[Gain; 2]>,
}

#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Gate {
    Pareto,
    Confirm,
    Rescue,
    Lazy,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    learn: bool,
    gate: Gate,
    history: Vec<Round>,
    current: Option<Context>,
}

#[derive(Default, Serialize)]
struct Memory {
    votes: [i32; 6],
    synergy: [[i32; 6]; 6],
}

#[derive(Serialize)]
struct Proposal {
    pair: [usize; 2],
    program: Program,
}

fn key(mut p: Program) -> Program {
    if p[0][0] == 2 {
        p[0][0] = 1;
    }
    p
}

fn propose(ctx: &Context, mem: &Memory, learn: bool) -> Result<Proposal> {
    let mut used = BTreeSet::new();
    for p in std::iter::once(&ctx.parent).chain(&ctx.seeds) {
        ensure!(
            p.iter()
                .all(|&[a, b, c]| a < 3 && b < 3 && (1..=3).contains(&c)),
            "invalid program"
        );
        ensure!(used.insert(key(*p)), "duplicate");
    }
    let bias = ctx.support.unwrap_or_default();
    if ctx.support.is_some() {
        let mut sorted = bias;
        sorted.sort();
        ensure!(
            sorted == [0, 1, 2, 3, 4, 5] && learn,
            "invalid model support"
        );
    }
    let base = key(ctx.parent);
    let mut pool = vec![];
    for i in 0..6 {
        for j in i + 1..6 {
            let a = key(ctx.seeds[i]);
            let b = key(ctx.seeds[j]);
            let mut merged = base;
            let mut conflicts = false;
            for k in 0..6 {
                for d in 0..3 {
                    if a[k][d] != base[k][d] && b[k][d] != base[k][d] {
                        conflicts = true;
                    }
                    merged[k][d] = if a[k][d] != base[k][d] {
                        a[k][d]
                    } else {
                        b[k][d]
                    };
                }
            }
            if !conflicts && !used.contains(&merged) {
                let score = if learn {
                    mem.votes[i] + mem.votes[j] + mem.synergy[i][j] + i32::from(bias[i] + bias[j])
                } else {
                    0
                };
                pool.push((Reverse(score), [i, j], merged));
            }
        }
    }
    let (_, pair, program) = pool
        .into_iter()
        .min()
        .ok_or_else(|| anyhow::anyhow!("no crossover"))?;
    Ok(Proposal { pair, program })
}

fn total(a: Gain, b: Gain) -> Net {
    std::array::from_fn(|i| i128::from(a[i]) + i128::from(b[i]))
}

fn dominates(a: Net, b: Net) -> bool {
    a[0] > b[0] && a[1] > b[1]
}

#[derive(Serialize)]
struct Decision {
    incumbent: Option<usize>,
    take: bool,
    pair: [usize; 2],
    child: Program,
}

fn settle(mem: &mut Memory, r: &Round, learn: bool, gate: Gate) -> Result<Decision> {
    let p = propose(&r.context, mem, learn)?;
    let mut order = [0, 1, 2, 3, 4, 5];
    order.sort_by_key(|&i| (Reverse(r.first[i][1]), Reverse(r.first[i][0]), i));
    ensure!(
        order
            .iter()
            .enumerate()
            .all(|(pos, &i)| r.second[i].is_some() == (pos < 3)),
        "invalid coverage"
    );
    let winner = (0..6)
        .filter_map(|i| {
            let net = total(r.first[i], r.second[i]?);
            dominates(net, [0; 2]).then_some((net, Reverse(i)))
        })
        .max();
    let incumbent = winner.map(|(_, Reverse(i))| i);
    let target = winner.map_or([0; 2], |v| v.0);
    let other = incumbent.and_then(|i| r.second[i]).unwrap_or_default();
    ensure!(
        r.challenge.is_none() == (gate == Gate::Lazy && incumbent.is_some()),
        "unexpected challenge coverage"
    );
    let net = r.challenge.map(|[a, b]| total(a, b));
    let take = match (net, r.challenge) {
        (Some(net), Some(challenge)) => {
            dominates(net, target)
                && match gate {
                    Gate::Pareto => true,
                    Gate::Confirm => (0..2).all(|k| challenge[1][k] >= other[k]),
                    Gate::Rescue | Gate::Lazy => incumbent.is_none(),
                }
        }
        _ => false,
    };
    // Compare only observed programs in the same window. Each window has
    // equal maximum influence despite the different population sizes.
    for (i, vote) in mem.votes.iter_mut().enumerate() {
        for panel in [r.first.map(Some), r.second] {
            if let Some(x) = panel[i] {
                let rank = panel
                    .iter()
                    .flatten()
                    .map(|y| (0..2).map(|k| x[k].cmp(&y[k]) as i32).sum::<i32>())
                    .sum::<i32>();
                *vote += rank.signum();
            }
        }
    }
    let [i, j] = p.pair;
    // Pair-specific credit uses the actual incumbent, even on a rejection.
    if let Some(net) = net {
        mem.synergy[i][j] += (0..2).map(|k| net[k].cmp(&target[k]) as i32).sum::<i32>();
    }
    let child = if take {
        p.program
    } else {
        incumbent.map_or(r.context.parent, |i| r.context.seeds[i])
    };
    Ok(Decision {
        incumbent,
        take,
        pair: p.pair,
        child,
    })
}

fn run(req: Request) -> Result<serde_json::Value> {
    ensure!(
        (1..=3).contains(&(req.history.len() + usize::from(req.current.is_some()))),
        "history bound"
    );
    let mut mem = Memory::default();
    let mut decisions = Vec::<Decision>::new();
    for r in &req.history {
        if let Some(prev) = decisions.last() {
            ensure!(prev.child == r.context.parent, "invalid lineage");
        }
        decisions.push(settle(&mut mem, r, req.learn, req.gate)?);
    }
    let proposal = if let Some(c) = req.current {
        if let Some(prev) = decisions.last() {
            ensure!(prev.child == c.parent, "invalid parent");
        }
        Some(propose(&c, &mem, req.learn)?)
    } else {
        None
    };
    Ok(serde_json::json!({"memory":mem,"proposal":proposal,"decisions":decisions}))
}

fn main() -> Result<()> {
    let mut data = Vec::new();
    io::stdin().take(32769).read_to_end(&mut data)?;
    ensure!(data.len() <= 32768, "oversize");
    serde_json::to_writer(io::stdout(), &run(serde_json::from_slice(&data)?)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn skipped_feedback_is_unknown() {
        let mut m = Memory::default();
        let mut r = sample();
        assert!(settle(&mut m, &r, true, Gate::Lazy).is_err());
        r.challenge = None;
        let decision = settle(&mut m, &r, true, Gate::Lazy).unwrap();
        assert!(!decision.take);
        assert_eq!(m.synergy, [[0; 6]; 6]);
        r.first = [[-10, -10]; 6];
        assert!(settle(&mut m, &r, true, Gate::Lazy).is_err());
    }
    #[test]
    fn model_only_changes_the_challenger() {
        let mut r = sample();
        let a = settle(&mut Memory::default(), &r, true, Gate::Pareto).unwrap();
        r.context.support = Some([0, 1, 2, 3, 4, 5]);
        let b = settle(&mut Memory::default(), &r, true, Gate::Pareto).unwrap();
        assert_eq!(b.pair, [4, 5]);
        assert_ne!(a.pair, b.pair);
        assert_eq!(a.incumbent, b.incumbent);
        r.context.support = Some([1; 6]);
        assert!(propose(&r.context, &Memory::default(), true).is_err());
    }
    fn sample() -> Round {
        let parent = [[0, 1, 2]; 6];
        let seeds = std::array::from_fn(|i| {
            let mut p = parent;
            p[i][0] = 1;
            p
        });
        Round {
            context: Context {
                parent,
                seeds,
                support: None,
            },
            first: [[1, 1]; 6],
            second: [Some([2, 2]), Some([1, 1]), Some([0, 0]), None, None, None],
            challenge: Some([[4, 4], [1, 1]]),
        }
    }

    #[test]
    fn gates_use_same_incumbent() {
        for (gate, take) in [
            (Gate::Pareto, true),
            (Gate::Confirm, false),
            (Gate::Rescue, false),
        ] {
            let d = settle(&mut Memory::default(), &sample(), true, gate).unwrap();
            assert_eq!(d.incumbent, Some(0));
            assert_eq!(d.take, take);
        }
    }
    #[test]
    fn ties_preserve_incumbent_and_missing_never_votes() {
        let mut r = sample();
        r.challenge = Some([[2, 2], [1, 1]]);
        let mut m = Memory::default();
        let d = settle(&mut m, &r, true, Gate::Pareto).unwrap();
        assert!(!d.take);
        assert_eq!(m.votes, [1, 0, -1, 0, 0, 0]);
        assert_eq!(propose(&r.context, &m, true).unwrap().pair, [0, 1]);
        r.second.swap(0, 4);
        assert!(settle(&mut m, &r, true, Gate::Pareto).is_err());
    }
    #[test]
    fn credit_changes_recombination() {
        let mut r = sample();
        r.challenge = Some([[-5, -5]; 2]);
        let mut m = Memory::default();
        settle(&mut m, &r, true, Gate::Confirm).unwrap();
        assert_eq!(propose(&r.context, &m, true).unwrap().pair, [0, 3]);
        assert_eq!(propose(&r.context, &m, false).unwrap().pair, [0, 1]);
    }
}
