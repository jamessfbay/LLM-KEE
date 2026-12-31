//! Stateless JSON worker for the offline contextual search experiment.
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, HashMap, HashSet},
    io,
};

const DAYS: usize = 28;
const OFFSETS: [usize; 3] = [84, 56, 28];
const BUDGET: usize = 6;
type Features = BTreeMap<String, String>;
type Schedule = [usize; BUDGET];
type Program = Vec<Rule>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    context: Features,
    rewards: Vec<usize>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    context: Features,
}
#[derive(Clone, Deserialize, Serialize, Hash, Eq, PartialEq, Debug)]
struct Rule(Vec<String>, usize, usize);
#[derive(Deserialize)]
struct Review {
    rule: Rule,
    losses: usize,
    receipt: String,
}
#[derive(Serialize)]
struct Lesson {
    parent: Program,
    candidate: Program,
    operator_credit: Vec<i64>,
    features: Vec<String>,
    prior_reviews: Vec<String>,
    folds: Vec<[usize; 3]>,
    budget: usize,
    production_authorized: bool,
}
#[derive(Serialize)]
struct Submission {
    rule: Rule,
    scores: Vec<usize>,
    choices: Vec<usize>,
}

fn validate(rows: &[Row]) -> Result<()> {
    ensure!((1..=10000).contains(&rows.len()), "invalid history size");
    let first = &rows[0];
    ensure!(
        (1..=8).contains(&first.context.len()) && (2..=128).contains(&first.rewards.len()),
        "invalid panel dimensions"
    );
    ensure!(
        rows.iter()
            .all(|r| r.context.keys().eq(first.context.keys())
                && r.rewards.len() == first.rewards.len()
                && r.rewards.iter().all(|&v| v <= 1)),
        "inconsistent context or binary rewards"
    );
    Ok(())
}
impl Rule {
    fn signature(&self) -> Result<Self> {
        let mut key = self.clone();
        key.0.sort();
        ensure!(
            key.0.len() <= 2
                && key.0.windows(2).all(|w| w[0] != w[1])
                && matches!(self.1, 0 | 28 | 84)
                && matches!(self.2, 0 | 3 | 6),
            "unknown rule"
        );
        Ok(key)
    }
    fn key<'a>(&self, c: &'a Features) -> Result<Vec<&'a str>> {
        self.0
            .iter()
            .map(|f| c.get(f).map(String::as_str).context("missing feature"))
            .collect()
    }
    fn predict<'a>(
        &self,
        rows: &[Row],
        queries: impl Iterator<Item = &'a Features>,
    ) -> Result<Vec<usize>> {
        self.signature()?;
        let rows = if self.1 == 0 {
            rows
        } else {
            &rows[rows.len().saturating_sub(self.1)..]
        };
        let n = rows.first().context("empty training set")?.rewards.len();
        let mut total = vec![0; n];
        let mut hits = HashMap::new();
        for row in rows {
            let count = hits
                .entry(self.key(&row.context)?)
                .or_insert_with(|| vec![0; n]);
            for (i, &r) in row.rewards.iter().enumerate() {
                count[i] += r;
                total[i] += r;
            }
        }
        queries
            .map(|q| {
                let group = hits.get(&self.key(q)?);
                // Preserve the first option on ties. Unseen contexts use global counts.
                Ok((0..n)
                    .min_by_key(|&i| {
                        Reverse(group.map_or(total[i], |g| g[i] * rows.len() + self.2 * total[i]))
                    })
                    .unwrap())
            })
            .collect()
    }
    fn score(&self, rows: &[Row]) -> Result<usize> {
        ensure!(rows.len() > DAYS, "insufficient scoring history");
        let (train, valid) = rows.split_at(rows.len() - DAYS);
        let choices = self.predict(train, valid.iter().map(|r| &r.context))?;
        Ok(hits(valid, &choices))
    }
}
fn hits(valid: &[Row], choices: &[usize]) -> usize {
    valid.iter().zip(choices).map(|(r, &i)| r.rewards[i]).sum()
}
fn revise(program: Program, reviews: &[Review]) -> Result<Program> {
    let mut used = HashSet::new();
    for r in reviews.iter().filter(|r| r.losses > 0) {
        used.insert(r.rule.signature()?);
    }
    program
        .into_iter()
        .map(|rule| {
            for horizon in [rule.1, 0, 28, 84] {
                for weight in [rule.2, 3, 6, 0] {
                    let trial = Rule(rule.0.clone(), horizon, weight);
                    if used.insert(trial.signature()?) {
                        return Ok(trial);
                    }
                }
            }
            anyhow::bail!("search grammar exhausted")
        })
        .collect()
}
fn propose(rows: &[Row], parent: Option<Program>, reviews: &[Review]) -> Result<Lesson> {
    ensure!(rows.len() >= 168, "need at least 168 settled observations");
    let fields: Vec<_> = rows[0].context.keys().cloned().collect();
    let n = fields.len();
    ensure!(n >= 2, "expected two to eight contextual features");
    let mut probes = vec![Rule(vec![], 0, 0)];
    probes.extend(fields.iter().map(|f| Rule(vec![f.clone()], 0, 0)));
    probes.extend([Rule(vec![], 28, 0), Rule(vec![], 84, 0)]);
    let mut folds = Vec::new();
    for rule in &probes {
        let mut series = [0; 3];
        for (i, end) in OFFSETS.iter().enumerate() {
            series[i] = rule.score(&rows[..rows.len() - end])?;
        }
        folds.push(series);
    }
    let credit: Vec<i64> = folds
        .iter()
        .map(|s| {
            (0..3)
                .map(|i| (i as i64 + 1) * (s[i] as i64 - folds[0][i] as i64))
                .sum()
        })
        .collect();
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by_key(|i| Reverse(credit[i + 1]));
    let mut recent = [0, n + 1, n + 2];
    recent.sort_by_key(|&i| Reverse(credit[i]));
    let [a, b, _] = recent.map(|i| probes[i].1);
    let f = |i: usize| fields[order[i]].clone();
    let pair = |i: usize| vec![f(i), f(i + 1)];
    let rules = vec![
        Rule(vec![f(0)], a, 0),
        Rule(vec![f(1)], a, 0),
        Rule(pair(0), a, 3),
        Rule(pair(n - 2), a, 6),
        Rule(vec![f(0)], b, 3),
        Rule(pair(0), b, 0),
    ];
    probes.push(Rule(fields[..2].to_vec(), 0, 3));
    probes.truncate(BUDGET);
    Ok(Lesson {
        parent: parent.unwrap_or(probes),
        candidate: revise(rules, reviews)?,
        operator_credit: credit,
        features: fields,
        prior_reviews: reviews.iter().map(|r| r.receipt.clone()).collect(),
        folds,
        budget: BUDGET,
        production_authorized: false,
    })
}
fn search(
    rows: &[Row],
    queries: &[Query],
    programs: &[Program],
    cached: bool,
) -> Result<Vec<Submission>> {
    // Caches never cross a train/query split.
    let mut scores_by_rule = HashMap::new();
    let mut predictions = HashMap::new();
    programs
        .iter()
        .map(|p| {
            let mut unique = HashSet::new();
            ensure!(p.len() == BUDGET, "invalid search budget");
            let mut scores = Vec::new();
            for rule in p {
                ensure!(unique.insert(rule.signature()?), "duplicate rule");
                if !cached || !scores_by_rule.contains_key(rule) {
                    scores_by_rule.insert(rule, rule.score(rows)?);
                }
                scores.push(scores_by_rule[rule]);
            }
            let winner = &p[(0..BUDGET).min_by_key(|&i| Reverse(scores[i])).unwrap()];
            if !cached || !predictions.contains_key(winner) {
                predictions.insert(
                    winner,
                    winner.predict(rows, queries.iter().map(|q| &q.context))?,
                );
            }
            Ok(Submission {
                rule: winner.clone(),
                scores,
                choices: predictions[winner].clone(),
            })
        })
        .collect()
}

fn valid_schedule(schedule: &Schedule) -> bool {
    schedule.iter().all(|&x| x < 2 * BUDGET)
        && schedule.iter().collect::<HashSet<_>>().len() == BUDGET
}

fn compile(pool: &[Rule], schedule: &Schedule) -> Result<Program> {
    ensure!(
        pool.len() == 2 * BUDGET && valid_schedule(schedule),
        "invalid optimizer"
    );
    revise(schedule.iter().map(|&i| pool[i].clone()).collect(), &[])
}

fn neighbors(parent: Schedule, rejected: &HashSet<Schedule>) -> Result<Vec<Schedule>> {
    ensure!(valid_schedule(&parent), "invalid optimizer");
    let mut schedules = vec![];
    for slot in 0..BUDGET {
        for gene in 0..2 * BUDGET {
            if parent.contains(&gene) {
                continue;
            }
            let mut child = parent;
            child[slot] = gene;
            if !rejected.contains(&child) {
                schedules.push(child);
            }
        }
    }
    Ok(schedules)
}

fn optimize(
    history: &[Row],
    parent: Schedule,
    rejected: HashSet<Schedule>,
    cached: bool,
) -> Result<Value> {
    ensure!(
        history.len() >= 252,
        "insufficient history for three nested folds"
    );
    let mut schedules = vec![parent];
    schedules.extend(neighbors(parent, &rejected)?);
    ensure!(schedules.len() > 1, "no remaining optimizer");
    let mut totals = vec![0; schedules.len()];
    for offset in OFFSETS {
        let (train, later) = history.split_at(history.len() - offset);
        let valid = &later[..DAYS];
        let queries: Vec<_> = valid
            .iter()
            .map(|r| Query {
                context: r.context.clone(),
            })
            .collect();
        let lesson = propose(train, None, &[])?;
        let mut pool = lesson.parent;
        pool.extend(lesson.candidate);
        let programs = schedules
            .iter()
            .map(|s| compile(&pool, s))
            .collect::<Result<Vec<_>>>()?;
        for (total, submission) in totals
            .iter_mut()
            .zip(search(train, &queries, &programs, cached)?)
        {
            *total += hits(valid, &submission.choices);
        }
    }
    let best = (1..schedules.len())
        .min_by_key(|&i| Reverse(totals[i]))
        .unwrap();
    Ok(
        json!({"schedule":schedules[best],"parent_score":totals[0],"score":totals[best],
 "proposals":schedules.len()-1,"validation_cases":DAYS*OFFSETS.len(),"production_authorized":false}),
    )
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Neighbors {
        parent: Schedule,
        rejected: HashSet<Schedule>,
    },
    Compile {
        parent: Box<[Rule; BUDGET]>,
        candidate: Box<[Rule; BUDGET]>,
        schedule: Schedule,
    },
    Revise {
        program: Program,
        failures: Vec<Review>,
    },
    Propose {
        history: Vec<Row>,
        parent: Option<Program>,
        failures: Vec<Review>,
    },
    Search {
        history: Vec<Row>,
        queries: Vec<Query>,
        programs: Vec<Program>,
    },
    Predict {
        history: Vec<Row>,
        queries: Vec<Query>,
        rule: Rule,
    },
    Optimize {
        history: Vec<Row>,
        parent: Schedule,
        rejected: HashSet<Schedule>,
        cached: bool,
    },
}
fn run(request: Request) -> Result<Value> {
    match request {
        Request::Neighbors { parent, rejected } => Ok(json!(neighbors(parent, &rejected)?)),
        Request::Compile {
            parent,
            candidate,
            schedule,
        } => {
            let mut pool = Vec::from(*parent);
            pool.extend(*candidate);
            Ok(json!(compile(&pool, &schedule)?))
        }
        Request::Revise { program, failures } => Ok(json!(revise(program, &failures)?)),
        Request::Propose {
            history,
            parent,
            failures,
        } => {
            validate(&history)?;
            Ok(json!(propose(&history, parent, &failures)?))
        }
        Request::Search {
            history,
            queries,
            programs,
        } => {
            validate(&history)?;
            Ok(json!(search(&history, &queries, &programs, true)?))
        }
        Request::Predict {
            history,
            queries,
            rule,
        } => {
            validate(&history)?;
            Ok(json!(
                rule.predict(&history, queries.iter().map(|q| &q.context))?
            ))
        }
        Request::Optimize {
            history,
            parent,
            rejected,
            cached,
        } => {
            validate(&history)?;
            optimize(&history, parent, rejected, cached)
        }
    }
}
fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--source-id") {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        hash.update(include_bytes!("kee-search.rs"));
        hash.update(include_bytes!("../../Cargo.toml"));
        hash.update(include_bytes!("../../Cargo.lock"));
        println!("{:x}", hash.finalize());
        return Ok(());
    }
    let result = run(serde_json::from_reader(io::stdin().lock())?)?;
    serde_json::to_writer(io::stdout().lock(), &result)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn history() -> Vec<Row> {
        (0..252)
            .map(|i| Row {
                context: Features::from([
                    ("a".into(), (i % 2).to_string()),
                    ("b".into(), (i / 2 % 2).to_string()),
                ]),
                rewards: vec![1, 1],
            })
            .collect()
    }
    #[test]
    fn schedule_contract() -> Result<()> {
        let parent = [0, 1, 2, 3, 4, 5];
        let edits = neighbors(parent, &HashSet::new())?;
        assert_eq!(edits.len(), 36);
        assert!(neighbors([0; BUDGET], &HashSet::new()).is_err());
        let lesson = propose(&history(), None, &[])?;
        let mut pool = lesson.parent.clone();
        pool.extend(lesson.candidate);
        assert_eq!(compile(&pool, &parent)?, lesson.parent);
        assert!(compile(&pool, &[0, 1, 2, 3, 4, 12]).is_err());
        assert!(optimize(&history(), parent, edits.into_iter().collect(), true).is_err());
        Ok(())
    }

    #[test]
    fn tie_break_and_rejection() -> Result<()> {
        let rows = history();
        let parent = [0, 1, 2, 3, 4, 5];
        let first = [6, 1, 2, 3, 4, 5];
        let result = optimize(&rows, parent, HashSet::new(), true)?;
        assert_eq!(result["schedule"], json!(first));
        assert_eq!(result["score"], 84);
        assert_eq!(result["production_authorized"], false);
        let rejected = HashSet::from([first]);
        let next = optimize(&rows, parent, rejected.clone(), true)?;
        assert_eq!(next["schedule"], json!([7, 1, 2, 3, 4, 5]));
        assert_eq!(next, optimize(&rows, parent, rejected, false)?);
        assert!(optimize(&rows[..251], parent, HashSet::new(), true).is_err());
        Ok(())
    }
    #[test]
    fn refuses_labels_and_nonbinary_data() {
        assert!(serde_json::from_value::<Query>(json!({"context":{},"rewards":[1,0]})).is_err());
        let mut rows = history();
        rows[1].rewards[0] = 2;
        assert!(validate(&rows).is_err());
    }
    #[test]
    fn reversed_pair_veto_and_exhaustion() -> Result<()> {
        let rule = Rule(vec!["a".into(), "b".into()], 0, 0);
        let veto = Review {
            rule: Rule(vec!["b".into(), "a".into()], 0, 0),
            losses: 1,
            receipt: "prior".into(),
        };
        assert_eq!(revise(vec![rule.clone()], &[veto])?[0].2, 3);
        assert!(revise(vec![rule; 10], &[]).is_err());
        Ok(())
    }
}
