//! Scope-isolated NOX learner and independent evaluator workers.
use super::*;
use experience as ex;
use reqwest::blocking::{Client, Response};
use std::time::Duration;
fn var(k: &str) -> String {
    env::var(k).unwrap_or_default().trim().to_owned()
}
fn required(k: &str) -> Result<String> {
    let v = var(k);
    ensure!(!v.is_empty(), "{k} is required");
    Ok(v)
}
fn number(k: &str, default: u64) -> Result<u64> {
    let v = var(k);
    Ok(if v.is_empty() { default } else { v.parse()? })
}
struct Service {
    url: String,
    token: String,
}
impl Service {
    fn from_env(prefix: &str) -> Result<Option<Self>> {
        let url = var(&format!("NOX_KEE_{prefix}_URL"));
        let token = var(&format!("NOX_KEE_{prefix}_TOKEN"));
        ensure!(
            url.is_empty() == token.is_empty(),
            "{prefix} URL and token must be set together"
        );
        if url.is_empty() {
            return Ok(None);
        }
        ensure!(
            matches!(reqwest::Url::parse(&url)?.scheme(), "http" | "https"),
            "invalid {prefix} URL"
        );
        Ok(Some(Self {
            url: url.trim_end_matches('/').to_string(),
            token,
        }))
    }
}
pub struct Worker {
    client: Client,
    state: Service,
    practice: Option<Service>,
    replay: Option<Service>,
    scope: V,
    schema: String,
    retrieval: String,
    timeout: u64,
    interval: u64,
    batch: u64,
    evaluator: bool,
}
fn decode(r: Response) -> Result<V> {
    let result: V = r.error_for_status()?.json()?;
    ensure!(result.is_object(), "expected NOX response object");
    Ok(result)
}

// NOX verifies runner attestations. Keep the two sealed handoffs outside the
// v3.5 PracticeRun so existing run hashes and legacy event readers still work.
fn paired_case(plan: &V, start: &V, run: &V, pair: &V) -> Result<V> {
    let parent = &pair["parent"];
    let candidate = &pair["candidate"];
    let fixture = s(&pair["fixture_hash"]);
    ensure!(
        fixture.len() == 64 && fixture.bytes().all(|b| b.is_ascii_hexdigit()),
        "missing or invalid paired fixture hash"
    );
    for (arm, h) in [("parent", parent), ("candidate", candidate)] {
        let record = ex::complete(start, h)?;
        ensure!(
            h["handoff_mode"] == "reconstructed" && h["promotion_eligible"] == false,
            "promotable practice rejected"
        );
        let mut tag = format!(
            "nox:practice-arm-v1:{arm}:{}:{fixture}",
            s(&plan["plan_hash"])
        );
        if arm == "candidate" {
            ensure!(
                record == *run,
                "candidate does not match completed practice"
            );
            tag.push(':');
            tag.push_str(s(&parent["handoff_hash"]));
        }
        let refs = a(&h["action_refs"]);
        ensure!(
            refs.iter()
                .filter(|r| s(r).starts_with("nox:practice:"))
                .count()
                == 1
                && refs
                    .iter()
                    .filter(|r| s(r).starts_with("nox:practice-arm-"))
                    .count()
                    == 1
                && refs.contains(&json!(tag)),
            "unbound or ambiguous practice arm"
        );
    }
    for key in [
        "id",
        "source_run_id",
        "verifier_report_hash",
        "outcome_hash",
    ] {
        ensure!(
            parent[key] != candidate[key],
            "reused practice evidence: {key}"
        );
    }
    let baseline = parent["verdict"] == "pass";
    let passed = candidate["verdict"] == "pass";
    Ok(merge(
        select(run, &["tenant_id", "domain"]),
        json!({
            "id": format!("paired_{}", ex::digest(&json!([run["run_hash"], candidate["handoff_hash"]]))),
            "supports_candidate": passed && !baseline,
            "is_counterexample": !passed,
            "parent_succeeded": baseline,
            "candidate_succeeded": passed,
            "negative_transfer": baseline && !passed
        }),
    ))
}

fn practice_dataset(plan: &V, completed: &[V], events: &[V]) -> Result<Option<V>> {
    ex::validate_batch(plan, completed)?;
    let mut cases = vec![];
    for start in ex::begin(plan)? {
        let run = completed
            .iter()
            .find(|r| r["practice_task_id"] == start["practice_task_id"])
            .context("missing practice task")?;
        let event = events
            .iter()
            .rev()
            .find(|e| e["event_type"] == "practice.completed" && e["subject_id"] == run["id"])
            .context("missing practice event")?;
        let Some(pair) = event.get("paired_evidence").filter(|v| !v.is_null()) else {
            return Ok(None);
        };
        cases.push(paired_case(plan, &start, run, pair)?);
    }
    Ok(Some(ex::dataset(&cases)?))
}

fn bootstrap_dataset(r: &V) -> Result<V> {
    // v3.5 requires a nonempty dataset even to request a curriculum.
    ex::dataset(&[merge(
        select(r, &["tenant_id", "domain"]),
        json!({
            "id": format!("bootstrap_unmeasured_{}", s(&r["id"])),
            "supports_candidate": false,
            "parent_succeeded": false,
            "candidate_succeeded": false
        }),
    )])
}

impl Worker {
    pub fn from_env(evaluator: bool) -> Result<Self> {
        let tenant =
            required("NOX_KEE_TENANT_ID").or_else(|_| required("NOX_DEFAULT_TENANT_ID"))?;
        let domain = required("NOX_KEE_DOMAIN")?;
        let binding =
            env::var("NOX_KEE_MEMORY_BINDING").unwrap_or_else(|_| format!("kee-{domain}"));
        ensure!(
            !matches!(binding.as_str(), "" | "." | ".."),
            "invalid memory binding"
        );
        let token = required(if evaluator {
            "NOX_EXPERIENCE_EVALUATOR_TOKEN"
        } else {
            "NOX_LEARNER_TOKEN"
        })?;
        let schema = var("NOX_KEE_SCHEMA_HASH");
        ensure!(
            !evaluator || (schema.len() == 64 && schema.bytes().all(|x| x.is_ascii_hexdigit())),
            "invalid NOX_KEE_SCHEMA_HASH"
        );
        let url = env::var("NOX_V3_INTERNAL_URL")
            .unwrap_or_else(|_| "http://state-engine:4318".into())
            .trim_end_matches('/')
            .to_string();
        let (practice, replay) = if evaluator {
            (
                Service::from_env("PRACTICE_RUNNER")?,
                Service::from_env("MEMORY_REPLAY")?,
            )
        } else {
            (None, None)
        };
        Ok(Self {
            client: generation::client()?,
            scope: json!({"tenant_id": tenant, "domain": domain, "memory_binding": binding}),
            state: Service { url, token },
            practice,
            replay,
            schema,
            retrieval: env::var("NOX_KEE_RETRIEVAL_VERSION")
                .unwrap_or_else(|_| "kee-conditional-memory-v1".into()),
            timeout: number("NOX_KEE_PRACTICE_TIMEOUT_SECONDS", 120)?.clamp(5, 900),
            batch: number("NOX_KEE_BATCH_SIZE", 25)?.clamp(1, 200),
            interval: number(
                if evaluator {
                    "NOX_KEE_EVOLUTION_INTERVAL_SECONDS"
                } else {
                    "NOX_KEE_LEARNING_INTERVAL_SECONDS"
                },
                60,
            )?
            .max(5),
            evaluator,
        })
    }
    fn request(&self, path: &str, params: &[(&str, u64)], payload: Option<&V>) -> Result<Response> {
        let url = format!("{}/api/v3.5/{path}", self.state.url);
        let req = if let Some(v) = payload {
            self.client.post(url).json(v)
        } else {
            self.client.get(url)
        };
        Ok(req
            .query(&[
                ("tenant_id", s(&self.scope["tenant_id"])),
                ("domain", s(&self.scope["domain"])),
            ])
            .query(params)
            .timeout(Duration::from_secs(20))
            .bearer_auth(&self.state.token)
            .header(
                "X-NOX-Actor",
                if self.evaluator {
                    "kee:independent-evolution-worker-v1"
                } else {
                    "kee:experience-worker-v1"
                },
            )
            .send()?)
    }
    fn post(&self, path: &str, v: &V) -> Result<()> {
        decode(self.request(path, &[], Some(v))?)?;
        Ok(())
    }
    fn pages(&self, path: &str) -> Result<Vec<V>> {
        let mut items = vec![];
        let mut after = 0;
        loop {
            let page = decode(self.request(path, &[("after", after), ("limit", 200)], None)?)?;
            items.extend_from_slice(a(&page["items"]));
            if page["next"].is_null() {
                return Ok(items);
            }
            let next = page["next"]
                .as_u64()
                .or_else(|| s(&page["next"]).parse().ok())
                .context("invalid next cursor")?;
            ensure!(next > after, "stalled cursor");
            after = next
        }
    }
    fn scoped(&self, x: &V) -> Result<()> {
        for k in ["tenant_id", "domain"] {
            ensure!(x[k] == self.scope[k], "scope mismatch: {k}")
        }
        if let Some(b) = x.get("memory_binding") {
            ensure!(b == &self.scope["memory_binding"], "wrong memory binding")
        }
        Ok(())
    }
    fn active(&self) -> Result<(V, V)> {
        let mut url = reqwest::Url::parse("http://localhost/memory-artifacts")?;
        url.path_segments_mut()
            .unwrap()
            .push(s(&self.scope["memory_binding"]));
        let path = &url.path()[1..];
        let r = self.request(&format!("{path}/active"), &[], None)?;
        let genesis = r.status().as_u16() == 404;
        let response = if genesis {
            ensure!(
                r.text()?.contains("Active memory artifact not found"),
                "unexpected 404"
            );
            decode(self.request(&format!("{path}/genesis"), &[], None)?)?
        } else {
            decode(r)?
        };
        let raw = &response[if genesis { "canonical" } else { "artifact" }];
        self.scoped(raw)?;
        let snap = if genesis || raw["artifact_uri"] == "nox://memory/genesis" {
            ex::snapshot(&self.scope, &[])?
        } else {
            ex::check("FrozenMemoryArtifact", raw)?;
            ensure!(raw["status"] == "active", "non-active memory");
            ex::snapshot(raw, a(&raw["experiences"]))?
        };
        ensure!(
            snap["snapshot_hash"] == response["artifact_hash"],
            "NOX memory hash mismatch"
        );
        Ok((
            snap,
            if genesis {
                response["artifact_id"].clone()
            } else {
                raw["id"].clone()
            },
        ))
    }
    fn learn(&self) -> Result<usize> {
        let page = decode(self.request(
            "actor-learning-handoffs/pending",
            &[("limit", self.batch)],
            None,
        )?)?;
        let items = a(&page["items"]);
        for h in items {
            self.scoped(h)?;
            ex::check("ActorLearningHandoff", h)?
        }
        for h in items {
            let (snap, _) = self.active()?;
            self.post("experience-batches", &ex::atomic_batch(h, &snap)?)?
        }
        Ok(items.len())
    }
    fn external(&self, svc: &Service, path: &str, actor: &str, x: V) -> Result<Option<V>> {
        let r = self
            .client
            .post(format!("{}/v1/{path}", svc.url))
            .bearer_auth(&svc.token)
            .header("X-NOX-Actor", actor)
            .timeout(Duration::from_secs(self.timeout))
            .json(&x)
            .send()?;
        if matches!(r.status().as_u16(), 404 | 409 | 425) {
            return Ok(None);
        }
        let data = decode(r)?;
        if matches!(s(&data["status"]), "not_ready" | "pending") {
            return Ok(None);
        }
        Ok(Some(data))
    }
    fn observations(&self, events: &[V]) -> Result<usize> {
        let Some(svc) = &self.replay else {
            return Ok(0);
        };
        let mut seen: std::collections::HashSet<_> = events
            .iter()
            .filter(|e| e["event_type"] == "memory.rollout_observed")
            .map(|e| e["subject_id"].clone())
            .collect();
        let mut count = 0;
        for item in self.pages("memory-rollout-assignments")? {
            if seen.contains(&item["run_id"])
                || item["replay_status"] != "ready"
                || !item["replay_fixture"].is_object()
            {
                continue;
            }
            for k in ["tenant_id", "domain"] {
                ensure!(
                    item.get(k).is_none_or(|v| *v == self.scope[k]),
                    "cross-scope assignment"
                )
            }
            let Some(data) = self.external(
                svc,
                "memory-replay",
                "kee:credential-free-memory-replay-v1",
                json!({"protocol_version": "3.6", "mode": "paired_memory_replay", "assignment": item}),
            )?
            else {
                continue;
            };
            let obs = &data["observation"];
            verify_observation(&item, obs)?;
            self.post("memory-rollout-observations", obs)?;
            seen.insert(item["run_id"].clone());
            count += 1
        }
        Ok(count)
    }
    fn practice(&self, p: &V, completed: &[V]) -> Result<usize> {
        let Some(svc) = &self.practice else {
            return Ok(0);
        };
        let (snapshot, _) = self.active()?;
        if snapshot["snapshot_hash"] != p["memory_snapshot_hash"] {
            return Ok(0);
        }
        let mut changed = 0;
        for (t, run) in a(&p["practice_tasks"]).iter().zip(ex::begin(p)?) {
            if completed.iter().any(|v| v["practice_task_id"] == t["id"]) {
                continue;
            }
            let Some(data) = self.external(
                svc,
                "practice",
                "kee:sandbox-practice-runner-v1",
                json!({"protocol_version": "3.5", "mode": "historical_replay_or_sandbox",
                    "plan": p, "task": t, "parent_snapshot":snapshot}),
            )?
            else {
                continue;
            };
            let Some(pair) = data.get("paired_evidence") else {
                continue;
            };
            let h = &pair["candidate"];
            let record = ex::complete(&run, h)?;
            paired_case(p, &run, &record, pair)?;
            self.post("practice-handoffs", &pair["parent"])?;
            self.post("practice-handoffs", h)?;
            self.post("practice-runs", &record)?;
            changed += 1
        }
        Ok(changed)
    }
    fn evolve(&self) -> Result<usize> {
        let events = self.pages("experience-events")?;
        let records = |ty: &str, contract: &str| -> Result<Vec<V>> {
            let mut output = vec![];
            let mut keys = std::collections::HashSet::new();
            for e in events.iter().rev().filter(|e| e["event_type"] == ty) {
                if !keys.insert(e["subject_id"].clone()) {
                    continue;
                }
                let item = &e["data"];
                self.scoped(item)?;
                ex::check(contract, item)?;
                ensure!(e["subject_id"] == item["id"], "event subject mismatch");
                output.push(item.clone())
            }
            output.reverse();
            Ok(output)
        };
        let handoffs = records("experience.handoff_ready", "ActorLearningHandoff")?;
        let candidates = records("experience.distilled", "ExperienceCandidate")?;
        let revisions = records("experience.reconciled", "MemoryRevisionProposal")?;
        let evals = records("experience.evaluated", "ExperienceEvaluation")?;
        let plans = records("curriculum.planned", "CurriculumPlan")?;
        let runs = records("practice.completed", "PracticeRun")?;
        let artifacts = records("memory.candidate_created", "FrozenMemoryArtifact")?;
        let mut changed = self.observations(&events)?;
        for r in &revisions {
            let keys = a(&r["candidate_ids"]);
            if r["operation"] == "no_change"
                || artifacts.iter().any(|art| {
                    art["artifact_hash"] == r["proposed_snapshot_hash"]
                        && keys.iter().all(|k| a(&art["experience_ids"]).contains(k))
                })
            {
                continue;
            }
            let cs: Vec<_> = candidates
                .iter()
                .filter(|c| keys.contains(&c["id"]))
                .cloned()
                .collect();
            if cs.len() != keys.len() {
                continue;
            }
            let hs: Vec<_> = handoffs
                .iter()
                .filter(|h| cs.iter().any(|c| c["handoff_id"] == h["id"]))
                .cloned()
                .collect();
            let plan = plans.iter().rev().find(|p| {
                p["revision_id"] == r["id"]
                    && p["budget"]["max_reasoning_calls"]
                        .as_u64()
                        .unwrap_or_default()
                        >= 4 * a(&p["practice_tasks"]).len() as u64
                    && p["memory_snapshot_hash"] == r["parent_memory_hash"]
                    && p["candidate_ids"] == r["candidate_ids"]
            });
            let completed: Vec<_> = runs
                .iter()
                .filter(|v| plan.is_some_and(|p| v["curriculum_id"] == p["id"]))
                .cloned()
                .collect();
            let data = if let Some(p) = plan {
                if completed.len() < a(&p["practice_tasks"]).len() {
                    changed += self.practice(p, &completed)?;
                    continue;
                }
                let Some(data) = practice_dataset(p, &completed, &events)? else {
                    continue;
                };
                data
            } else {
                bootstrap_dataset(r)?
            };
            let eval = ex::evaluate(r, &cs, &data, &hs)?;
            if !evals
                .iter()
                .any(|e| e["evaluation_hash"] == eval["evaluation_hash"])
            {
                self.post("experience-evaluations", &eval)?;
                changed += 1
            }
            if eval["decision"] == "needs_experiment" && plan.is_none() {
                let fixtures: Vec<_> = cs
                    .iter()
                    .flat_map(|c| a(&c["evidence_refs"]))
                    .cloned()
                    .collect();
                let p = ex::curriculum(
                    &eval,
                    &cs,
                    "broad",
                    &format!("Validate bounded experience revision {}", s(&r["id"])),
                    s(&r["parent_memory_hash"]),
                    &fixtures,
                    Some(json!({
                        "max_practice_tasks": 1, "max_reasoning_calls": 4,
                        "max_cost_microusd": 100000, "max_wall_time_ms": 900000
                    })),
                )?;
                if !plans.iter().any(|old| old["plan_hash"] == p["plan_hash"]) {
                    self.post("curriculum-plans", &p)?;
                    changed += 1
                }
                changed += self.practice(&p, &[])?;
            } else if eval["decision"] == "accepted" {
                let (base, parent) = self.active()?;
                if base["snapshot_hash"] != r["parent_memory_hash"] {
                    continue;
                }
                let mut items = a(&base["experiences"]).to_vec();
                for c in &cs {
                    items.push(ex::reconciled(c)?)
                }
                let updated = ex::snapshot(&base, &items)?;
                if updated["snapshot_hash"] != r["proposed_snapshot_hash"] {
                    continue;
                }
                let artifact = ex::freeze(
                    &updated,
                    &[eval],
                    &json!({
                        "parent_artifact_id": parent,
                        "parent_memory_hash": base["snapshot_hash"],
                        "schema_hash": self.schema,
                        "retrieval_version": self.retrieval,
                        "evaluator_bundle_hash": ex::evaluator_hash()
                    }),
                )?;
                self.post("memory-artifacts", &artifact)?;
                changed += 1
            }
        }
        Ok(changed)
    }
    pub fn run_once(&self) -> Result<usize> {
        if self.evaluator {
            self.evolve()
        } else {
            self.learn()
        }
    }
}

pub fn verify_observation(item: &V, obs: &V) -> Result<()> {
    for k in ["release_id", "run_id", "phase", "arm"] {
        ensure!(
            yes(&item[k]) && item[k] == obs[k],
            "assignment mismatch {k}"
        )
    }
    let prefix = if item["arm"] == "shadow_candidate" {
        "shadow"
    } else {
        "formal"
    };
    for k in ["artifact_id", "artifact_hash"] {
        ensure!(
            yes(&obs[k]) && obs[k] == item[format!("{prefix}_{k}")],
            "frozen artifact mismatch"
        )
    }
    ensure!(
        yes(&obs["replay_fixture_hash"])
            && obs["replay_fixture_hash"] == item["replay_fixture"]["fixture_hash"],
        "replay fixture mismatch"
    );
    Ok(())
}
pub fn run(evaluator: bool) -> Result<()> {
    let args = clap::Command::new(if evaluator {
        "llm-kee-evolution-worker"
    } else {
        "llm-kee-worker"
    })
    .arg(
        clap::Arg::new("once")
            .long("once")
            .action(clap::ArgAction::SetTrue),
    )
    .get_matches();
    let worker = Worker::from_env(evaluator)?;
    let (endpoint, event, metric) = if evaluator {
        ("kee-evaluator-heartbeat", "kee.evolution_cycle", "changed")
    } else {
        ("kee-learner-heartbeat", "kee.experience_cycle", "completed")
    };
    loop {
        let result = worker.run_once().and_then(|count| {
            worker.post(
                endpoint,
                &json!({"status": "healthy", "detail": {(metric):count}}),
            )?;
            Ok(count)
        });
        match result {
            Ok(count) => println!("{}", json!({"event": event, (metric): count})),
            Err(err) => {
                let message = err.to_string().chars().take(2048).collect::<String>();
                let _ = worker.post(
                    endpoint,
                    &json!({"status": "degraded", "detail": {"error":message}}),
                );
                eprintln!(
                    "{}",
                    json!({"event": format!("{event}_failed"), "error": message})
                );
                if args.get_flag("once") {
                    return Err(err);
                }
            }
        }
        if args.get_flag("once") {
            return Ok(());
        }
        std::thread::sleep(Duration::from_secs(worker.interval))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> V {
        serde_json::from_str(include_str!("../tests/fixtures/experience.json")).unwrap()
    }

    fn reseal(h: &mut V) {
        h.as_object_mut().unwrap().remove("handoff_hash");
        h["handoff_hash"] = json!(ex::digest(h));
    }

    fn pair(f: &V, i: usize, baseline: &str, verdict: &str) -> V {
        let fixture = "a".repeat(64);
        let suffix = format!("{}:{fixture}", s(&f["plan"]["plan_hash"]));
        let mut candidate = f["practice"][i].clone();
        let mut parent = candidate.clone();
        parent["id"] = json!(format!("parent-{i}"));
        parent["source_run_id"] = json!(format!("baseline-{i}"));
        parent["verifier_report_hash"] = json!("1".repeat(64));
        parent["outcome_hash"] = json!("2".repeat(64));
        parent["verdict"] = json!(baseline);
        parent["action_refs"][0] = json!(format!("nox:practice-arm-v1:parent:{suffix}"));
        reseal(&mut parent);
        candidate["verdict"] = json!(verdict);
        candidate["action_refs"][0] = json!(format!(
            "nox:practice-arm-v1:candidate:{suffix}:{}",
            s(&parent["handoff_hash"])
        ));
        reseal(&mut candidate);
        json!({"fixture_hash":fixture, "parent":parent, "candidate":candidate})
    }

    #[test]
    fn compares_only_verified_outcomes() -> Result<()> {
        let f = fixture();
        let start = &f["runs"][0];
        for (parent, candidate, decision) in [
            ("fail", "pass", "accepted"),
            ("pass", "pass", "needs_experiment"),
            ("fail", "fail", "needs_experiment"),
            ("pass", "fail", "rejected"),
        ] {
            let evidence = pair(&f, 0, parent, candidate);
            let run = ex::complete(start, &evidence["candidate"])?;
            let case = paired_case(&f["plan"], start, &run, &evidence)?;
            assert_eq!(case["parent_succeeded"], parent == "pass");
            assert_eq!(case["candidate_succeeded"], candidate == "pass");
            assert_eq!(case["negative_transfer"], decision == "rejected");
            let eval = ex::evaluate(
                &f["batch"]["revisions"][0],
                a(&f["batch"]["candidates"]),
                &ex::dataset(&[case])?,
                std::slice::from_ref(&f["handoff"]),
            )?;
            assert_eq!(eval["decision"], decision);
        }
        Ok(())
    }

    #[test]
    fn rejects_unbound_or_reused_arms() -> Result<()> {
        let f = fixture();
        let start = &f["runs"][0];
        let evidence = pair(&f, 0, "fail", "pass");
        let run = ex::complete(start, &evidence["candidate"])?;
        for (key, value) in [
            ("domain", json!("other")),
            ("tenant_id", json!("other")),
            ("parent_memory_hash", json!("9".repeat(64))),
            (
                "action_refs",
                pair(&f, 1, "fail", "pass")["parent"]["action_refs"].clone(),
            ),
            (
                "source_run_id",
                evidence["candidate"]["source_run_id"].clone(),
            ),
        ] {
            let mut bad = evidence.clone();
            bad["parent"][key] = value;
            reseal(&mut bad["parent"]);
            assert!(paired_case(&f["plan"], start, &run, &bad).is_err());
        }
        for key in ["parent", "candidate", "fixture_hash"] {
            let mut bad = evidence.clone();
            bad[key] = V::Null;
            assert!(paired_case(&f["plan"], start, &run, &bad).is_err());
        }
        let other = pair(&f, 0, "fail", "fail");
        assert!(paired_case(&f["plan"], start, &run, &other).is_err());
        Ok(())
    }

    #[test]
    fn legacy_event_blocks_entire_comparison() -> Result<()> {
        let f = fixture();
        let mut runs = vec![];
        let mut events = vec![];
        for (i, start) in a(&f["runs"]).iter().enumerate() {
            let evidence = pair(&f, i, "fail", "pass");
            let run = ex::complete(start, &evidence["candidate"])?;
            events.push(json!({
                "event_type":"practice.completed","subject_id":run["id"],
                "data":run,"paired_evidence":evidence
            }));
            runs.push(run);
        }
        assert!(practice_dataset(&f["plan"], &runs, &events)?.is_some());
        events
            .last_mut()
            .unwrap()
            .as_object_mut()
            .unwrap()
            .remove("paired_evidence");
        assert!(practice_dataset(&f["plan"], &runs, &events)?.is_none());
        Ok(())
    }

    #[test]
    fn bootstrap_cannot_claim_success_or_release() -> Result<()> {
        let f = fixture();
        let r = &f["batch"]["revisions"][0];
        let eval = ex::evaluate(
            r,
            a(&f["batch"]["candidates"]),
            &bootstrap_dataset(r)?,
            std::slice::from_ref(&f["handoff"]),
        )?;
        assert_eq!(eval["decision"], "needs_experiment");
        assert_eq!(eval["automatic_release_eligible"], false);
        assert_eq!(eval["direct_support_count"], 0);
        assert_eq!(eval["candidate_task_success_rate"], 0.0);
        assert_eq!(eval["parent_task_success_rate"], 0.0);
        Ok(())
    }
}
