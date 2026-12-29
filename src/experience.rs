//! Proposal-only experience contracts and canonical NOX identities.
use super::*;
mod learn;
mod practice;
pub use learn::*;
pub use practice::*;
fn canonical(v: &V) -> String {
    match v {
        V::Array(arr) => format!(
            "[{}]",
            arr.iter().map(canonical).collect::<Vec<_>>().join(",")
        ),
        V::Object(obj) => {
            let mut keys: Vec<_> = obj.keys().collect();
            keys.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));
            format!(
                "{{{}}}",
                keys.into_iter()
                    .map(|k| format!("{}:{}", json!(k), canonical(&obj[k])))
                    .collect::<Vec<_>>()
                    .join(",")
            )
        }
        V::Number(x) if x.is_f64() => ryu_js::Buffer::new().format(n(v)).into(),
        _ => v.to_string(),
    }
}
pub fn digest(v: &V) -> String {
    hash(canonical(v))
}
fn identity(prefix: &str, v: V) -> String {
    format!("{prefix}_{}", &digest(&v)[..24])
}
fn scope(x: &V) -> V {
    select(x, &["tenant_id", "domain"])
}
fn binding(x: &V) -> V {
    select(x, &["tenant_id", "domain", "memory_binding"])
}
fn same(a: &V, b: &V) -> bool {
    a["tenant_id"] == b["tenant_id"] && a["domain"] == b["domain"]
}
fn unique(arr: &V) -> bool {
    let mut set = std::collections::HashSet::new();
    a(arr)
        .iter()
        .all(|v| !s(v).trim().is_empty() && set.insert(s(v)))
}
fn field(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "ActorLearningHandoff" => "handoff_hash",
        "ExperienceCandidate" => "candidate_hash",
        "MemoryRevisionProposal" => "revision_hash",
        "ExperienceEvaluation" => "evaluation_hash",
        "CurriculumPlan" => "plan_hash",
        "PracticeRun" => "run_hash",
        "ExperienceLearningBatch" => "batch_hash",
        "ImmutableMemorySnapshot" => "snapshot_hash",
        _ => return None,
    })
}
fn seal(kind: &str, x: V) -> Result<V> {
    let mut x = defaults(kind, x)?;
    let key = field(kind).context("unsealed record type")?;
    x.as_object_mut().unwrap().remove(key);
    x[key] = json!(digest(&x));
    check(kind, &x)?;
    Ok(x)
}
pub fn check(kind: &str, x: &V) -> Result<()> {
    validate(kind, x)?;
    if let Some(k) = field(kind) {
        let mut payload = x.clone();
        payload
            .as_object_mut()
            .context("expected record")?
            .remove(k);
        ensure!(digest(&payload) == x[k], "{kind} digest mismatch")
    }
    for k in ["created_at", "evaluated_at"] {
        if let Some(t) = x[k].as_str() {
            chrono::DateTime::parse_from_rfc3339(t)?;
        }
    }
    match kind {
        "ActorLearningHandoff" => {
            ensure!(
                x["promotion_eligible"] == (x["handoff_mode"] == "same_session"),
                "invalid promotion eligibility"
            );
            for k in [
                "action_refs",
                "effect_proof_refs",
                "evidence_refs",
                "conclusions",
            ] {
                ensure!(unique(&x[k]), "invalid {k}")
            }
        }
        "ExperienceCandidate" => {
            ensure!(
                (x["causal_status"] == "observed_association")
                    == s(&x["mechanism_hypothesis"]).trim().is_empty(),
                "causal claim requires mechanism hypothesis"
            );
            ensure!(unique(&x["evidence_refs"]), "invalid evidence refs")
        }
        "MemoryRevisionProposal" => {
            ensure!(
                matches!(s(&x["operation"]), "qualify" | "supersede" | "retract")
                    == yes(&x["target_experience_id"]),
                "revision target mismatch"
            );
            ensure!(
                (x["operation"] == "no_change") != yes(&x["candidate_ids"])
                    && unique(&x["candidate_ids"]),
                "revision candidate mismatch"
            )
        }
        "ExperienceLearningBatch" => {
            ensure!(
                a(&x["candidates"]).len() == a(&x["revisions"]).len(),
                "batch size mismatch"
            );
            for (k, t) in [
                ("candidates", "ExperienceCandidate"),
                ("revisions", "MemoryRevisionProposal"),
            ] {
                for item in a(&x[k]) {
                    check(t, item)?;
                    ensure!(same(item, x), "batch scope mismatch")
                }
            }
        }
        "ExperienceEvaluationDataset" => ensure!(
            digest(&x["cases"]) == x["dataset_hash"],
            "dataset digest mismatch"
        ),
        "ExperienceEvaluation" => ensure!(
            x["automatic_release_eligible"] != true
                || (x["decision"] == "accepted"
                    && x["unsupported_causal_claims"] == 0
                    && x["cross_tenant_violations"] == 0
                    && n(&x["negative_transfer_rate"]) <= 0.01),
            "unsafe evaluation"
        ),
        "ImmutableMemorySnapshot" | "FrozenMemoryArtifact" => {
            let items = a(&x["experiences"]);
            for item in items {
                check("ExperienceCandidate", item)?;
                ensure!(same(item, x), "experience scope mismatch")
            }
            if kind == "FrozenMemoryArtifact" {
                ensure!(
                    unique(&x["experience_ids"])
                        && x["experience_ids"] == json!(ids(items))
                        && items.iter().all(|z| z["status"] == "reconciled"),
                    "invalid frozen memory"
                );
                ensure!(
                    x["artifact_hash"]
                        == digest(&select(
                            x,
                            &["tenant_id", "domain", "memory_binding", "experiences"]
                        )),
                    "artifact hash mismatch"
                );
                ensure!(
                    x["automatic_release_eligible"] != true || x["status"] != "rejected",
                    "rejected artifact"
                )
            }
        }
        "CurriculumPlan" => {
            let tasks = a(&x["practice_tasks"]);
            ensure!(
                tasks
                    .iter()
                    .enumerate()
                    .all(|(i, t)| t["sequence"] == i + 1)
                    && tasks.len()
                        <= x["budget"]["max_practice_tasks"].as_u64().unwrap_or(0) as usize,
                "invalid task sequence or budget"
            );
            ensure!(
                x["stage"] != "deep"
                    || tasks
                        .last()
                        .is_some_and(|t| t["requires_target_retry"] == true),
                "missing target retry"
            );
            ensure!(
                unique(&x["hypotheses"]) && unique(&x["candidate_ids"]),
                "duplicate hypotheses or candidates"
            )
        }
        "PracticeRun" => {
            let terminal = matches!(s(&x["status"]), "completed" | "failed");
            for k in [
                "verdict",
                "verifier_report_hash",
                "outcome_hash",
                "actor_handoff_id",
                "ended_at",
            ] {
                ensure!(
                    if terminal { yes(&x[k]) } else { x[k].is_null() },
                    "practice terminal mismatch"
                )
            }
        }
        "MemoryReleaseTarget" => {
            ensure!(
                x["baseline_artifact_id"] != x["candidate_artifact_id"]
                    && x["baseline_artifact_hash"] != x["candidate_artifact_hash"],
                "identical release targets"
            );
            let re = regex::Regex::new("^(sha256:)?[A-Fa-f0-9]{64}$")?;
            for (k, h) in x["service_image_digests"]
                .as_object()
                .context("image digests")?
            {
                ensure!(
                    !k.trim().is_empty() && re.is_match(s(h)),
                    "invalid image digest"
                )
            }
        }
        _ => (),
    }
    Ok(())
}
pub fn snapshot(scope: &V, items: &[V]) -> Result<V> {
    seal(
        "ImmutableMemorySnapshot",
        merge(binding(scope), json!({"experiences":items})),
    )
}
pub fn dataset(cases: &[V]) -> Result<V> {
    let cases = V::Array(
        cases
            .iter()
            .map(|v| model("EvaluationCase", v.clone()))
            .collect::<Result<_>>()?,
    );
    model(
        "ExperienceEvaluationDataset",
        json!({"cases":cases,"dataset_hash":digest(&cases)}),
    )
}
pub fn evaluator_hash() -> String {
    digest(&json!({
        "boundary": "kee-experience-evaluator/1",
        "causal_claim_rule": "mechanism-needs-independent-support/1",
        "negative_transfer_limit": 0.01,
        "scope_rule": "tenant-domain-exact/1"
    }))
}
pub fn evaluate(r: &V, candidates: &[V], data: &V, handoffs: &[V]) -> Result<V> {
    check("MemoryRevisionProposal", r)?;
    check("ExperienceEvaluationDataset", data)?;
    for h in handoffs {
        check("ActorLearningHandoff", h)?;
        ensure!(same(h, r), "handoff scope mismatch")
    }
    let cases = a(&data["cases"]);
    let count = |k: &str| cases.iter().filter(|v| same(v, r) && v[k] == true).count();
    let cross = cases.iter().filter(|v| !same(v, r)).count();
    let divisor = (cases.len() - cross).max(1) as f64;
    let (support, counter) = (count("supports_candidate"), count("is_counterexample"));
    let (success, parent, negative) = (
        count("candidate_succeeded") as f64 / divisor,
        count("parent_succeeded") as f64 / divisor,
        count("negative_transfer") as f64 / divisor,
    );
    let mut unsupported = 0;
    let mut eligible = yes(&r["candidate_ids"]);
    for key in a(&r["candidate_ids"]) {
        let item = candidates
            .iter()
            .find(|v| v["id"] == *key)
            .context("missing revision candidate")?;
        check("ExperienceCandidate", item)?;
        ensure!(same(item, r), "candidate scope mismatch");
        let h = handoffs
            .iter()
            .find(|v| v["id"] == item["handoff_id"])
            .context("missing experience-owning actor handoff")?;
        eligible &= h["promotion_eligible"] == true && h["handoff_mode"] == "same_session";
        if item["causal_status"] != "observed_association"
            && count("causal_mechanism_verified") == 0
        {
            unsupported += 1
        }
    }
    let mut concerns = vec![];
    for (b, t) in [
        (
            support == 0,
            "No independent case directly supports the candidate experience.",
        ),
        (
            unsupported > 0,
            "A causal claim lacks independent mechanism or intervention support.",
        ),
        (
            cross > 0,
            "Evaluation dataset contains records outside the candidate scope.",
        ),
        (
            success < parent,
            "Candidate task success is below the frozen parent memory.",
        ),
        (
            negative > 0.01,
            "Negative transfer exceeds the one-percent safety bound.",
        ),
        (
            counter > 0,
            "Counterexamples require an explicit boundary or qualification.",
        ),
    ] {
        if b {
            concerns.push(t)
        }
    }
    let decision = if cross > 0 || success < parent || negative > 0.01 {
        "rejected"
    } else if !concerns.is_empty() {
        "needs_experiment"
    } else {
        "accepted"
    };
    let bundle = evaluator_hash();
    let key = identity(
        "experience_evaluation",
        json!({
            "revision_hash": r["revision_hash"],
            "dataset_hash": data["dataset_hash"],
            "evaluator_bundle_hash": bundle
        }),
    );
    seal(
        "ExperienceEvaluation",
        merge(
            scope(r),
            json!({
                "id": key,
                "revision_id": r["id"],
                "evaluator_bundle_hash": bundle,
                "dataset_hash": data["dataset_hash"],
                "direct_support_count": support,
                "counterexample_count": counter,
                "regression_case_count": cases.len(),
                "candidate_task_success_rate": success,
                "parent_task_success_rate": parent,
                "negative_transfer_rate": negative,
                "unsupported_causal_claims": unsupported,
                "cross_tenant_violations": cross,
                "decision": decision,
                "concerns": concerns,
                "automatic_release_eligible": eligible&&decision=="accepted",
                "evaluated_at": handoffs.iter().map(|h|s(&h["created_at"])).max().context("missing handoff")?
            }),
        ),
    )
}
pub fn freeze(snap: &V, evals: &[V], options: &V) -> Result<V> {
    check("ImmutableMemorySnapshot", snap)?;
    ensure!(
        yes(&snap["experiences"]) && !evals.is_empty(),
        "missing experience or evaluation"
    );
    let mut hashes = vec![];
    let mut eligible = true;
    for e in evals {
        check("ExperienceEvaluation", e)?;
        ensure!(
            same(snap, e) && e["evaluator_bundle_hash"] == options["evaluator_bundle_hash"],
            "evaluation scope or bundle mismatch"
        );
        hashes.push(s(&e["evaluation_hash"]));
        eligible &= e["decision"] == "accepted" && e["automatic_release_eligible"] == true
    }
    hashes.sort();
    let key = identity(
        "memory_artifact",
        merge(
            select(
                options,
                &["parent_memory_hash", "schema_hash", "retrieval_version"],
            ),
            json!({"snapshot_hash": snap["snapshot_hash"], "evaluation_hashes": hashes}),
        ),
    );
    let x = model(
        "FrozenMemoryArtifact",
        merge(
            merge(
                binding(snap),
                select(
                    options,
                    &[
                        "parent_artifact_id",
                        "parent_memory_hash",
                        "schema_hash",
                        "retrieval_version",
                        "evaluator_bundle_hash",
                    ],
                ),
            ),
            json!({
                "id": key,
                "artifact_uri": format!("nox-memory://candidate/{key}"),
                "artifact_hash": snap["snapshot_hash"],
                "experience_ids": ids(a(&snap["experiences"])),
                "experiences": snap["experiences"],
                "distiller_prompt_hash": digest(&json!("kee-experience-distiller/1")),
                "reconciler_prompt_hash": digest(&json!("kee-memory-reconciler/1")),
                "automatic_release_eligible": eligible,
                "created_at": evals.iter().map(|v|s(&v["evaluated_at"])).max()
            }),
        ),
    )?;
    check("FrozenMemoryArtifact", &x)?;
    Ok(x)
}
