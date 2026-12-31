use super::*;
pub fn practice_binding(run: &V) -> String {
    format!(
        "nox:practice:{}",
        digest(&select(run, &["curriculum_id", "practice_task_id"]))
    )
}
pub fn claims(c: &V) -> Result<Vec<V>> {
    check("ExperienceCandidate", c)?;
    let payload = select(
        c,
        &[
            "id",
            "candidate_hash",
            "kind",
            "causal_status",
            "condition",
            "action",
            "expected_outcome",
            "mechanism_hypothesis",
            "applicability",
            "invalidation_conditions",
            "uncertainty",
        ],
    );
    let chars: Vec<_> = payload.to_string().chars().collect();
    let chunks = chars.chunks(1024);
    let total = chunks.len();
    Ok(chunks
        .enumerate()
        .map(|(i, part)| {
            json!(format!(
                "nox:candidate-claim-v1|{}|{}|{total}|{}",
                s(&c["candidate_hash"]),
                i + 1,
                part.iter().collect::<String>()
            ))
        })
        .collect())
}
pub fn curriculum(
    eval: &V,
    candidates: &[V],
    stage: &str,
    target: &str,
    parent: &str,
    fixtures: &[V],
    budget: Option<V>,
) -> Result<V> {
    check("ExperienceEvaluation", eval)?;
    ensure!(
        !target.trim().is_empty() && !fixtures.is_empty(),
        "expected objective and immutable fixtures"
    );
    let mut refs = vec![];
    for f in fixtures {
        if !refs.contains(f) {
            refs.push(f.clone())
        }
    }
    let plan = digest(&json!({
        "evaluation_hash": eval["evaluation_hash"],
        "stage": stage,
        "target_objective": target,
        "memory_snapshot_hash": parent,
        "fixture_refs": refs
    }));
    let mut fragments = vec![];
    for c in candidates {
        ensure!(same(c, eval), "scope mismatch");
        fragments.extend(claims(c)?)
    }
    let mut hypotheses = fragments.clone();
    for v in a(&eval["concerns"]) {
        if !hypotheses.contains(v) {
            hypotheses.push(v.clone())
        }
    }
    let deep = stage == "deep";
    let mut tasks = vec![];
    let mut add = |objective: String, mut criteria: Vec<&str>, discriminate: &[V], retry: bool| {
        let i = tasks.len() + 1;
        let key = identity("practice_task", json!({"plan": plan, "sequence": i}));
        if !retry {
            criteria.extend([
                "independent verifier produces a terminal verdict",
                "effect proof and outcome hashes are present",
            ])
        }
        tasks.push(json!({
            "id": key,
            "sequence": i,
            "objective": objective,
            "fixture_refs": refs,
            "allowed_internal_actions": ["replay","sandbox_read","generate_internal_report"],
            "success_criteria": criteria,
            "discriminates_hypotheses": discriminate,
            "requires_target_retry": retry
        }))
    };
    if !fragments.is_empty() {
        let combined = !deep
            && budget
                .as_ref()
                .is_some_and(|b| b["max_practice_tasks"] == 1);
        let mut criteria = vec![
            "every sealed candidate claim is evaluated against independent evidence",
            "counterexamples and invalidation boundaries are reported",
        ];
        if combined {
            criteria
                .push("each unresolved concern is supported or falsified by independent evidence");
        }
        add(
            "Verify or falsify every frozen candidate experience against immutable fixtures."
                .into(),
            criteria,
            if combined { &hypotheses } else { &fragments },
            false,
        );
        if !deep && !combined && hypotheses.len() > fragments.len() {
            add(
                "Search specifically for counterexamples and declared failure boundaries.".into(),
                vec!["each unresolved concern is supported or falsified by independent evidence"],
                &hypotheses,
                false,
            )
        }
    }
    if deep {
        add(
            format!("Retry the original target after focused practice: {target}"),
            vec![
                "original target is retried from a clean environment",
                "independent verifier confirms the final target result",
            ],
            &hypotheses,
            true,
        )
    }
    let budget = budget.unwrap_or_else(|| {
        json!({
            "max_practice_tasks": 4.max(tasks.len()),
            "max_reasoning_calls": 2.max(tasks.len()*2),
            "max_cost_microusd": 100000,
            "max_wall_time_ms": 900000
        })
    });
    seal(
        "CurriculumPlan",
        merge(
            scope(eval),
            json!({
                "id": format!("curriculum_{}",&plan[..24]),
                "evaluation_id": eval["id"],
                "revision_id": eval["revision_id"],
                "candidate_ids": ids(candidates),
                "stage": stage,
                "target_objective_hash": digest(&json!(target)),
                "memory_snapshot_hash": parent,
                "hypotheses": hypotheses,
                "practice_tasks": tasks,
                "budget": budget,
                "stop_conditions": ["budget_exhausted","infrastructure_unresolved","independent_verifier_rejects_all_hypotheses",if deep{"target_retry_verified"}else{"broad_coverage_complete"}],
                "status": "planned",
                "created_at": eval["evaluated_at"]
            }),
        ),
    )
}
pub fn begin(p: &V) -> Result<Vec<V>> {
    check("CurriculumPlan", p)?;
    a(&p["practice_tasks"])
        .iter()
        .map(|t| {
            let key = identity(
                "practice_run",
                json!({"plan_hash": p["plan_hash"], "task_id": t["id"]}),
            );
            seal(
                "PracticeRun",
                merge(
                    scope(p),
                    json!({
                        "id": key,
                        "curriculum_id": p["id"],
                        "practice_task_id": t["id"],
                        "memory_snapshot_hash": p["memory_snapshot_hash"],
                        "status": "running",
                        "started_at": p["created_at"]
                    }),
                ),
            )
        })
        .collect()
}
pub fn complete(run: &V, h: &V) -> Result<V> {
    check("PracticeRun", run)?;
    check("ActorLearningHandoff", h)?;
    ensure!(
        run["status"] == "running"
            && same(h, run)
            && h["parent_memory_hash"] == run["memory_snapshot_hash"],
        "practice scope or snapshot mismatch"
    );
    ensure!(
        a(&h["action_refs"]).contains(&json!(practice_binding(run))),
        "practice handoff not bound to curriculum task"
    );
    seal(
        "PracticeRun",
        merge(
            run.clone(),
            json!({
                "status": "completed",
                "verdict": h["verdict"],
                "verifier_report_hash": h["verifier_report_hash"],
                "outcome_hash": h["outcome_hash"],
                "actor_handoff_id": h["id"],
                "ended_at": h["created_at"]
            }),
        ),
    )
}
pub fn validate_batch(plan: &V, runs: &[V]) -> Result<()> {
    check("CurriculumPlan", plan)?;
    ensure!(
        runs.len() == a(&plan["practice_tasks"]).len(),
        "incomplete practice"
    );
    for t in a(&plan["practice_tasks"]) {
        let r = runs
            .iter()
            .find(|r| r["practice_task_id"] == t["id"])
            .context("missing practice task")?;
        check("PracticeRun", r)?;
        ensure!(
            r["curriculum_id"] == plan["id"]
                && same(r, plan)
                && r["memory_snapshot_hash"] == plan["memory_snapshot_hash"]
                && matches!(s(&r["status"]), "completed" | "failed"),
            "practice batch scope or snapshot mismatch"
        );
        if plan["stage"] == "deep" && t["requires_target_retry"] == true {
            ensure!(r["verdict"] == "pass", "target retry failed")
        }
    }
    Ok(())
}
