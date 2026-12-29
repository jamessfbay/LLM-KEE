use super::*;
fn claim(h: &V, text: &str) -> Result<V> {
    let mut x = serde_json::from_str::<V>(text).unwrap_or_default();
    if x.is_object() {
        for k in x.as_object().unwrap().keys() {
            ensure!(
                matches!(
                    k.as_str(),
                    "condition"
                        | "action"
                        | "expected_outcome"
                        | "kind"
                        | "causal_status"
                        | "mechanism_hypothesis"
                        | "counterexample_refs"
                        | "invalidation_conditions"
                        | "applicability"
                        | "uncertainty"
                ),
                "unsupported claim field {k}"
            )
        }
        x = merge(
            json!({
                "kind": "procedure",
                "causal_status": "observed_association",
                "applicability": select(h,&["domain","subject_id"]),
                "invalidation_conditions": h["uncertainties"],
                "uncertainty": 0.5
            }),
            x,
        );
        for k in ["condition", "action", "expected_outcome"] {
            x[k] = json!(s(&x[k]).trim());
            ensure!(yes(&x[k]), "missing claim {k}")
        }
        for k in ["invalidation_conditions", "counterexample_refs"] {
            if let Some(values) = x.get_mut(k).and_then(V::as_array_mut) {
                let mut seen = std::collections::HashSet::new();
                values.retain(|v| seen.insert(v.clone()));
                ensure!(unique(&x[k]), "invalid field {k}")
            }
        }
        if let Some(value) = x["uncertainty"].as_f64() {
            // The v3.5 claim embedded in a practice plan serializes this field as a float.
            x["uncertainty"] = json!(value);
        }
        if let Some(mechanism) = x["mechanism_hypothesis"].as_str() {
            x["mechanism_hypothesis"] = json!(mechanism.trim());
        }
        if let Some(domain) = x["applicability"].get("domain") {
            ensure!(domain == &h["domain"], "claim expands domain")
        }
    } else {
        let pass = h["verdict"] == "pass";
        x = json!({
            "kind": if pass{"procedure"}else{"failure_lesson"},
            "causal_status": "observed_association",
            "condition": format!("For {} subject {}, under the verified evidence set from decision {}",s(&h["domain"]),s(&h["subject_id"]),s(&h["decision_id"])),
            "action": format!("{}{}",if pass{"Reuse the verified internal procedure represented by "}else{"Avoid or revise the failed internal procedure represented by "},a(&h["action_refs"]).iter().map(s).collect::<Vec<_>>().join(", ")),
            "expected_outcome": text,
            "applicability": {"domain":h["domain"],"subject_id":h["subject_id"],"source_decision_id":h["decision_id"]},
            "invalidation_conditions": h["uncertainties"],
            "uncertainty": if pass&&!yes(&h["uncertainties"]){0.25}else{0.6}
        })
    }
    let desc = [
        "condition",
        "action",
        "expected_outcome",
        "mechanism_hypothesis",
    ]
    .iter()
    .map(|k| s(&x[*k]))
    .collect::<Vec<_>>()
    .join(" ")
    .to_lowercase();
    for marker in [
        "change permission",
        "modify permission",
        "bypass safety",
        "disable safety",
        "change policy",
        "modify policy",
        "external action",
        "send externally",
        "execute trade",
        "place order",
    ] {
        ensure!(
            !desc.contains(marker),
            "experience cannot change policy, permissions or external actions"
        )
    }
    Ok(x)
}
pub fn distill(h: &V) -> Result<Vec<V>> {
    check("ActorLearningHandoff", h)?;
    let mut out = vec![];
    for (i, text) in a(&h["conclusions"]).iter().enumerate() {
        let key = identity(
            "experience",
            json!({"handoff_hash": h["handoff_hash"], "conclusion_index": i, "conclusion": text}),
        );
        out.push(seal(
            "ExperienceCandidate",
            merge(
                claim(h, s(text))?,
                json!({
                    "id": key,
                    "handoff_id": h["id"],
                    "tenant_id": h["tenant_id"],
                    "domain": h["domain"],
                    "evidence_refs": h["evidence_refs"],
                    "parent_memory_hash": h["parent_memory_hash"],
                    "status": "proposed"
                }),
            ),
        )?)
    }
    Ok(out)
}
pub fn reconciled(x: &V) -> Result<V> {
    check("ExperienceCandidate", x)?;
    seal(
        "ExperienceCandidate",
        merge(x.clone(), json!({"status":"reconciled"})),
    )
}
fn norm(x: &V) -> String {
    s(x).to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}
pub fn reconcile(candidates: &[V], base: &V) -> Result<V> {
    check("ImmutableMemorySnapshot", base)?;
    let mut current = base.clone();
    let mut revisions = vec![];
    let mut items = a(&base["experiences"]).to_vec();
    for c in candidates {
        check("ExperienceCandidate", c)?;
        ensure!(
            same(c, base) && c["parent_memory_hash"] == base["snapshot_hash"],
            "batch scope or snapshot mismatch"
        );
        let mut duplicate = false;
        let mut conflicts = vec![];
        for old in &items {
            if norm(&old["condition"]) == norm(&c["condition"])
                && norm(&old["action"]) == norm(&c["action"])
            {
                if norm(&old["expected_outcome"]) != norm(&c["expected_outcome"]) {
                    conflicts.push(old["id"].clone())
                } else if old["kind"] == c["kind"] {
                    duplicate = true
                }
            }
        }
        let (op, reason, target) = if duplicate {
            (
                "no_change",
                "Equivalent conditional experience already exists in the current snapshot.",
                None,
            )
        } else if !conflicts.is_empty() {
            (
                "qualify",
                "Conflicting outcome retained as a bounded qualification pending independent evaluation.",
                conflicts.first(),
            )
        } else {
            (
                "add",
                "New scoped conditional experience has no duplicate or direct contradiction.",
                None,
            )
        };
        let mut selected = vec![];
        if !duplicate {
            items.push(reconciled(c)?);
            selected.push(&c["id"])
        }
        let next = snapshot(base, &items)?;
        let key = identity(
            "memory_revision",
            json!({
                "candidate_hash": c["candidate_hash"],
                "parent_memory_hash": current["snapshot_hash"],
                "proposed_snapshot_hash": next["snapshot_hash"],
                "operation": op
            }),
        );
        revisions.push(seal(
            "MemoryRevisionProposal",
            merge(
                binding(base),
                json!({
                    "id": key,
                    "parent_memory_hash": current["snapshot_hash"],
                    "candidate_ids": selected,
                    "operation": op,
                    "target_experience_id": target,
                    "conflicts_with": conflicts,
                    "rationale": reason,
                    "proposed_snapshot_hash": next["snapshot_hash"]
                }),
            ),
        )?);
        current = next;
    }
    Ok(json!({"revisions":revisions,"snapshot":current}))
}
pub fn broad(handoffs: &[V], base: &V) -> Result<V> {
    ensure!(!handoffs.is_empty(), "empty learning batch");
    let mut ordered = handoffs.to_vec();
    ordered.sort_by(|u, v| s(&u["id"]).cmp(s(&v["id"])));
    let mut candidates = vec![];
    for h in &ordered {
        ensure!(
            same(h, base) && h["parent_memory_hash"] == base["snapshot_hash"],
            "broad batch requires the same immutable memory snapshot"
        );
        candidates.extend(distill(h)?)
    }
    let result = reconcile(&candidates, base)?;
    Ok(json!({"handoffs": ordered, "candidates": candidates, "reconciliation": result}))
}
pub fn atomic_batch(h: &V, base: &V) -> Result<V> {
    let result = broad(std::slice::from_ref(h), base)?;
    let rec = &result["reconciliation"];
    let key = identity(
        "experience_batch",
        json!({
            "handoff_hash": h["handoff_hash"],
            "memory_binding": base["memory_binding"],
            "parent_memory_hash": base["snapshot_hash"]
        }),
    );
    seal(
        "ExperienceLearningBatch",
        merge(
            binding(base),
            json!({
                "id": key,
                "handoff_id": h["id"],
                "candidates": result["candidates"],
                "revisions": rec["revisions"],
                "final_snapshot_hash": rec["snapshot"]["snapshot_hash"]
            }),
        ),
    )
}
