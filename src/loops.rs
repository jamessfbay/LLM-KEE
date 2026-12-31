use super::*;
fn remedy(t: &str) -> (&'static str, &'static str) {
    match t {
        "repair_stalled" => (
            "adjust_repair_policy",
            "Test earlier replanning without relaxing validation or increasing the repair budget.",
        ),
        "missing_source" => (
            "add_source_ingestion",
            "Add or configure source ingestion for the missing data.",
        ),
        "conflicting_answer" | "judge_disagreement" => (
            "add_evaluation_case",
            "Add an evaluation case that captures this failure.",
        ),
        "wrong_skill_route" => (
            "adjust_skill_routing",
            "Adjust task-to-skill routing for this intent.",
        ),
        "workflow_step_error" => (
            "revise_prompt",
            "Revise prompt or workflow step instructions for the failing step.",
        ),
        _ => (
            "request_human_review",
            "Route the issue to human review before changing the system.",
        ),
    }
}
impl Engine {
    pub fn intent(&self, x: &V, task: bool) -> Result<V> {
        let text = [
            "utterance",
            "question",
            "message",
            "task_type",
            "target_type",
            "target_id",
            "summary",
        ]
        .iter()
        .map(|k| s(&x[*k]))
        .chain(a(&x["tags"]).iter().map(s))
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
        let mut found = vec![];
        for p in self.list("intent_patterns")? {
            let score: i32 = a(&p["trigger_terms"])
                .iter()
                .map(|t| s(t).to_lowercase())
                .filter(|t| text.contains(t))
                .map(|t| {
                    if matches!(t.as_str(), "permit" | "timeline" | "risk" | "status") {
                        3
                    } else {
                        1
                    }
                })
                .sum();
            if p["enabled"] == true && score > 0 {
                found.push((-score, p))
            }
        }
        found.sort_by_key(|z| z.0);
        let best = found.first().map(|z| &z.1).unwrap_or(&V::Null);
        let kind = or(&best["intent_type"], "general_knowledge_task");
        let mut v = json!({
            "intent_type": kind,
            "task_type": or(&x["task_type"],kind),
            "payload": x,
            "matched_pattern_ids": found.iter().map(|z|&z.1["id"]).collect::<Vec<_>>(),
            "confidence": if found.is_empty(){0.35}else{0.85},
            "success_criteria": best.get("success_criteria").cloned().unwrap_or_else(||json!([if task{"workflow should produce grounded output"}else{"answer should be grounded and auditable"}]))
        });
        if task {
            self.put("task_intents", v)
        } else {
            let text = pick(x, &["utterance", "question", "message"]);
            v["utterance"] = json!((!text.is_empty()).then_some(text));
            self.put("conversation_intents", v)
        }
    }
    pub fn failure(&self, x: &V) -> Result<V> {
        let t = or(
            &x["failure_type"],
            if yes(&x["workflow_step_error"]) || yes(&x["error"]) {
                "workflow_step_error"
            } else if yes(&x["judge_disagreement"]) {
                "judge_disagreement"
            } else if yes(&x["wrong_skill_route"]) {
                "wrong_skill_route"
            } else if yes(&x["conflict"]) || x["decision"] == "conflict" {
                "conflicting_answer"
            } else if yes(&x["missing_source"]) || yes(&x["source_missing"]) {
                "missing_source"
            } else {
                "low_evidence"
            },
        );
        let target = pick(x, &["target_id", "artifact_id", "proposal_id"]);
        let summary = format!(
            "{t} detected for {}",
            if target.is_empty() { "unknown" } else { target }
        );
        let level = match t {
            "conflicting_answer" | "judge_disagreement" | "workflow_step_error" => "high",
            "missing_source" | "wrong_skill_route" => "medium",
            _ => "low",
        };
        let f = self.put(
            "failure_records",
            merge(
                select(
                    x,
                    &[
                        "intent_id",
                        "target_type",
                        "target_id",
                        "artifact_id",
                        "proposal_id",
                        "workflow_run_id",
                        "action_run_id",
                    ],
                ),
                json!({
                    "failure_type": t,
                    "summary": or(&x["summary"],&summary),
                    "severity": or(&x["severity"],level),
                    "payload": x,
                    "status": or(&x["status"],"open"),
                    "evidence_ids": a(&x["evidence_ids"])
                }),
            ),
        )?;
        let _g = lock(&self.root.join("cluster.lock"), true)?;
        let mut c = self
            .list("failure_clusters")?
            .into_iter()
            .find(|c| c["failure_type"] == t && c["status"] == "open")
            .unwrap_or_else(|| {
                json!({
                    "failure_type": t,
                    "failure_ids": [],
                    "summary": format!("Open cluster for {t}"),
                    "suggested_improvement_type": remedy(t).0
                })
            });
        c["failure_ids"]
            .as_array_mut()
            .context("invalid cluster")?
            .push(f["id"].clone());
        self.put("failure_clusters", c)?;
        Ok(f)
    }
    pub fn improve(&self, key: &str) -> Result<V> {
        let f = self.get("failure_records", key)?;
        let t = s(&f["failure_type"]);
        let (k, description) = remedy(t);
        let mut payload = merge(
            select(
                &f,
                &[
                    "failure_type",
                    "artifact_id",
                    "proposal_id",
                    "workflow_run_id",
                    "action_run_id",
                ],
            ),
            json!({"failure_id":key}),
        );
        // A classified stall can suggest a bounded experiment. Other failures
        // still follow the generic review path, never an executable prompt.
        if t == "repair_stalled" {
            let policy = &f["payload"]["policy"];
            if let (Some(limit), Some(after)) = (
                policy["max_iterations"].as_u64(),
                policy["replan_after_stalls"].as_u64(),
            ) && (2..=8).contains(&limit)
                && (1..limit).contains(&after)
            {
                // A cost experiment may remove one wasted attempt, never add budget.
                if f["payload"]["observation"] == "redundant_retry" && after + 1 < limit {
                    payload["candidate_patch"] =
                        json!({"max_iterations":limit-1,"replan_after_stalls":after});
                } else if after > 1 {
                    payload["candidate_patch"] =
                        json!({"max_iterations":limit,"replan_after_stalls":after-1});
                }
            }
        }
        let description = if payload["candidate_patch"]["max_iterations"]
            .as_u64()
            .zip(f["payload"]["policy"]["max_iterations"].as_u64())
            .is_some_and(|(new, old)| new < old)
        {
            "Evaluate one fewer redundant retry without changing the validation gate."
        } else {
            description
        };
        let action = self.put(
            "improvement_actions",
            json!({
                "action_type": k,
                "target_type": f["target_type"],
                "target_id": f["target_id"],
                "description": description,
                "payload": payload
            }),
        )?;
        self.put("improvement_proposals",json!({
            "improvement_type": k,
            "title": format!("{k}: {}",s(&f["summary"])),
            "description": format!("Proposed {k} because LLM-KEE recorded {t}: {}",s(&f["summary"])),
            "failure_ids": [key],
            "intent_ids": f["intent_id"].as_str().into_iter().collect::<Vec<_>>(),
            "actions": [action],
            "status": "pending_review",
            "rationale": format!("Generated from failure type {t}."),
            "hypothesis": format!("Applying {k} will reduce recurrence of failure type {t} without violating configured guardrails."),
            "success_metrics": [{"metric":"failure_recurrence","direction":"decrease"}],
            "guardrails": [{"metric":"authorization_violations","maximum":0}],
            "evaluation_plan": {"required":true,"mode":"offline_then_shadow"},
            "rollback_plan": {"required":true,"target":"base_version"}
        }))
    }
    pub fn review(&self, table: &str, key: &str, status: &str) -> Result<V> {
        ensure!(
            matches!(
                (table, status),
                ("proposals", "approved" | "rejected" | "need_more_evidence")
                    | ("patterns", "approved" | "retired")
                    | (
                        "schema_suggestions" | "improvement_proposals",
                        "approved" | "rejected"
                    )
            ),
            "unsupported review"
        );
        if table == "proposals" && status == "approved" {
            ensure!(
                self.config["runtime_mode"] == "standalone",
                "NOX owns approval"
            )
        }
        let v = self.put(
            table,
            merge(
                self.get(table, key)?,
                json!({"status":status,"updated_at":now()}),
            ),
        )?;
        if table == "improvement_proposals" {
            self.put(
                "improvement_reviews",
                json!({"improvement_id":key,"decision":status}),
            )?;
        }
        Ok(v)
    }
    pub fn agent_loop(&self, x: &V) -> Result<V> {
        let intent = self.intent(x, false)?;
        let mut failures = vec![];
        let mut improvements = vec![];
        for item in if yes(&x["failures"]) {
            a(&x["failures"])
        } else {
            std::slice::from_ref(x)
        } {
            let f = self.failure(&merge(json!({"intent_id": intent["id"]}), item.clone()))?;
            improvements.push(self.improve(s(&f["id"]))?);
            failures.push(f)
        }
        self.put(
            "agent_improvement_cycles",
            json!({
                "conversation_intent_id": intent["id"],
                "failure_ids": ids(&failures),
                "improvement_proposal_ids": ids(&improvements),
                "status": "pending_review"
            }),
        )
    }
    pub fn mark_trace_reusable(&self, key: &str) -> Result<V> {
        let trace = self.get("traces", key)?;
        self.save_trace(merge(trace, json!({"reusable": true, "updated_at": now()})))
    }
    pub fn save_trace(&self, x: V) -> Result<V> {
        let r = self.put("traces", x)?;
        if r["reusable"] == true {
            self.put("patterns",json!({
                "pattern_type": "reasoning",
                "name": format!("Reusable trace: {}",s(&r["question"]).chars().take(60).collect::<String>()),
                "description": r["final_answer"],
                "examples": a(&r["reasoning_steps"]).iter().map(|v|&v["description"]).collect::<Vec<_>>(),
                "source_trace_ids": [r["id"]]
            }))?;
        }
        Ok(r)
    }
}
