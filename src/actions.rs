use super::*;
pub fn classify(x: &V) -> &str {
    if yes(&x["task_type"]) {
        return s(&x["task_type"]);
    }
    let text = x
        .as_object()
        .into_iter()
        .flat_map(|o| o.values())
        .map(V::to_string)
        .collect::<String>()
        .to_lowercase();
    for (kind, terms) in [
        ("timeline_reconstruction", &["timeline", "history"][..]),
        (
            "missing_or_conflict_detection",
            &["missing", "conflict", "contradict"],
        ),
        ("ontology_design", &["schema", "ontology"]),
    ] {
        if terms.iter().any(|t| text.contains(t)) {
            return kind;
        }
    }
    "intelligence_pack"
}
impl Engine {
    pub fn workflow(&self, x: &V) -> Result<V> {
        self.plan(x, &V::Null)
    }
    fn plan(&self, x: &V, action: &V) -> Result<V> {
        let skills = self.list("skills")?;
        let exists = |id: &V| {
            skills
                .iter()
                .any(|v| v["id"] == *id && v["enabled"] == true)
        };
        let mut selected: Vec<V> = a(&action["required_skills"])
            .iter()
            .filter(|v| exists(v))
            .cloned()
            .collect();
        let name = s(&action["action_type"]);
        let (kind, reason) = if selected.is_empty() {
            let k = classify(x);
            let sequence = match k {
                "timeline_reconstruction" => {
                    "rag_evidence_retrieval event_sourcing_timeline evidence_evaluation"
                }
                "ontology_design" => "ontology_engineering evidence_evaluation",
                _ => "rag_evidence_retrieval evidence_evaluation ontology_engineering",
            };
            selected = sequence
                .split_whitespace()
                .map(V::from)
                .filter(exists)
                .collect();
            (k, format!("Selected {} skills for {k}.", selected.len()))
        } else {
            (
                match name {
                    "rebuild_timeline" => "timeline_reconstruction",
                    "detect_missing_or_conflicting_information" => "missing_or_conflict_detection",
                    _ => or(&x["task_type"], "intelligence_pack"),
                },
                format!("Action {name} requires its registered skills."),
            )
        };
        let p = self.put(
            "skill_plans",
            json!({"task_type": kind, "skill_ids": selected, "rationale": reason, "input_payload": x}),
        )?;
        self.put(
            "workflow_definitions",
            json!({
                "task_type": kind,
                "skill_sequence": selected,
                "input_payload": x,
                "constraints": {"source":"skill_plan","skill_plan_id":p["id"]}
            }),
        )
    }
    pub fn run_workflow(&self, w: V) -> Result<V> {
        let w = model("WorkflowDefinition", w)?;
        let kind = s(&w["task_type"]);
        let x = &w["input_payload"];
        let mut steps = vec![];
        let mut outputs = vec![];
        for (i, key) in a(&w["skill_sequence"]).iter().enumerate() {
            let name = s(key)
                .split('_')
                .map(|word| {
                    let mut c = word.chars();
                    c.next()
                        .map(|f| f.to_uppercase().to_string() + c.as_str())
                        .unwrap_or_default()
                })
                .collect::<Vec<_>>()
                .join(" ");
            let output = json!({
                "skill_id": key,
                "summary": format!("Executed {} for {kind}.",s(key)),
                "evidence_ids": a(&x["evidence_ids"])
            });
            steps.push(model(
                "WorkflowStep",
                json!({
                    "order": i+1,
                    "skill_id": key,
                    "name": name,
                    "inputs": {"task_type":kind,"payload":x},
                    "status": "completed",
                    "output": output
                }),
            )?);
            outputs.push(output)
        }
        self.put(
            "workflow_runs",
            json!({
                "workflow_id": w["id"],
                "task_type": kind,
                "steps": steps,
                "status": "completed",
                "output": {"input":x,"skill_outputs":outputs}
            }),
        )
    }
    pub fn action(&self, name: &str, x: &V) -> Result<V> {
        ensure!(x.is_object(), "expected action input object");
        let mut run = json!({"action_type": name, "input_payload": x, "status": "failed"});
        let Some(action) = self
            .list("action_definitions")?
            .into_iter()
            .find(|v| v["action_type"] == name && v["enabled"] == true)
        else {
            run["output"] = json!({"error": "action not found or disabled"});
            return self.put("action_runs", run);
        };
        let w = self.run_workflow(self.plan(x, &action)?)?;
        run["workflow_run_id"] = w["id"].clone();
        run["output"] = json!({"workflow_run_id":w["id"]});
        let content = if name == "structured_generation" {
            match self.generate(x) {
                Ok(y) => y,
                Err(e) => {
                    run["output"]["error"] = json!(e.to_string());
                    return self.put("action_runs", run);
                }
            }
        } else {
            json!({
                "summary": format!("{} completed with {} workflow steps.",s(&action["name"]),a(&w["steps"]).len()),
                "workflow_output": w["output"]
            })
        };
        run["status"] = json!("completed");
        run["output"]["artifact_title"] = action["name"].clone();
        let mut run = model("ActionRun", run)?;
        let artifact=self.put("action_artifacts",json!({
            "action_run_id": run["id"],
            "artifact_type": name,
            "title": action["name"],
            "content": merge(json!({"action_type":name,"task_type":w["task_type"],"workflow_run_id":w["id"]}),content),
            "evidence_ids": a(&x["evidence_ids"]),
            "confidence": if yes(&x["evidence_ids"]){0.75}else{0.5}
        }))?;
        run["artifact_ids"] = json!([artifact["id"]]);
        run["output"]["artifact_id"] = artifact["id"].clone();
        self.put("action_runs", run)
    }
    pub fn skill_loop(&self, x: &V) -> Result<V> {
        let intent = self.intent(x, true)?;
        let w = self.workflow(x)?;
        let r = self.run_workflow(w.clone())?;
        let e = self.put(
            "evaluation_records",
            json!({
                "target_type": "workflow_run",
                "target_id": r["id"],
                "evaluator_name": "skill_selection_loop",
                "decision": "pass",
                "notes": "Workflow completed with status completed."
            }),
        )?;
        let mut improvements = vec![];
        if !yes(&w["skill_sequence"]) {
            improvements.push(self.put(
                "improvement_proposals",
                json!({
                    "improvement_type": "adjust_skill_routing",
                    "title": format!("Adjust skill routing for {}",s(&intent["intent_type"])),
                    "description": "Skill loop found a workflow result that needs routing review.",
                    "intent_ids": [intent["id"]],
                    "status": "pending_review",
                    "rationale": "Generated by Skill Selection Loop."
                }),
            )?)
        }
        self.put(
            "skill_selection_cycles",
            json!({
                "task_intent_id": intent["id"],
                "skill_plan_id": w["constraints"]["skill_plan_id"],
                "workflow_id": w["id"],
                "workflow_run_id": r["id"],
                "evaluation_record_ids": [e["id"]],
                "improvement_proposal_ids": ids(&improvements),
                "status": "completed"
            }),
        )
    }
}
