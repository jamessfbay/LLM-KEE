use super::*;
use std::collections::BTreeSet;
const CHECK: &str = "detect_missing_or_conflicting_information";
const TIMELINE: &str = "rebuild_timeline";
const ONTOLOGY: &str = "ontology_engineering";
fn recommended(x: &V) -> &'static str {
    let text = format!("{} {}", x["summary"], x["payload"]).to_lowercase();
    match s(&x["signal_type"]) {
        "graph_conflict" | "low_confidence_claim" => CHECK,
        "schema_gap" => ONTOLOGY,
        _ if text.contains("timeline") || text.contains("status") => TIMELINE,
        _ => "generate_intelligence_pack",
    }
}
impl Engine {
    pub fn monitor(&self, path: &str, preview: bool) -> Result<V> {
        let root = expand(path);
        let root = root.canonicalize().or_else(|_| std::path::absolute(root))?;
        let _g = lock(&self.root.join("monitor.lock"), true)?;
        let prev = self
            .list("monitor_snapshots")?
            .into_iter()
            .rev()
            .find(|v| v["root_path"] == json!(root))
            .unwrap_or(json!({"files":{}}));
        let old = &prev["files"];
        let mut files = json!({});
        if root.exists() {
            for entry in walkdir::WalkDir::new(&root).into_iter().filter_entry(|e| {
                let name = e.file_name().to_string_lossy();
                !matches!(
                    name.as_ref(),
                    ".git"
                        | ".venv"
                        | ".llm_kee"
                        | "__pycache__"
                        | ".pytest_cache"
                        | ".env"
                        | "target"
                ) && !name.starts_with(".env.")
            }) {
                let e = entry?;
                if !e.file_type().is_file() {
                    continue;
                }
                let p = e.path();
                let suffix = p
                    .extension()
                    .map(|t| format!(".{}", t.to_string_lossy().to_lowercase()))
                    .unwrap_or_default();
                if matches!(suffix.as_str(), ".pyc" | ".pyo") {
                    continue;
                }
                let key = if p == root {
                    Path::new(e.file_name())
                } else {
                    p.strip_prefix(&root)?
                }
                .to_string_lossy();
                let mut sha = Sha256::new();
                std::io::copy(&mut fs::File::open(p)?, &mut sha)?;
                let m = e.metadata()?;
                files[key.as_ref()] = json!({
                    "hash": format!("{:x}",sha.finalize()),
                    "mtime": m.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_secs_f64(),
                    "size": m.len(),
                    "suffix": suffix
                });
            }
        }
        let mut events = vec![];
        let mut signals = vec![];
        for path in files.as_object().unwrap().keys().chain(
            old.as_object()
                .context("invalid snapshot")?
                .keys()
                .filter(|k| files.get(k).is_none()),
        ) {
            let (b, c) = (&old[path], &files[path]);
            if b["hash"] == c["hash"] {
                continue;
            }
            let t = if b.is_null() {
                "created"
            } else if c.is_null() {
                "deleted"
            } else {
                "modified"
            };
            let mut event = model(
                "MonitorEvent",
                json!({
                    "root_path": root,
                    "path": path,
                    "event_type": t,
                    "old_hash": b["hash"],
                    "new_hash": c["hash"],
                    "old_mtime": b["mtime"],
                    "new_mtime": c["mtime"],
                    "metadata": select(if c.is_null(){b}else{c},&["suffix","size"])
                }),
            )?;
            if !preview {
                let lower = path.to_lowercase();
                let kind = [
                    ("conflict", "graph_conflict"),
                    ("schema", "schema_gap"),
                    ("ontology", "schema_gap"),
                    ("low_confidence", "low_confidence_claim"),
                    ("uncertain", "low_confidence_claim"),
                    ("orphan", "orphan_node"),
                ]
                .into_iter()
                .find(|(k, _)| lower.contains(k))
                .map_or("new_source", |z| z.1);
                let sig = self.put(
                    "signals",
                    json!({
                        "signal_type": kind,
                        "source_id": path,
                        "summary": format!("Monitor detected {t} file: {path}"),
                        "payload": event,
                        "priority": if t=="deleted"{5}else{8}
                    }),
                )?;
                event["signal_id"] = sig["id"].clone();
                self.put("monitor_events", event.clone())?;
                signals.push(sig);
            }
            events.push(event)
        }
        if preview {
            return Ok(json!(events));
        }
        self.put(
            "monitor_snapshots",
            json!({"root_path": root, "files": files, "event_ids": ids(&events)}),
        )?;
        Ok(json!(signals))
    }
    pub fn evolution(&self, x: V) -> Result<V> {
        let _g = lock(&self.root.join("evolution.lock"), true)?;
        let c = self.put("change_sets", x)?;
        let mut prev = self
            .list("knowledge_versions")?
            .into_iter()
            .filter(|v| v["target_id"] == c["target_id"] && v["target_type"] == c["target_type"])
            .max_by_key(|v| v["version"].as_u64())
            .unwrap_or_default();
        if !prev.is_null() {
            prev["status"] = json!("superseded");
            prev["valid_to"] = c["created_at"].clone();
            self.put("knowledge_versions", prev.clone())?;
        }
        let common = select(&c, &["target_id", "target_type", "reason"]);
        let v = self.put(
            "knowledge_versions",
            merge(
                common.clone(),
                json!({
                    "version": prev["version"].as_u64().unwrap_or(0)+1,
                    "valid_from": c["created_at"],
                    "status": "active",
                    "snapshot": c["after"],
                    "supersedes_version_id": prev["id"]
                }),
            ),
        )?;
        self.put(
            "evolution_events",
            merge(
                common,
                json!({
                    "event_type": c["operation"],
                    "change_set_id": c["id"],
                    "from_version_id": prev["id"],
                    "to_version_id": v["id"],
                    "evidence_ids": c["evidence_ids"]
                }),
            ),
        )
    }
    pub fn analyze(&self, signals: &[V]) -> Result<V> {
        let high = signals.iter().filter(|x| n(&x["priority"]) >= 8.).count();
        let level = if high > 0 {
            "high"
        } else if signals.is_empty() {
            "low"
        } else {
            "medium"
        };
        self.put("mape_analyses",json!({
            "signal_ids": ids(signals),
            "signal_count": signals.len(),
            "high_priority_count": high,
            "signal_types": signals.iter().map(|v|s(&v["signal_type"])).collect::<BTreeSet<_>>(),
            "impact_level": level,
            "recommended_actions": signals.iter().map(recommended).collect::<BTreeSet<_>>(),
            "requires_review": high>0,
            "rationale": format!("Analyzed {} signals with impact level {level}.",signals.len())
        }))
    }
    pub fn plan_mape(&self, analysis: &V, signals: &[V]) -> Result<V> {
        let mut steps = vec![];
        for name in a(&analysis["recommended_actions"]).iter().map(s) {
            let (task, terms): (&str, &[&str]) = match name {
                CHECK => (
                    "missing_or_conflict_detection",
                    &["conflict", "missing", "low_confidence"][..],
                ),
                TIMELINE => ("timeline_reconstruction", &["timeline", "status"]),
                ONTOLOGY => ("ontology_design", &["schema", "ontology"]),
                _ => ("intelligence_pack", &[""]),
            };
            let mut related: Vec<_> = signals
                .iter()
                .filter(|x| {
                    let text = format!("{} {} {}", x["signal_type"], x["summary"], x["payload"])
                        .to_lowercase();
                    terms.iter().any(|k| text.contains(k))
                })
                .collect();
            if related.is_empty() {
                related = signals.iter().collect()
            }
            let target = related.iter().find_map(|v| {
                v["payload"]["target_id"]
                    .as_str()
                    .or_else(|| v["source_id"].as_str())
            });
            let mut ev = vec![];
            for v in &related {
                for key in a(&v["payload"]["evidence_ids"]) {
                    if !ev.contains(key) {
                        ev.push(key.clone())
                    }
                }
            }
            steps.push(json!({
                "type": if name==ONTOLOGY{"workflow"}else{"action"},
                "action_type": name,
                "skill_ids": if name==ONTOLOGY{vec![ONTOLOGY]}else{vec![]},
                "input_payload": {"task_type":task,"target_id":target,"signals":related,"evidence_ids":ev}
            }))
        }
        self.put("mape_plans",json!({"analysis_id": analysis["id"], "steps": steps, "requires_review": analysis["requires_review"]}))
    }
    pub fn validate_artifact(&self, x: &V) -> Result<V> {
        let ok = yes(&x["evidence_ids"]);
        self.put(
            "validation_results",
            json!({
                "target_type": "action_artifact",
                "target_id": x["id"],
                "valid": ok,
                "issues": if ok{vec![]}else{vec!["Artifact has no evidence IDs."]}
            }),
        )
    }
    pub fn artifact_proposal(&self, x: &V) -> Result<V> {
        let key = &x["id"];
        self.put("proposals",json!({
            "proposal_type": "update_claim",
            "target_type": "claim",
            "target_id": key,
            "title": format!("Review action artifact: {}",s(&x["title"])),
            "rationale": format!("Action artifact {} produced update-ready intelligence.",s(key)),
            "evidence_ids": x["evidence_ids"],
            "proposed_change": select(x,&["artifact_type","content"]),
            "confidence": x["confidence"]
        }))
    }
    pub fn workflow_proposal(&self, run: &V) -> Result<V> {
        validate("WorkflowRun", run)?;
        let ev: Vec<_> = a(&run["steps"])
            .iter()
            .flat_map(|step| a(&step["output"]["evidence_ids"]))
            .collect();
        self.put("proposals",json!({
            "proposal_type":"pattern_proposal","target_type":"pattern","target_id":run["id"],
            "title":format!("Review workflow pattern: {}",s(&run["task_type"])),
            "rationale":format!("Workflow run {} completed and can be reviewed as a reusable pattern.",s(&run["id"])),
            "evidence_ids":ev,"proposed_change":merge(select(run,&["task_type","steps","output"]),json!({"workflow_run_id": run["id"]})),
            "confidence":if run["status"]=="completed"{0.7}else{0.4}
        }))
    }
    fn step(&self, step: &V, exec: &mut V) -> Result<()> {
        let input = &step["input_payload"];
        let r = match s(&step["type"]) {
            "workflow" => self.run_workflow(self.put(
                "workflow_definitions",
                json!({
                    "task_type": or(&input["task_type"],"workflow"),
                    "skill_sequence": a(&step["skill_ids"]),
                    "input_payload": input,
                    "constraints": {"source":"mape_plan","mape_plan_id":exec["plan_id"]}
                }),
            )?)?,
            "action" => self.action(s(&step["action_type"]), input)?,
            other => bail!("Unsupported MAPE step type: {other}"),
        };
        exec["action_run_ids"]
            .as_array_mut()
            .unwrap()
            .push(r["id"].clone());
        ensure!(r["status"] == "completed", "{}", r["output"]["error"]);
        for key in a(&r["artifact_ids"]) {
            exec["artifact_ids"]
                .as_array_mut()
                .unwrap()
                .push(key.clone());
            let x = self.get("action_artifacts", s(key))?;
            self.validate_artifact(&x)?;
            let p = self.artifact_proposal(&x)?;
            exec["proposal_ids"]
                .as_array_mut()
                .unwrap()
                .push(p["id"].clone());
            let report = self.evaluate(s(&p["id"]))?;
            exec["evaluation_ids"]
                .as_array_mut()
                .unwrap()
                .extend(ids(a(&report["results"])));
            exec["decision_ids"]
                .as_array_mut()
                .unwrap()
                .push(report["decision"]["id"].clone());
        }
        Ok(())
    }
    pub fn execute_plan(&self, plan: &V) -> Result<V> {
        let mut exec = model(
            "MAPEExecution",
            json!({"plan_id":plan["id"],"status":"completed"}),
        )?;
        for step in a(&plan["steps"]) {
            if let Err(err) = self.step(step, &mut exec) {
                exec["status"] = json!("completed_with_errors");
                exec["errors"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!(err.to_string()))
            }
        }
        self.put("mape_executions", exec)
    }
    pub fn mape(&self, input: &V, knowledge: bool) -> Result<V> {
        let signals = input
            .as_array()
            .context("expected array of signals")?
            .iter()
            .map(|x| self.put("signals", x.clone()))
            .collect::<Result<Vec<_>>>()?;
        let obs = self.put(
            "mape_observations",
            json!({
                "signal_ids": ids(&signals),
                "summary": format!("Observed {} learning signals.",signals.len()),
                "payload": {"signals":signals}
            }),
        )?;
        let analysis = self.analyze(&signals)?;
        let plan = self.plan_mape(&analysis, &signals)?;
        let exec = self.execute_plan(&plan)?;
        let refs = [
            "proposal_ids",
            "evaluation_ids",
            "decision_ids",
            "evolution_event_ids",
        ];
        let cycle=self.put("mape_cycles",merge(select(&exec,&refs),json!({
            "action_run_ids": exec["action_run_ids"],
            "artifact_ids": exec["artifact_ids"],
            "observation_ids": [obs["id"]],
            "analysis": analysis,
            "plan": plan,
            "execution": exec,
            "learned": {"notes":"MAPE cycle analyzed signals, planned actions, executed configured steps, and recorded resulting IDs."},
            "status": exec["status"]
        })))?;
        if knowledge {
            self.put("knowledge_evolution_cycles",merge(select(&cycle,&refs),json!({"signal_ids": ids(&signals), "mape_cycle_id": cycle["id"], "status": cycle["status"]})))
        } else {
            Ok(cycle)
        }
    }
}
