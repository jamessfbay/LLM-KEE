use super::*;
use std::process::Command;
impl Engine {
    pub fn feedback(&self, x: V) -> Result<V> {
        let mut f = model("UserFeedback", x)?;
        f["status"] = json!("interpreted");
        f["updated_at"] = json!(now());
        let kind = s(&f["feedback_type"]);
        let target = s(&f["target_type"]);
        let mut summary = format!("{kind} feedback for {target}");
        if yes(&f["comment"]) {
            summary.push_str(&format!(": {}", s(&f["comment"])))
        }
        let signal = self.put(
            "signals",
            json!({
                "signal_type": "feedback",
                "source_id": f["id"],
                "summary": summary,
                "payload": f,
                "priority": if matches!(kind,"correction"|"conflict"){8}else{5}
            }),
        )?;
        let p = self.proposal(&signal)?;
        f["status"] = json!("proposed");
        f["updated_at"] = json!(now());
        Ok(json!({"feedback": self.put("feedback",f)?, "proposal": p}))
    }
    pub fn proposal(&self, signal: &V) -> Result<V> {
        let x = &signal["payload"];
        let target = or(&x["target_type"], "claim");
        let op = match (s(&x["feedback_type"]), target) {
            ("missing_evidence", _) => "add_evidence",
            ("duplicate", "entity") => "merge_entity",
            (_, "relation") => "update_relation",
            (_, "schema") => "schema_change",
            ("rejection", _) => "retire_claim",
            _ => "update_claim",
        };
        let new = if yes(&x["new_value"]) {
            x["new_value"].clone()
        } else {
            json!({})
        };
        let ev = if yes(&new["evidence_ids"]) {
            a(&new["evidence_ids"])
        } else {
            a(&x["evidence_ids"])
        };
        self.put("proposals",json!({
            "proposal_type": op,
            "target_type": target,
            "target_id": x["target_id"],
            "title": format!("{op} for {target}"),
            "rationale": signal["summary"],
            "evidence_ids": ev,
            "source_signal_ids": [signal["id"]],
            "proposed_change": {"old_value":x["old_value"],"new_value":new,"comment":x["comment"]},
            "confidence": if ev.is_empty(){0.45}else{0.65}
        }))
    }
    fn direct(&self) -> bool {
        self.config["kg"]["enable_direct_adapter"] == true && yes(&self.config["kg"]["workspace"])
    }
    fn kg(&self, args: &[&str], data: Option<&V>) -> Result<V> {
        ensure!(self.direct(), "LLM-KG not configured");
        let cfg = &self.config["kg"];
        let path = env::var_os("LLM_KG_BIN")
            .map(PathBuf::from)
            .or_else(|| {
                cfg["project_path"].as_str().and_then(|p| {
                    ["release", "debug"]
                        .into_iter()
                        .map(|mode| expand(p).join("target").join(mode).join("llm-kg"))
                        .find(|p| p.is_file())
                })
            })
            .unwrap_or_else(|| "llm-kg".into());
        let mut cmd = Command::new(path);
        cmd.arg("--json")
            .arg("--workspace")
            .arg(expand(s(&cfg["workspace"])))
            .args(args);
        let mut file = None;
        if let Some(v) = data {
            let mut f = tempfile::NamedTempFile::new()?;
            serde_json::to_writer(&mut f, v)?;
            cmd.arg(f.path());
            file = Some(f)
        }
        let res = cmd.output().context("failed to start llm-kg")?;
        drop(file);
        ensure!(
            res.status.success(),
            "llm-kg failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        Ok(serde_json::from_slice(&res.stdout)?)
    }
    pub fn kg_object(&self, t: &str, key: &str) -> Result<V> {
        if !self.direct() {
            return Ok(json!({"id": key, "type": t, "status": "unconfigured"}));
        }
        let mut v = json!({});
        if t != "query" {
            v["verification"] = self.kg(&["verify", t, key], None)?
        }
        if t != "wiki_page" {
            v["trace"] = self.kg(&["trace", t, key], None)?
        }
        Ok(v)
    }
    pub fn repair(&self, x: &V) -> Result<V> {
        if !self.direct() {
            return Ok(json!({"status":"dry_run","payload":x}));
        }
        ensure!(
            self.config["runtime_mode"] == "standalone",
            "NOX owns writes"
        );
        ensure!(yes(&x["target_id"]), "target_id is required");
        let p = self.kg(
            &[
                "propose",
                or(&x["target_type"], "claim"),
                s(&x["target_id"]),
                "--change",
            ],
            Some(x.get("change").unwrap_or(x)),
        )?;
        Ok(json!({"status":"proposal_created","proposal":p}))
    }
    fn evidence(&self, key: &str) -> bool {
        let Ok(v) = self.kg(&["verify", "evidence", key], None) else {
            return false;
        };
        let item = &v["evidence"][0];
        v["valid"] == true
            && matches!(s(&v["review_state"]), "approved" | "auto_accepted")
            && yes(&item["source_content_hash"])
            && matches!((item["quote_start"].as_u64(),item["quote_end"].as_u64()),(Some(x),Some(y))if y>x)
    }
    pub fn apply(&self, key: &str) -> Result<V> {
        let _g = lock(&self.root.join("apply.lock"), true)?;
        let mut p = self.get("proposals", key)?;
        if self.config["runtime_mode"] != "standalone" || p["status"] != "approved" {
            return Ok(json!({
                "status": "rejected",
                "proposal_id": key,
                "message": if self.config["runtime_mode"]!="standalone"{"Direct apply is disabled; NOX owns authorization, execution, and activation.".to_owned()}else{format!("Proposal must be approved before apply; current status is {}.",s(&p["status"]))}
            }));
        }
        let plan = model(
            "UpdatePlan",
            json!({
                "proposal_id": key,
                "operation": p["proposal_type"],
                "target_type": p["target_type"],
                "target_id": p["target_id"],
                "status": "approved",
                "payload": {"rationale":p["rationale"],"evidence_ids":p["evidence_ids"],"change":p["proposed_change"],"approved":true}
            }),
        )?;
        let out = if self.direct() {
            self.kg(&["apply-plan"], Some(&plan))?
        } else {
            json!({
                "status": "dry_run",
                "message": "No direct LLM-KG adapter is configured; update plan was not applied.",
                "plan": plan
            })
        };
        if matches!(s(&out["status"]), "applied" | "dry_run") {
            p["status"] = json!("applied");
            self.put("proposals", p)?;
        }
        Ok(out)
    }
    pub fn evaluate(&self, key: &str) -> Result<V> {
        let mut p = self.get("proposals", key)?;
        let cfg = &self.config["evaluation"];
        let mut results = vec![];
        let mut add = |t: &str, v: V| -> Result<()> {
            results.push(self.put(
                "evaluations",
                merge(
                    json!({"proposal_id": key, "evaluator_type": t, "evaluator_name": t}),
                    v,
                ),
            )?);
            Ok(())
        };
        if cfg["enable_rule_engine"] == true {
            let mut c = vec![];
            if s(&p["rationale"]).trim().is_empty() {
                c.push("Proposal rationale is required.")
            }
            if n(&p["confidence"]) < 0.2 {
                c.push("Proposal confidence is too low.")
            }
            add(
                "rule_engine",
                if c.is_empty() {
                    score(0.9, "pass")
                } else {
                    merge(score(0.2, "fail"), json!({"concerns": c}))
                },
            )?;
        }
        if cfg["enable_evidence_checker"] == true {
            let ev = a(&p["evidence_ids"]);
            let missing = ev.is_empty()
                && matches!(
                    s(&p["proposal_type"]),
                    "create_claim" | "update_claim" | "update_relation" | "schema_change"
                );
            let bad: Vec<_> = ev.iter().filter(|e| !self.evidence(s(e))).collect();
            let mut r = json!({
                "criterion": "evidence_integrity",
                "scorer_version": "evidence-resolution/2",
                "evidence_refs": ev
            });
            r = if missing {
                json!({
                    "score": 0.25,
                    "decision": "need_more_evidence",
                    "concerns": ["Evidence-backed proposals require at least one evidence ID."],
                    "recommended_changes": ["Attach source evidence before approval."]
                })
            } else if !bad.is_empty() {
                merge(
                    r,
                    json!({
                        "score": 0.3,
                        "decision": "need_more_evidence",
                        "concerns": ["Evidence identifiers were not resolved to accepted immutable evidence."],
                        "unknowns": bad
                    }),
                )
            } else {
                merge(r, score(0.85, "pass"))
            };
            add("evidence_checker", r)?;
        }
        if cfg["enable_conflict_checker"] == true {
            let c = a(&p["proposed_change"]["conflicts_with"]);
            add(
                "conflict_checker",
                merge(
                    json!({"criterion": "typed_conflict_state", "scorer_version": "typed-conflict/2"}),
                    if c.is_empty() {
                        score(0.8, "pass")
                    } else {
                        json!({
                            "decision": "conflict",
                            "score": 0.35,
                            "concerns": ["Proposal declares unresolved typed conflicts."],
                            "evidence_refs": c
                        })
                    },
                ),
            )?;
        }
        if cfg["enable_behavior_signal"] == true {
            let obs = a(&p["proposed_change"]["evaluation_observations"]);
            add(
                "behavior_signal",
                merge(
                    json!({"criterion": "observed_behavior", "scorer_version": "measured-behavior/2"}),
                    if obs.is_empty() {
                        json!({
                            "decision": "review",
                            "score": 0.5,
                            "unknowns": ["behavior_outcome"],
                            "concerns": ["No measured behavior observations were supplied."]
                        })
                    } else if obs.iter().all(|o| o["passed"] == true) {
                        score(0.8, "pass")
                    } else {
                        score(0.2, "fail")
                    },
                ),
            )?;
        }
        for j in a(&cfg["judges"]) {
            if j["enabled"] == true {
                add("llm_judge", judge(&p, j))?
            }
        }
        let mut weights = 0.;
        let mut total = 0.;
        let mut counts = HashMap::new();
        let mut concerns = vec![];
        for r in &results {
            weights += n(&r["weight"]);
            total += n(&r["score"]) * n(&r["weight"]);
            *counts.entry(s(&r["decision"])).or_insert(0usize) += 1;
            concerns.extend_from_slice(a(&r["concerns"]))
        }
        if results.is_empty() {
            concerns.push(json!("No evaluator results were produced."))
        }
        let value = if weights > 0. { total / weights } else { 0. };
        let rec = ["fail", "need_more_evidence", "conflict", "review"]
            .into_iter()
            .find(|t| counts.contains_key(t))
            .unwrap_or(if value < 0.7 { "review" } else { "pass" });
        let agg=self.put("aggregates",json!({
            "proposal_id": key,
            "final_score": value,
            "agreement_level": counts.values().max().copied().unwrap_or(0) as f64/results.len().max(1) as f64,
            "recommendation": rec,
            "evaluator_count": results.len(),
            "concerns": concerns
        }))?;
        let (d, reason, actions) = match rec {
            "fail" => (
                "reject",
                "One or more evaluators failed the proposal.",
                vec![],
            ),
            "conflict" => (
                "conflict_review",
                "Conflict checker found a potential contradiction.",
                vec!["Review conflicting graph records."],
            ),
            "need_more_evidence" => (
                "need_more_evidence",
                "Evidence checker requires stronger source support.",
                vec!["Attach evidence IDs or source references."],
            ),
            _ => (
                "pending_review",
                "Screening results are advisory; explicit review and an external experiment are required.",
                vec![],
            ),
        };
        let decision = self.put(
            "decisions",
            json!({
                "proposal_id": key,
                "decision": d,
                "reason": reason,
                "final_score": value,
                "required_actions": actions
            }),
        )?;
        p["updated_at"] = json!(now());
        p["status"] = json!(if d == "reject" { "rejected" } else { d });
        self.put("proposals", p)?;
        Ok(json!({"results": results, "aggregate": agg, "decision": decision}))
    }
}
fn score(score: f64, d: &str) -> V {
    json!({"score":score,"decision":d})
}
fn judge(p: &V, j: &V) -> V {
    let (name, provider, model) = (s(&j["name"]), s(&j["provider"]), s(&j["model"]));
    let mut out = json!({"weight": j["weight"], "evaluator_name": name});
    let mut c = vec![];
    if !yes(&p["proposed_change"]["new_value"]) {
        c.push("No proposed new value was supplied.".to_string())
    }
    if s(&p["rationale"]).chars().count() < 12 {
        c.push("Rationale is too short to judge semantic quality.".into())
    }
    let delta = format!("{provider}:{model}:{name}")
        .to_lowercase()
        .chars()
        .map(|x| x as i64)
        .sum::<i64>()
        % 7
        - 3;
    let value = if c.is_empty() { 0.8 } else { 0.45 } + delta as f64 / 100.;
    if provider == "openai" {
        let key = or(&j["api_key_env"], "OPENAI_API_KEY");
        if let Ok(api) = env::var(key)
            && !api.is_empty()
        {
            if let Ok(r) = generation::judge(model, &api, p) {
                let d = match s(&r["decision"]) {
                    d @ ("pass" | "fail" | "conflict" | "need_more_evidence") => d,
                    _ => "review",
                };
                return merge(
                    out,
                    json!({
                        "decision": d,
                        "score": r["score"].as_f64().unwrap_or(0.5).clamp(0.,1.),
                        "concerns": a(&r["concerns"]),
                        "recommended_changes": a(&r["recommended_changes"]),
                        "criterion": "advisory_semantic_review",
                        "evidence_refs": p["evidence_ids"],
                        "scorer_version": format!("llm-advisory-judge/2:{provider}:{model}")
                    }),
                );
            }
            c.push("OpenAI judge fallback after provider error.".into())
        } else {
            c.push(format!(
                "OpenAI judge fallback: missing API key environment variable {key}."
            ))
        }
    } else if provider != "mock" {
        return merge(
            out,
            json!({
                "decision": "review",
                "score": 0.5,
                "criterion": "advisory_semantic_review",
                "scorer_version": "llm-advisory-judge/2",
                "unknowns": ["provider_not_implemented"],
                "concerns": [format!("LLM judge provider is not implemented: {provider}")]
            }),
        );
    }
    out["concerns"] = json!(c);
    merge(
        out,
        score(
            value,
            if value >= 0.7 && provider == "mock" {
                "pass"
            } else {
                "review"
            },
        ),
    )
}
