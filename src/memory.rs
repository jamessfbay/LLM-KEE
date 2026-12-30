use super::*;

/// Select a closed diagnostic template. Never embed input, task answers or paths.
pub(crate) fn distill(hint: &str) -> Result<V> {
    ensure!(
        !hint.trim().is_empty() && hint.len() <= 2048,
        "invalid hint length"
    );
    let text = hint.to_lowercase();
    let has = |tokens: &[&str]| tokens.iter().any(|t| text.contains(t));
    let rules = [
        (
            has(&["mutex", "lock", "锁"]) && has(&["await", "异步等待"]),
            "async-lock/v1",
            "When async workers stall, inspect lock scope across await points. Preserve synchronization invariants and run contention tests.",
        ),
        (
            has(&["filename", "file name", "文件名"])
                && has(&["identifier", "symbol", "标识符", "符号"]),
            "filename-symbol/v1",
            "When locating a changed file, keep explicit filenames first. Use quoted identifiers to propose additional filenames within the same search budget. Check each path in the repository.",
        ),
        (
            has(&["schema", "contract", "契约"]) && has(&["output", "response", "输出", "响应"]),
            "output-contract/v1",
            "When a response fails validation, compare output field names, types and required fields against the pinned contract. Do not weaken the verifier.",
        ),
    ];
    let mut hits = rules.iter().filter(|r| r.0);
    if let (Some((_, id, rule)), None) = (hits.next(), hits.next()) {
        Ok(
            json!({"schema":"kee.hint/v1","status":"candidate","template":id,
            "heuristic":rule,"production_authorized":false}),
        )
    } else {
        Ok(
            json!({"schema":"kee.hint/v1","status":"hold","reason":"ambiguous_or_unknown",
            "production_authorized":false}),
        )
    }
}

#[test]
fn hint_is_never_copied_or_authorized() {
    let r = distill("Check the lock across await in private-file").unwrap();
    assert_eq!(r["template"], "async-lock/v1");
    assert_eq!(r["production_authorized"], false);
    assert!(!r.to_string().contains("private-file"));
    for hint in ["unknown", "lock await and output schema"] {
        assert_eq!(distill(hint).unwrap()["status"], "hold");
    }
    assert_eq!(
        distill("文件名和标识符").unwrap()["template"],
        "filename-symbol/v1"
    );
    assert_eq!(
        distill("check response schema").unwrap()["template"],
        "output-contract/v1"
    );
}
fn safe(x: &str) -> String {
    x.chars()
        .take(120)
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, '-' | '_') {
                c
            } else {
                '-'
            }
        })
        .collect()
}
fn scoped(scope: &str, key: &V) -> String {
    match scope {
        "project" => format!("projects/{}/MEMORY.md", safe(or(key, "unknown"))),
        "agent" => format!("agents/{}/MEMORY.md", safe(or(key, "default"))),
        "scratch" => format!("scratch/{}.md", safe(or(key, "scratch"))),
        _ => "org/MEMORY.md".into(),
    }
}
fn normalize(x: &str) -> String {
    let today = chrono::Local::now().date_naive().to_string();
    let mut v = x.to_string();
    for (word, val) in [
        ("Yesterday", format!("the day before {today}")),
        ("Today", today.clone()),
        ("Tomorrow", format!("the day after {today}")),
    ] {
        v = v.replace(word, &val).replace(&word.to_lowercase(), &val)
    }
    v
}
fn append(current: &str, title: &str, body: &str) -> String {
    let prefix = if current.trim_end().is_empty() {
        "# Organization Memory"
    } else {
        current.trim_end()
    };
    format!(
        "{prefix}\n\n## {title} ({})\n{}\n",
        Utc::now().date_naive(),
        normalize(body).trim()
    )
}
fn content(p: &Path) -> Result<String> {
    if p.try_exists()? {
        Ok(fs::read_to_string(p)?)
    } else {
        Ok(String::new())
    }
}
struct Lease(PathBuf, fs::File);
impl Drop for Lease {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let _ = self.1.unlock();
    }
}
impl Engine {
    fn lease(&self, name: &str, target: &str, base: &V) -> Result<Lease> {
        let name = safe(name);
        let dir = self.root.join("locks");
        fs::create_dir_all(&dir)?;
        let guard = lock(&dir.join(format!("{name}.guard")), false).context("Lock conflict")?;
        let p = dir.join(format!("{name}.lock"));
        if p.exists() {
            let old = read(&p)?;
            ensure!(
                chrono::DateTime::parse_from_rfc3339(s(&old["expires_at"]))? <= Utc::now(),
                "Lock conflict for {target}"
            )
        }
        write(
            &p,
            &json!({
                "owner": format!("llm-kee:{name}"),
                "target": target,
                "base_hash": base,
                "created_at": now(),
                "expires_at": (Utc::now()+chrono::Duration::minutes(15)).to_rfc3339()
            }),
        )?;
        Ok(Lease(p, guard))
    }
    fn memory_path(&self, rel: &str) -> Result<PathBuf> {
        let mut p = self.root.join("memory");
        ensure!(
            !p.is_symlink() && !rel.is_empty(),
            "Memory path boundary violation."
        );
        for part in Path::new(rel).components() {
            ensure!(
                matches!(part, std::path::Component::Normal(_)),
                "Memory path boundary violation."
            );
            p.push(part);
            ensure!(!p.is_symlink(), "Memory path boundary violation.")
        }
        Ok(p)
    }
    pub fn memory(&self, scope: &str, key: Option<&str>) -> Result<V> {
        let rel = scoped(scope, &json!(key));
        let body = content(&self.memory_path(&rel)?)?;
        Ok(json!({
            "file": model("MemoryFile",json!({"scope":scope,"subject_id":key,"path":rel,"hash":hash(&body)}))?,
            "content": body
        }))
    }
    fn markdown(&self) -> Result<Vec<(String, String)>> {
        let root = self.memory_path("org")?.parent().unwrap().to_owned();
        fs::create_dir_all(&root)?;
        let mut out = vec![];
        for e in walkdir::WalkDir::new(&root) {
            let e = e?;
            let p = e.path();
            if !e.file_type().is_file() || p.extension().and_then(|x| x.to_str()) != Some("md") {
                continue;
            }
            let rel = p.strip_prefix(&root)?.to_string_lossy();
            if !rel.starts_with(".drafts/") && !rel.starts_with(".dreams/") {
                out.push((rel.into_owned(), fs::read_to_string(p)?))
            }
        }
        out.sort();
        Ok(out)
    }
    pub fn memories(&self) -> Result<V> {
        let mut files = vec![];
        for (rel, body) in self.markdown()? {
            let parts: Vec<_> = rel.split('/').collect();
            let (scope, key) = match parts.as_slice() {
                ["projects", k, ..] => ("project", Some(*k)),
                ["agents", k, ..] => ("agent", Some(*k)),
                ["scratch", ..] => (
                    "scratch",
                    Path::new(&rel).file_stem().and_then(|t| t.to_str()),
                ),
                _ => ("org", None),
            };
            files.push(model(
                "MemoryFile",
                json!({"scope": scope, "subject_id": key, "path": rel, "hash": hash(body)}),
            )?)
        }
        // The manifest describes the current scan. memory_files keeps prior scans
        // as well, matching existing workspaces and preserving historical IDs.
        let _g = lock(&self.root.join("memory_files.lock"), true)?;
        let mut history = self.list("memory_files")?;
        let manifest = V::Array(files);
        history.extend_from_slice(a(&manifest));
        let mut v = json!({
            "files": history,
            "drafts": self.list("memory_drafts")?,
            "memory_root": self.root.join("memory")
        });
        write(&self.root.join("memory_files.json"), &v["files"])?;
        write(&self.memory_path(".manifest.json")?, &manifest)?;
        for t in [
            "dream_runs",
            "dream_insights",
            "dream_proposals",
            "dream_diaries",
        ] {
            v[t] = json!(self.list(t)?)
        }
        Ok(v)
    }
    pub fn search(&self, query: &str) -> Result<V> {
        let needle = query.trim().to_lowercase();
        let mut matches = vec![];
        for (rel, body) in self.markdown()? {
            let lower = body.to_lowercase();
            let path = self.memory_path(&rel)?.to_string_lossy().to_lowercase();
            if lower.contains(&needle)
                || path.contains(&needle)
                || needle
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .any(|t| t.len() > 3 && (lower.contains(t) || path.contains(t)))
            {
                let i = lower[..lower.find(&needle).unwrap_or(0)].chars().count();
                let start = i.saturating_sub(120);
                let excerpt = body
                    .chars()
                    .skip(start)
                    .take(i + 240 - start)
                    .collect::<String>();
                matches.push(json!({"path": rel, "hash": hash(body), "excerpt": excerpt.trim()}))
            }
        }
        Ok(json!({"query":query,"matches":matches}))
    }
    pub fn draft(&self, x: &V) -> Result<V> {
        let rel = or(&x["target_path"], &scoped(s(&x["scope"]), &x["subject_id"])).to_string();
        let current = content(&self.memory_path(&rel)?)?;
        let mut meta = x.clone();
        meta.as_object_mut()
            .context("expected memory draft")?
            .remove("proposed_content");
        let mut proposed = normalize(s(&x["proposed_content"]));
        if proposed.is_empty() {
            proposed = append(
                &current,
                or(&x["title"], "Memory Update"),
                or(&x["summary"], or(&x["rationale"], "No summary provided.")),
            )
        }
        let d = model(
            "MemoryDraft",
            json!({
                "target_path": rel,
                "base_hash": hash(current),
                "proposed_content": proposed,
                "rationale": or(&x["rationale"],"Proposed memory update."),
                "metadata": meta
            }),
        )?;
        write(
            &self.memory_path(&format!(".drafts/{}.json", safe(s(&d["id"]))))?,
            &d,
        )?;
        self.put("memory_drafts", d)
    }
    pub fn review_draft(&self, key: &str, approve: bool) -> Result<V> {
        let d = self.get("memory_drafts", key)?;
        let rel = s(&d["target_path"]);
        let _guard = self.lease(&format!("memory-{rel}"), rel, &d["base_hash"])?;
        let mut d = self.get("memory_drafts", key)?;
        ensure!(d["status"] == "pending_review", "draft already reviewed");
        if approve {
            ensure!(
                self.config["runtime_mode"] == "standalone",
                "NOX owns activation"
            );
            let p = self.memory_path(rel)?;
            ensure!(
                d["base_hash"] == hash(content(&p)?),
                "Memory hash conflict for {rel}"
            );
            atomic(&p, normalize(s(&d["proposed_content"])))?;
            d["status"] = json!("applied");
            d["applied_at"] = json!(now())
        } else {
            d["status"] = json!("rejected");
            d["rejected_at"] = json!(now())
        }
        d["updated_at"] = json!(now());
        let d = self.put("memory_drafts", d)?;
        if approve {
            self.memories()?;
        }
        Ok(d)
    }
    pub fn review_dream(&self, key: &str, approve: bool, notes: Option<&str>) -> Result<V> {
        let p = self.get("dream_proposals", key)?;
        self.review_draft(s(&p["memory_draft_id"]), approve)?;
        self.put("dream_proposals",merge(p,json!({"status": if approve{"approved"}else{"rejected"}, "updated_at": now(), "review_notes": notes})))
    }
    pub fn dream(&self, x: &V) -> Result<V> {
        let _guard = self.lease("dream", "dreaming", &V::Null)?;
        let raw = if x.is_array() {
            x.clone()
        } else if x["audit_traces"].is_array() {
            x["audit_traces"].clone()
        } else if let Some(path) = x["audit_file"].as_str() {
            read(expand(path))?
        } else {
            json!([])
        };
        let traces: Vec<_> = raw
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_else(|| std::slice::from_ref(&raw))
            .iter()
            .filter(|v| v.is_object())
            .collect();
        let mut run = model(
            "DreamRun",
            json!({
                "source_trace_ids": traces.iter().map(|v|pick(v,&["id","decision_id"])).collect::<Vec<_>>(),
                "token_budget": x["token_budget"].as_u64().unwrap_or(0),
                "metadata": {"trace_count":traces.len(),"source":or(&x["source"],"manual")}
            }),
        )?;
        let rid = s(&run["id"]).to_string();
        let mut missing = vec![];
        let mut reviews = vec![];
        let mut empty = 0;
        let mut sources = std::collections::HashSet::new();
        for t in &traces {
            sources.insert(pick(t, &["decision_id", "id"]));
            let mut gaps = a(&t["evidence"]["payload"]["missing_data"]);
            if gaps.is_empty() {
                gaps = a(&t["event"]["context"]["missing_data"])
            }
            missing.extend(gaps.iter().map(|v| s(v).to_string()));
            if t["kg"]["payload"]["used_claim_count"] == 0 {
                empty += 1
            }
            let review = or(&t["review"]["status"], s(&t["human_review"]["status"]));
            if !review.is_empty() {
                reviews.push(review.to_string())
            }
        }
        for f in self.list("failure_records")? {
            missing.push(format!("Failure memory repeats: {}", s(&f["failure_type"])))
        }
        let mut rows = vec![];
        if let Some((m, count)) = most(&missing) {
            rows.push((
                format!("Repeated evidence gap: {m}"),
                count,
                json!({"kind": "missing_evidence", "top_missing_data": m}),
            ))
        }
        if empty > 0 {
            rows.push((
                "KG traces frequently have no claim/evidence IDs.".into(),
                empty,
                json!({"kind":"empty_kg_trace"}),
            ))
        }
        if let Some((m, count)) = most(&reviews) {
            rows.push((
                format!("Human review pattern repeats: {m}."),
                count,
                json!({"kind":"human_review_pattern"}),
            ))
        }
        if rows.is_empty() {
            rows.push((
                "No repeated cross-session pattern was strong enough to update memory.".into(),
                1,
                json!({"kind":"no_update"}),
            ))
        }
        let mut insights = vec![];
        let mut proposals = vec![];
        let mut narrative = format!(
            "# Dream Diary {rid}\n\nReviewed {} decision traces and produced {} insights.\n\n## Insights",
            traces.len(),
            rows.len()
        );
        for (summary, count, meta) in rows {
            let div = sources.len().min(3);
            let score = (count + div + 2) as f64;
            let insight = self.put(
                "dream_insights",
                json!({
                    "dream_run_id": rid,
                    "summary": summary,
                    "frequency": count,
                    "relevance": 1.0,
                    "query_diversity": div,
                    "recency": 1.0,
                    "cross_day_repeat": if div>1{1.0}else{0.0},
                    "concept_richness": 1.0,
                    "score": score,
                    "metadata": meta
                }),
            )?;
            narrative.push_str(&format!("\n- {summary} (score {score:.2})"));
            if score >= 3. {
                let rel = "org/MEMORY.md";
                let section = append(
                    &content(&self.memory_path(rel)?)?,
                    "Dream Insight",
                    &format!(
                        "{summary}\n\nRecommended operating behavior: search official planning agendas, permit portals, and source-linked evidence before treating approval-risk decisions as complete."
                    ),
                );
                let draft=self.draft(&json!({
                    "target_path": rel,
                    "proposed_content": section,
                    "rationale": format!("Dreaming generated this update from insight {}.",s(&insight["id"])),
                    "dream_run_id": rid,
                    "insight_id": insight["id"]
                }))?;
                proposals.push(self.put(
                    "dream_proposals",
                    json!({
                        "dream_run_id": rid,
                        "memory_draft_id": draft["id"],
                        "target_memory_path": rel,
                        "change_summary": summary,
                        "diff": format!("+ {summary}"),
                        "confidence": (0.5+score/10.).min(0.95)
                    }),
                )?)
            }
            insights.push(insight)
        }
        narrative.push_str("\n\n## Proposed Memory Updates");
        if proposals.is_empty() {
            narrative.push_str("\n- No memory update proposed.")
        }
        for p in &proposals {
            narrative.push_str(&format!(
                "\n- {} -> {}",
                s(&p["change_summary"]),
                s(&p["target_memory_path"])
            ))
        }
        run["insight_ids"] = json!(ids(&insights));
        run["proposal_ids"] = json!(ids(&proposals));
        let diary = self.put(
            "dream_diaries",
            json!({
                "dream_run_id": rid,
                "title": format!("Dream Diary {rid}"),
                "narrative": narrative,
                "insight_ids": run["insight_ids"],
                "proposal_ids": run["proposal_ids"]
            }),
        )?;
        run["diary_id"] = diary["id"].clone();
        run["updated_at"] = json!(now());
        let run = self.put("dream_runs", run)?;
        write(
            &self.memory_path(&format!(".dreams/{rid}.json"))?,
            &json!({"run":run,"diary":diary}),
        )?;
        Ok(json!({"run": run, "diary": diary, "insights": insights, "proposals": proposals}))
    }
    pub fn schedule(&self, op: &str, x: V, minutes: u64) -> Result<V> {
        let path = self.root.join("dream_schedule.json");
        let mut state = if path.exists() {
            read(&path).unwrap_or(json!({"status": "error", "error": "schedule_state_unreadable"}))
        } else {
            json!({
                "status": "idle",
                "last_run": null,
                "next_due": null,
                "last_dream_run_id": null,
                "interval_minutes": null,
                "error": null
            })
        };
        if op == "status" {
            let mut locks = vec![];
            let dir = self.root.join("locks");
            if dir.exists() {
                for e in fs::read_dir(dir)? {
                    let p = e?.path();
                    if p.extension().is_some_and(|v| v == "lock") {
                        locks.push(merge(
                            read(&p).unwrap_or(json!({"error": "unreadable_lock"})),
                            json!({"path":p}),
                        ))
                    }
                }
            }
            return Ok(merge(state, json!({"locks": locks, "schedule_path": path})));
        }
        let _g = lock(&self.root.join("scheduler.lock"), false)?;
        let (tx, rx) = std::sync::mpsc::channel();
        if op == "start" {
            ctrlc::set_handler(move || {
                let _ = tx.send(());
            })?;
            state["interval_minutes"] = json!(minutes)
        }
        let input = merge(
            json!({"source":"scheduler"}),
            if x.is_array() {
                json!({"audit_traces":x})
            } else {
                x
            },
        );
        loop {
            let start = Utc::now();
            state = merge(
                state,
                json!({"status": "running", "error": null, "updated_at": now()}),
            );
            write(&path, &state)?;
            match self.dream(&input) {
                Ok(mut y) => {
                    state = merge(
                        state,
                        json!({
                            "status": "idle",
                            "updated_at": now(),
                            "last_run": start.to_rfc3339(),
                            "last_dream_run_id": y["run"]["id"],
                            "next_due": (start+chrono::Duration::hours(24)).to_rfc3339()
                        }),
                    );
                    write(&path, &state)?;
                    if op == "run" {
                        y["scheduler"] = state;
                        return Ok(y);
                    }
                }
                Err(e) => {
                    write(
                        &path,
                        &merge(
                            state,
                            json!({"status": "error", "error": e.to_string(), "updated_at": now()}),
                        ),
                    )?;
                    return Err(e);
                }
            }
            if rx
                .recv_timeout(std::time::Duration::from_secs(
                    minutes.max(1).saturating_mul(60),
                ))
                .is_ok()
            {
                state["status"] = json!("stopped");
                write(&path, &state)?;
                return Ok(json!({"scheduler":state}));
            }
        }
    }
}
fn most(items: &[String]) -> Option<(&str, usize)> {
    let mut counts = HashMap::new();
    for x in items {
        *counts.entry(x).or_insert(0) += 1
    }
    items
        .iter()
        .rev()
        .max_by_key(|x| counts[*x])
        .map(|x| (x.as_str(), counts[x]))
}
