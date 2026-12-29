use super::*;
pub(crate) fn receipt(root: &Path, folder: &str, key: &str) -> Result<(fs::File, PathBuf)> {
    let dir = root.join(folder);
    fs::create_dir_all(&dir)?;
    let p = dir.join(format!("{}.json", hash(key)));
    Ok((lock(&p.with_extension("lock"), false)?, p))
}
fn summary(route: &str, v: &V) -> Result<(V, bool)> {
    Ok(match route {
        "action run" => {
            ensure!(v["status"] == "completed", "{}", s(&v["output"]["error"]));
            (
                json!({
                    "action_run_ids": [v["id"]],
                    "artifact_ids": v["artifact_ids"],
                    "workflow_run_id": v["workflow_run_id"],
                    "action_status": v["status"]
                }),
                yes(&v["artifact_ids"]),
            )
        }
        "mape run" => (
            merge(
                select(v, &["action_run_ids", "artifact_ids", "proposal_ids"]),
                json!({
                    "mape_cycle_id": v["id"],
                    "signal_ids": v["analysis"]["signal_ids"],
                    "execution_status": v["execution"]["status"]
                }),
            ),
            v["execution"]["status"] == "completed",
        ),
        "loops knowledge run" => (
            merge(
                select(v, &["mape_cycle_id", "signal_ids", "proposal_ids"]),
                json!({"knowledge_evolution_cycle_id":v["id"], "execution_status": v["status"]}),
            ),
            v["status"] == "completed",
        ),
        "loops skill run" => (json!({"skill_cycle_id": v["id"]}), true),
        "loops agent run" => (json!({"agent_cycle_id": v["id"], "proposal_ids": []}), true),
        "failures record" => (json!({"failure_id": v["id"]}), true),
        "memory search" => (
            json!({"memory_paths": a(&v["matches"]).iter().map(|m|&m["path"]).collect::<Vec<_>>()}),
            yes(&v["matches"]),
        ),
        "dream run" => (
            json!({
                "dream_run_id": v["run"]["id"],
                "proposal_ids": v["run"]["proposal_ids"],
                "diary_id": v["run"]["diary_id"]
            }),
            true,
        ),
        _ => bail!("unsupported runtime command"),
    })
}
pub fn stream(e: &Engine, route: &str, args: &clap::ArgMatches, c: V) -> Result<()> {
    let mut c = model("RuntimeCommand", c)?;
    ensure!(c["engine"] == "llm-kee", "Runtime command engine mismatch");
    c["tenant_context"] = model("TenantContext", c["tenant_context"].take())?;
    let (_g, path) = receipt(&e.root, "operations", s(&c["idempotency_key"]))?;
    let mut seq = 0;
    let mut emit = |kind: &str, status: &str, payload: V, refs: &V, err: Option<V>| -> Result<()> {
        seq += 1;
        let mut v = merge(
            select(
                &c,
                &[
                    "correlation_id",
                    "decision_id",
                    "run_id",
                    "step_id",
                    "engine",
                    "operation",
                    "tenant_context",
                ],
            ),
            json!({"kind": kind, "status": status, "sequence": seq, "payload": payload, "references": refs}),
        );
        v = model("RuntimeEvent", v)?;
        if let Some(error) = err {
            v["error"] = error
        } else {
            v.as_object_mut().unwrap().remove("error");
        }
        writeln!(std::io::stdout(), "{v}")?;
        std::io::stdout().flush()?;
        Ok(())
    };
    let mut rec = if path.exists() {
        read(&path)?
    } else {
        merge(
            select(&c, &["idempotency_key", "operation", "input_hash"]),
            json!({"status": "running", "started_at": now(), "completed_at": null, "output": {}}),
        )
    };
    ensure!(
        rec["input_hash"] == c["input_hash"] && rec["operation"] == c["operation"],
        "idempotency key bound to a different input hash or operation"
    );
    if matches!(s(&rec["status"]), "succeeded" | "insufficient") {
        let mut status = s(&rec["status"]);
        let mut refs = rec["output"].clone();
        // Older knowledge receipts could report success despite a failed underlying MAPE step.
        if route == "loops knowledge run" && status == "succeeded" {
            let mape = e.get("mape_cycles", s(&refs["mape_cycle_id"]))?;
            let execution = &mape["execution"]["status"];
            if execution != "completed" {
                status = "insufficient";
            }
            refs["execution_status"] = execution.clone();
        }
        return emit(
            "step.completed",
            status,
            json!({"replayed":true}),
            &refs,
            None,
        );
    }
    write(&path, &rec)?;
    emit(
        "step.started",
        "running",
        json!({"command":route.split_whitespace().next()}),
        &json!({}),
        None,
    )?;
    let result = (|| {
        let phases: &[&str] = match route {
            "action run" => &["plan_action"],
            "mape run" => &["monitor", "analyze", "plan", "execute", "knowledge"],
            "loops knowledge run"
            | "loops skill run"
            | "loops agent run"
            | "failures record"
            | "memory search"
            | "dream run" => &[],
            _ => bail!("unsupported stream command {route}"),
        };
        for p in phases {
            emit(
                "step.progress",
                "running",
                json!({"phase":p}),
                &json!({}),
                None,
            )?
        }
        summary(route, &cli::dispatch(e, route, args, &c)?)
    })();
    rec["completed_at"] = json!(now());
    match result {
        Ok((out, ok)) => {
            let status = if ok { "succeeded" } else { "insufficient" };
            rec["status"] = json!(status);
            rec["output"] = out.clone();
            write(&path, &rec)?;
            if yes(&out["artifact_ids"]) || yes(&out["proposal_ids"]) {
                emit("artifact.created", status, json!({}), &out, None)?
            }
            let mut counts = json!({});
            for (k, v) in out.as_object().unwrap() {
                if let Some(name) = k.strip_suffix("_ids") {
                    counts[format!("{name}_count")] = json!(a(v).len())
                }
            }
            emit("step.completed", status, counts, &out, None)
        }
        Err(err) => {
            rec["status"] = json!("failed");
            rec["output"] = json!({"error":err.to_string()});
            write(&path, &rec)?;
            emit(
                "step.failed",
                "failed",
                json!({}),
                &json!({}),
                Some(json!({"code": "kee_failed", "message": err.to_string(), "retryable": true})),
            )?;
            Err(err)
        }
    }
}
