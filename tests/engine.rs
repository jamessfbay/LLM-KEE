use anyhow::Result;
use llm_kee::Engine;
use serde_json::{Value as V, json};
use std::{fs, path::Path};
fn correction() -> V {
    json!({
        "target_type": "claim",
        "target_id": "claim_1",
        "feedback_type": "correction",
        "old_value": {"text":"A requires B"},
        "new_value": {"text":"A requires C","evidence_ids":["ev_1"]},
        "comment": "The source says C."
    })
}
#[test]
fn gates_feedback_and_preserves_review_authority() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let e = Engine::open(dir.path())?;
    let result = e.feedback(correction())?;
    assert_eq!(result["feedback"]["status"], "proposed");
    let key = result["proposal"]["id"].as_str().unwrap();
    let report = e.evaluate(key)?;
    assert_eq!(report["results"].as_array().unwrap().len(), 7);
    assert_eq!(report["decision"]["decision"], "need_more_evidence");
    assert!(report["aggregate"]["final_score"].as_f64().unwrap() < 0.7);
    assert_eq!(e.apply(key)?["status"], "rejected");
    e.review("proposals", key, "approved")?;
    let nox = Engine::new(json!({"workspace": dir.path(), "runtime_mode": "nox_adapter"}))?;
    assert!(nox.review("proposals", key, "approved").is_err());
    assert_eq!(nox.apply(key)?["status"], "rejected");
    assert_eq!(e.apply(key)?["status"], "dry_run");
    Ok(())
}
#[test]
fn verifies_conflict_behavior_and_disabled_judges() -> Result<()> {
    let d = tempfile::tempdir()?;
    let e = Engine::new(json!({
        "workspace": d.path(),
        "evaluation": {"enable_evidence_checker":false,"judges":[{"name":"disabled","enabled":false}]}
    }))?;
    for (change, verdict) in [
        (json!({"conflicts_with":["x"]}), "conflict_review"),
        (
            json!({"evaluation_observations": [{"passed":false}]}),
            "reject",
        ),
        (
            json!({"evaluation_observations":[{"passed":true}]}),
            "pending_review",
        ),
    ] {
        let p = e.put(
            "proposals",
            json!({
                "title": "review",
                "rationale": "test reason",
                "proposal_type": "update_claim",
                "target_type": "claim",
                "proposed_change": change
            }),
        )?;
        let r = e.evaluate(p["id"].as_str().unwrap())?;
        assert_eq!(r["decision"]["decision"], verdict);
        assert_eq!(r["aggregate"]["evaluator_count"], 3)
    }
    Ok(())
}
#[test]
fn graph_records_traces_and_versions_round_trip() -> Result<()> {
    let d = tempfile::tempdir()?;
    let e = Engine::open(d.path())?;
    let src = e.put(
        "sources",
        json!({"title": "Source A", "source_type": "memo"}),
    )?;
    let ev = e.put(
        "evidence_nodes",
        json!({"source_id":src["id"],"quote":"A requires C."}),
    )?;
    let claim = e.put(
        "claim_nodes",
        json!({"subject": "A", "predicate": "requires", "object": "C", "evidence_ids": [ev["id"]]}),
    )?;
    let entity = e.put(
        "entity_nodes",
        json!({"entity_type":"concept","canonical_name":"A"}),
    )?;
    e.put(
        "relation_edges",
        json!({"subject_id": entity["id"], "predicate": "supports", "object_id": claim["id"]}),
    )?;
    for i in 1..=2 {
        e.evolution(json!({
            "target_type": "claim",
            "target_id": claim["id"],
            "operation": "update",
            "after": {"version":i},
            "reason": "Correction"
        }))?;
    }
    let e = Engine::open(d.path())?;
    assert_eq!(e.list("relation_edges")?[0]["object_id"], claim["id"]);
    let versions = e.list("knowledge_versions")?;
    assert_eq!(versions[0]["status"], "superseded");
    assert_eq!(versions[1]["version"], 2);
    e.save_trace(json!({
        "question": "What changed?",
        "final_answer": "A",
        "reasoning_steps": [{"order":1,"description":"Read source"}],
        "reusable": true
    }))?;
    assert_eq!(e.list("patterns")?[0]["examples"], json!(["Read source"]));
    assert!(e.put("signals", json!({"signal_type": "invalid"})).is_err());
    Ok(())
}
#[test]
fn monitoring_mape_and_knowledge_loop() -> Result<()> {
    let d = tempfile::tempdir()?;
    let e = Engine::open(d.path())?;
    let root = d.path().to_str().unwrap();
    for key in [
        "conflict",
        "schema",
        "timeline",
        "source",
        ".env",
        ".env.production",
    ] {
        fs::write(d.path().join(key), "data")?
    }
    assert_eq!(e.monitor(root, true)?.as_array().unwrap().len(), 4);
    assert!(e.list("monitor_snapshots")?.is_empty());
    let signals = e.monitor(root, false)?;
    assert_eq!(e.monitor(root, false)?, json!([]));
    let cycle = e.mape(&signals, true)?;
    assert_eq!(cycle["evaluation_ids"].as_array().unwrap().len(), 21);
    assert_eq!(e.list("mape_executions")?[0]["status"], "completed");
    assert_eq!(e.list("workflow_runs")?.len(), 4);
    fs::write(d.path().join("source"), "changed")?;
    fs::remove_file(d.path().join("schema"))?;
    let changes = e.monitor(root, true)?;
    assert_eq!(changes[0]["event_type"], "modified");
    assert_eq!(changes[1]["event_type"], "deleted");
    Ok(())
}
#[test]
fn agent_and_skill_cycles_link_their_outputs() -> Result<()> {
    let d = tempfile::tempdir()?;
    let e = Engine::open(d.path())?;
    let x = json!({
        "utterance": "Look up permit history",
        "failures": [{"missing_source":true},{"missing_source":true}]
    });
    let r = e.agent_loop(&x)?;
    assert_eq!(r["status"], "pending_review");
    assert_eq!(
        e.list("conversation_intents")?[0]["intent_type"],
        "permit_history_lookup"
    );
    assert_eq!(
        e.list("failure_clusters")?[0]["failure_ids"],
        r["failure_ids"]
    );
    let p = e.review(
        "improvement_proposals",
        r["improvement_proposal_ids"][0].as_str().unwrap(),
        "approved",
    )?;
    assert_eq!(p["improvement_type"], "add_source_ingestion");
    let r = e.skill_loop(&x)?;
    let w = e.get("workflow_runs", r["workflow_run_id"].as_str().unwrap())?;
    assert_eq!(w["steps"][1]["skill_id"], "event_sourcing_timeline");
    Ok(())
}
#[test]
fn stale_or_outside_memory_writes_fail() -> Result<()> {
    let d = tempfile::tempdir()?;
    let e = Engine::open(d.path())?;
    let x = json!({"scope": "project", "subject_id": "p", "proposed_content": "Permit review today 通过"});
    let v = e.draft(&x)?;
    let old = e.draft(&x)?;
    e.review_draft(v["id"].as_str().unwrap(), true)?;
    assert!(
        e.review_draft(old["id"].as_str().unwrap(), true)
            .unwrap_err()
            .to_string()
            .contains("hash conflict")
    );
    assert!(
        !e.memory("project", Some("p"))?["content"]
            .as_str()
            .unwrap()
            .contains("today")
    );
    assert_eq!(
        e.search("project:other permit_history")?["matches"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert!(e.draft(&json!({"target_path": "../escape.md"})).is_err());
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(d.path(), e.root.join("memory/escape"))?;
        assert!(e.draft(&json!({"target_path": "escape/file.md"})).is_err())
    }
    Ok(())
}
#[test]
fn scheduler_requires_review_and_respects_leases() -> Result<()> {
    let d = tempfile::tempdir()?;
    let e = Engine::open(d.path())?;
    let y = e.schedule(
        "run",
        json!([{"id":"1","kg":{"payload":{"used_claim_count":0}}}]),
        1,
    )?;
    let status = e.schedule("status", V::Null, 0)?;
    assert_eq!(status["last_dream_run_id"], y["run"]["id"]);
    assert_eq!(status["locks"], json!([]));
    assert_eq!(e.memory("org", None)?["content"], "");
    let key = y["proposals"][0]["id"].as_str().unwrap();
    let path = e.root.join("locks/memory-org-MEMORY-md.lock");
    fs::write(&path, r#"{"expires_at":"2999-01-01T00:00:00Z"}"#)?;
    assert!(e.review_dream(key, true, None).is_err());
    fs::remove_file(path)?;
    e.review_dream(key, true, Some("checked"))?;
    assert!(
        e.memory("org", None)?["content"]
            .as_str()
            .unwrap()
            .contains("Dream Insight")
    );
    Ok(())
}
#[test]
fn validates_structured_artifacts_before_saving() -> Result<()> {
    let d = tempfile::tempdir()?;
    let e = Engine::open(d.path())?;
    let mut x = json!({
        "demo_output": {"record_id":"abc"},
        "output_json_schema": {"type":"object","required":["record_id"]}
    });
    assert_eq!(
        e.action("structured_generation", &x)?["status"],
        "completed"
    );
    x["demo_output"] = json!({});
    assert_eq!(e.action("structured_generation", &x)?["status"], "failed");
    assert_eq!(e.list("action_artifacts")?.len(), 1);
    Ok(())
}
#[test]
#[ignore = "requires an installed Rust llm-kg or the sibling release build"]
fn applies_only_approved_changes_to_native_kg() -> Result<()> {
    let d = tempfile::tempdir()?;
    let kg = d.path().join("kg");
    let store = kg.join("graph_store");
    fs::create_dir_all(&store)?;
    let claims = store.join("claims.jsonl");
    fs::write(
        &claims,
        r#"{"id":"claim_1","text":"A requires B","confidence":0.9,"evidence_ids":["ev_1"]}"#,
    )?;
    fs::write(
        store.join("evidence.jsonl"),
        r#"{"id":"ev_1","source_id":"doc_1","quote":"A requires C.","confidence":0.9}"#,
    )?;
    let project = Path::new(env!("CARGO_MANIFEST_DIR")).join("../LLM-KG");
    let e = Engine::new(json!({
        "workspace": d.path(),
        "kg": {"workspace":kg,"project_path":project,"enable_direct_adapter":true}
    }))?;
    let f = e.feedback(correction())?;
    let key = f["proposal"]["id"].as_str().unwrap();
    assert_eq!(e.apply(key)?["status"], "rejected");
    e.review("proposals", key, "approved")?;
    assert_eq!(e.apply(key)?["status"], "applied");
    assert!(fs::read_to_string(claims)?.contains("A requires C"));
    assert_eq!(
        e.kg_object("claim", "claim_1")?["verification"]["target_id"],
        "claim_1"
    );
    Ok(())
}

#[test]
fn reusable_patterns_and_custom_actions() -> Result<()> {
    let d = tempfile::tempdir()?;
    let e = Engine::open(d.path())?;
    let trace = e.save_trace(json!({"question":"Q","final_answer":"A"}))?;
    e.mark_trace_reusable(trace["id"].as_str().unwrap())?;
    let pattern = e.list("patterns")?.pop().unwrap();
    let key = pattern["id"].as_str().unwrap();
    e.review("patterns", key, "approved")?;
    e.review("patterns", key, "retired")?;
    assert_eq!(e.get("patterns", key)?["status"], "retired");
    let p = e.put(
        "schema_suggestions",
        json!({"suggestion_type":"add","element_name":"field","rationale":"new source"}),
    )?;
    e.review("schema_suggestions", p["id"].as_str().unwrap(), "approved")?;
    e.put(
        "skills",
        json!({"id":"extract","name":"Extract","description":"read sources"}),
    )?;
    e.put("action_definitions",json!({"action_type":"custom","name":"Custom","description":"assemble evidence","required_skills":["extract"]}))?;
    let r = e.action("custom", &json!({"evidence_ids":["ev"]}))?;
    let w = e.get("workflow_runs", r["workflow_run_id"].as_str().unwrap())?;
    assert_eq!(e.workflow_proposal(&w)?["evidence_ids"], json!(["ev"]));
    Ok(())
}
#[test]
fn judge_unavailable_and_generation_required_fail_safely() -> Result<()> {
    let d = tempfile::tempdir()?;
    let e = Engine::new(
        json!({"workspace":d.path(),"evaluation":{"judges":[{"name":"test","provider":"openai","api_key_env":"KEE_TEST_NO_KEY_45AD874D"}]},"generation_llm":{"require_llm":true}}),
    )?;
    let result = e.feedback(correction())?;
    let report = e.evaluate(result["proposal"]["id"].as_str().unwrap())?;
    let last = report["results"].as_array().unwrap().last().unwrap();
    assert_eq!(last["decision"], "review");
    assert!(last["concerns"].to_string().contains("missing API key"));
    assert!(
        e.generate(&json!({"output_json_schema":{"type":"object"},"demo_output":{}}))
            .is_err()
    );
    Ok(())
}

#[test]
fn repair_experiment_is_advisory_and_bounded() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let e = Engine::open(dir.path())?;
    let waste = e.failure(&json!({
        "failure_type":"repair_stalled", "observation":"redundant_retry",
        "policy":{"max_iterations":4,"replan_after_stalls":2}
    }))?;
    let proposal = e.improve(waste["id"].as_str().unwrap())?;
    assert_eq!(proposal["status"], "pending_review");
    assert_eq!(
        proposal["actions"][0]["payload"]["candidate_patch"],
        json!({"max_iterations":3,"replan_after_stalls":2})
    );
    for (kind, after, eligible) in [
        ("repair_stalled", 2, true),
        ("repair_stalled", 1, false),
        ("repair_stalled", 3, false),
        ("workflow_step_error", 2, false),
    ] {
        let f=e.failure(&json!({"failure_type":kind,"target_type":"workflow","target_id":"example/repair#7","workflow_run_id":"ctoloop-run-1","policy":{"max_iterations":3,"replan_after_stalls":after}}))?;
        let p = e.improve(f["id"].as_str().unwrap())?;
        assert_eq!(p["status"], "pending_review");
        let patch = &p["actions"][0]["payload"]["candidate_patch"];
        assert_eq!(patch.is_object(), eligible);
        if eligible {
            assert_eq!(*patch, json!({"max_iterations":3,"replan_after_stalls":1}));
        }
    }
    Ok(())
}
