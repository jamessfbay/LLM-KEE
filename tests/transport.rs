use anyhow::Result;
use axum::{
    Json, Router,
    body::Bytes,
    extract::State,
    http::{HeaderMap, Uri},
};
use llm_kee::{experience as ex, rpc, workers::verify_observation};
use serde_json::{Value as V, json};
use std::{
    fs,
    process::Command,
    sync::{Arc, Mutex},
};
fn request() -> V {
    json!({
        "protocol_version": "3.5",
        "protocol_schema_hash": rpc::SCHEMA,
        "engine": "llm-kee",
        "command": {"protocol_version":"3.5","command_id":"cmd","adapter_id":"kee","capability":"learner","operation":"propose","input":{"feedback":"qualify"},"input_hash":"d".repeat(64),"run_id":"run","idempotency_key":"one","fencing":{},"lease_token":3,"deadline":chrono::Utc::now().timestamp_millis()+60000}
    })
}
#[test]
fn rpc_replays_but_cannot_execute_or_rebind() -> Result<()> {
    let d = tempfile::tempdir()?;
    let mut r = request();
    let invoke = |x: &V| rpc::invoke(d.path(), x);
    let y = invoke(&r).unwrap();
    assert_eq!(y["replayed"], false);
    assert_eq!(y["reply"]["output"]["activation_allowed"], false);
    r["command"]["lease_token"] = json!(4);
    let z = invoke(&r).unwrap();
    assert_eq!(z["reply"]["lease_token"], 4);
    assert_eq!(z["replayed"], true);
    assert_eq!(z["reply"]["output"], y["reply"]["output"]);
    r["command"]["input_hash"] = json!("f".repeat(64));
    assert_eq!(invoke(&r).unwrap_err().0, 409);
    r["command"]["authorization_permit"] = json!({});
    assert_eq!(invoke(&r).unwrap_err().1, "authority_rejected");
    r["command"]["capability"] = json!("executor");
    assert_eq!(invoke(&r).unwrap_err().1, "unsupported_operation");
    Ok(())
}
#[test]
fn cli_stream_preserves_bindings_and_replays() -> Result<()> {
    let d = tempfile::tempdir()?;
    let ctx = d.path().join("command.json");
    let mut c: V = serde_json::from_str(include_str!("fixtures/runtime_command_v1.json"))?;
    fs::write(&ctx, c.to_string())?;
    let signals = d.path().join("minimal.json");
    fs::write(
        &signals,
        r#"[{"signal_type":"new_source","summary":"new report"}]"#,
    )?;
    let run = || {
        Command::new(env!("CARGO_BIN_EXE_llm-kee"))
            .env_clear()
            .env("LLM_KEE_WORKSPACE", d.path())
            .args(["--event-stream", "--runtime-context"])
            .arg(&ctx)
            .args(["mape", "run"])
            .arg(&signals)
            .output()
    };
    let first = run()?;
    assert!(first.status.success(), "{:?}", first);
    let lines = |b: Vec<u8>| {
        String::from_utf8(b)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str::<V>(l).unwrap())
            .collect::<Vec<_>>()
    };
    let events = lines(first.stdout);
    assert_eq!(events.len(), 8);
    assert_eq!(events[7]["status"], "succeeded");
    for (i, event) in events.iter().enumerate() {
        assert_eq!(event["sequence"], i + 1);
        assert!(event.get("error").is_none())
    }
    let replay = lines(run()?.stdout);
    assert_eq!(replay.len(), 1);
    assert_eq!(replay[0]["payload"]["replayed"], true);
    let e = llm_kee::Engine::open(d.path())?;
    assert_eq!(e.list("mape_cycles")?.len(), 1);
    assert_eq!(
        e.list("signals")?[0]["payload"]["nox_run_id"],
        "run_contract"
    );
    c["input_hash"] = json!("different");
    fs::write(&ctx, c.to_string())?;
    assert!(!run()?.status.success());
    Ok(())
}
#[test]
fn insufficient_mape_cannot_be_replayed_as_successful_knowledge() -> Result<()> {
    let d = tempfile::tempdir()?;
    let e = llm_kee::Engine::open(d.path())?;
    let mut action = e.get(
        "action_definitions",
        "detect_missing_or_conflicting_information",
    )?;
    action["enabled"] = json!(false);
    e.put("action_definitions", action)?;
    let ctx = d.path().join("command.json");
    let mut c: V = serde_json::from_str(include_str!("fixtures/runtime_command_v1.json"))?;
    c["idempotency_key"] = json!("knowledge-incomplete");
    c["operation"] = json!("learning.knowledge_loop");
    fs::write(&ctx, c.to_string())?;
    let signals = d.path().join("signals.json");
    fs::write(
        &signals,
        r#"[{"signal_type":"low_confidence_claim","summary":"Missing evidence"}]"#,
    )?;
    let run = || -> Result<V> {
        let out = Command::new(env!("CARGO_BIN_EXE_llm-kee"))
            .env_clear()
            .env("LLM_KEE_WORKSPACE", d.path())
            .args(["--event-stream", "--runtime-context"])
            .arg(&ctx)
            .args(["loops", "knowledge", "run"])
            .arg(&signals)
            .output()?;
        assert!(out.status.success(), "{out:?}");
        Ok(serde_json::from_str(
            String::from_utf8(out.stdout)?.lines().last().unwrap(),
        )?)
    };
    let first = run()?;
    assert_eq!(first["status"], "insufficient");
    assert_eq!(
        first["references"]["execution_status"],
        "completed_with_errors"
    );
    assert_eq!(
        e.list("knowledge_evolution_cycles")?[0]["status"],
        "completed_with_errors"
    );
    // Simulate a receipt from before nested execution state was propagated.
    let path = fs::read_dir(d.path().join(".llm_kee/operations"))?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .find(|path| path.extension().is_some_and(|ext| ext == "json"))
        .unwrap();
    let mut receipt: V = serde_json::from_slice(&fs::read(&path)?)?;
    receipt["status"] = json!("succeeded");
    receipt["output"]
        .as_object_mut()
        .unwrap()
        .remove("execution_status");
    fs::write(path, receipt.to_string())?;
    let replay = run()?;
    assert_eq!(replay["status"], "insufficient");
    assert_eq!(replay["payload"]["replayed"], true);
    assert_eq!(replay["references"], first["references"]);
    assert_eq!(e.list("mape_cycles")?.len(), 1);
    Ok(())
}
#[test]
fn replay_observation_must_match_its_assignment() {
    let x = json!({
        "release_id": "r",
        "run_id": "a",
        "phase": "shadow",
        "arm": "shadow_candidate",
        "shadow_artifact_id": "b",
        "shadow_artifact_hash": "h",
        "replay_fixture": {"fixture_hash":"f"}
    });
    let mut y = json!({
        "release_id": "r",
        "run_id": "a",
        "phase": "shadow",
        "arm": "shadow_candidate",
        "artifact_id": "b",
        "artifact_hash": "h",
        "replay_fixture_hash": "f"
    });
    verify_observation(&x, &y).unwrap();
    y["artifact_hash"] = json!("swapped");
    assert!(verify_observation(&x, &y).is_err());
}
#[derive(Default)]
struct Mock {
    events: Vec<V>,
    calls: usize,
    healthy: usize,
}
async fn handle(
    State(state): State<Arc<Mutex<Mock>>>,
    uri: Uri,
    h: HeaderMap,
    body: Bytes,
) -> Json<V> {
    let mut m = state.lock().unwrap();
    let f: V = serde_json::from_str(include_str!("fixtures/experience.json")).unwrap();
    let x: V = serde_json::from_slice(&body).unwrap_or_default();
    let path = uri.path().rsplit('/').next().unwrap();
    let auth = h["authorization"].to_str().unwrap();
    if path == "practice" {
        assert_eq!(auth, "Bearer sandbox");
        let mut handoff = f["practice"][0].clone();
        handoff["action_refs"] = json!([ex::practice_binding(
            &json!({"curriculum_id": x["plan"]["id"], "practice_task_id": x["task"]["id"]})
        )]);
        handoff["id"] = x["task"]["id"].clone();
        handoff.as_object_mut().unwrap().remove("handoff_hash");
        handoff["handoff_hash"] = json!(ex::digest(&handoff));
        return Json(json!({"handoff":handoff}));
    }
    if path == "completions" {
        assert_eq!(auth, format!("Bearer {}", "z".repeat(40)));
        m.calls += 1;
        assert!(x.get("temperature").is_none());
        if m.calls == 2 {
            assert!(
                x["messages"][1]["content"]
                    .as_str()
                    .unwrap()
                    .contains("previous_invalid_output")
            )
        }
        let result = if m.calls == 1 { "{}" } else { r#"{"ok":true}"# };
        return Json(json!({
            "choices": [{"message":{"content":result}}],
            "usage": {"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}
        }));
    }
    assert!(
        uri.query()
            .unwrap()
            .contains("tenant_id=tenant-a&domain=sec")
    );
    let learner = h["x-nox-actor"] == "kee:experience-worker-v1";
    assert_eq!(
        auth,
        if learner {
            "Bearer learner"
        } else {
            "Bearer evaluator"
        }
    );
    let event = |kind: &str, v: &V| json!({"event_type": kind, "subject_id": v["id"], "data": v});
    let response = match path {
        "pending" => json!({"items":[f["handoff"]]}),
        "active" => {
            json!({
                "artifact_hash": f["snapshot"]["snapshot_hash"],
                "artifact": {"id":"base","tenant_id":"tenant-a","domain":"sec","memory_binding":"sec-experience-v1","artifact_uri":"nox://memory/genesis"}
            })
        }
        "experience-batches" => {
            assert_eq!(x, f["batch"]);
            m.events.extend([
                event("experience.handoff_ready", &f["handoff"]),
                event("experience.distilled", &x["candidates"][0]),
                event("experience.reconciled", &x["revisions"][0]),
            ]);
            json!({})
        }
        "experience-events" => json!({"items": m.events, "next": null}),
        "kee-learner-heartbeat" | "kee-evaluator-heartbeat" => {
            if x["status"] == "healthy" {
                m.healthy += 1
            }
            json!({})
        }
        "practice-handoffs" => json!({}),
        _ => {
            let kind = match path {
                "experience-evaluations" => "experience.evaluated",
                "curriculum-plans" => "curriculum.planned",
                "practice-runs" => "practice.completed",
                "memory-artifacts" => "memory.candidate_created",
                _ => panic!("{path}"),
            };
            m.events.push(event(kind, &x));
            json!({})
        }
    };
    Json(response)
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn workers_and_bounded_gateway_use_separate_credentials() -> Result<()> {
    let state = Arc::new(Mutex::new(Mock::default()));
    let router = Router::new().fallback(handle).with_state(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let base = format!("http://{}", listener.local_addr()?);
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    for (i, expected) in [1, 4, 2, 0].iter().enumerate() {
        let bin = if i == 0 {
            env!("CARGO_BIN_EXE_llm-kee-worker")
        } else {
            env!("CARGO_BIN_EXE_llm-kee-evolution-worker")
        };
        let out = Command::new(bin)
            .arg("--once")
            .env_clear()
            .env("NOX_V3_INTERNAL_URL", &base)
            .env("NOX_KEE_TENANT_ID", "tenant-a")
            .env("NOX_KEE_DOMAIN", "sec")
            .env("NOX_KEE_MEMORY_BINDING", "sec-experience-v1")
            .env("NOX_LEARNER_TOKEN", "learner")
            .env("NOX_EXPERIENCE_EVALUATOR_TOKEN", "evaluator")
            .env("NOX_KEE_SCHEMA_HASH", "a".repeat(64))
            .env("NOX_KEE_PRACTICE_RUNNER_URL", &base)
            .env("NOX_KEE_PRACTICE_RUNNER_TOKEN", "sandbox")
            .output()?;
        assert!(out.status.success(), "{:?}", out);
        let y: V = serde_json::from_slice(&out.stdout)?;
        assert_eq!(y[if i == 0 { "completed" } else { "changed" }], *expected)
    }
    let d = tempfile::tempdir()?;
    let mut r = request();
    r["command"]["capability"] = json!("planner");
    r["command"]["operation"] = json!("plan");
    r["payload"] = json!({"output_json_schema": {"type":"object","required":["ok"]}});
    r["model_gateway"] = json!({"base_url": format!("{base}/v1"), "bearer_token": "z".repeat(40)});
    let mut cfg = json!({"workspace": d.path(), "generation_llm": {"model":"test"}});
    let response = tokio::task::spawn_blocking(move || rpc::invoke_configured(cfg.take(), &r))
        .await?
        .unwrap();
    assert_eq!(
        response["reply"]["output"]["generation"]["usage"]["total_tokens"],
        10
    );
    for path in walkdir::WalkDir::new(d.path()) {
        let path = path?;
        if path.file_type().is_file() {
            assert!(!fs::read_to_string(path.path())?.contains(&"z".repeat(40)))
        }
    }
    server.abort();
    let m = state.lock().unwrap();
    assert_eq!(m.calls, 2);
    assert_eq!(m.healthy, 4);
    let last = m.events.last().unwrap();
    assert_eq!(last["event_type"], "memory.candidate_created");
    assert_eq!(last["data"]["status"], "candidate");
    Ok(())
}
