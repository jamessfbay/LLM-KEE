//! Emit disposable pattern snapshots for NOX's offline CSP interop test.
use anyhow::{Context, Result, ensure};
use llm_kee::Engine;
use serde_json::{Value, json};

fn snapshots(report: &str, first: &str, second: &str) -> Result<Value> {
    let workspace = tempfile::tempdir()?;
    let engine = Engine::open(workspace.path())?;
    let pending = engine.put(
        "patterns",
        json!({
            "pattern_type":"verification_failure",
            "name":"Preserve legal buyer discrepancy",
            "description":first,
            "source_trace_ids":[report]
        }),
    )?;
    let id = pending["id"].as_str().context("missing pattern id")?;
    ensure!(pending["status"] != "approved", "unexpected initial status");
    let mut revision = engine.review("patterns", id, "approved")?;
    let approved = engine.get("patterns", id)?;
    revision["description"] = json!(second);
    revision["status"] = pending["status"].clone();
    engine.put("patterns", revision)?;
    let revised = engine.review("patterns", id, "approved")?;
    let retired = engine.review("patterns", id, "retired")?;
    Ok(json!([pending, approved, revised, retired]))
}

fn main() -> Result<()> {
    let [report, first, second]: [String; 3] = serde_json::from_reader(std::io::stdin().lock())?;
    println!("{}", snapshots(&report, &first, &second)?);
    Ok(())
}

#[test]
fn disposable_review_sequence() -> Result<()> {
    let rows = snapshots(&"a".repeat(64), "first", "second")?;
    assert_eq!(rows[0]["id"], rows[3]["id"]);
    assert_eq!(rows[1]["description"], "first");
    assert_eq!(rows[1]["status"], "approved");
    assert_eq!(rows[2]["description"], "second");
    assert_eq!(rows[2]["status"], "approved");
    assert_eq!(rows[3]["status"], "retired");
    Ok(())
}
