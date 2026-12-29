use anyhow::Result;
use llm_kee::Engine;
use serde_json::json;

fn main() -> Result<()> {
    // A disposable workspace keeps the example separate from existing KEE records.
    let dir = tempfile::tempdir()?;
    let engine = Engine::open(dir.path())?;
    let result = engine.feedback(json!({
        "target_type": "claim",
        "target_id": "claim_123",
        "feedback_type": "correction",
        "old_value": {"text": "A requires B"},
        "new_value": {"text": "A requires C", "evidence_ids": ["ev_1"]},
        "comment": "The cited source names C."
    }))?;
    let key = result["proposal"]["id"]
        .as_str()
        .expect("validated proposal ID");
    let report = engine.evaluate(key)?;
    println!("{}", serde_json::to_string_pretty(&report["decision"])?);
    Ok(())
}
