use llm_kee::experience::*;
use serde_json::{Value as V, json};
fn fixture() -> V {
    serde_json::from_str(include_str!("fixtures/experience.json")).unwrap()
}
#[test]
fn matches_reference_lifecycle() -> anyhow::Result<()> {
    let f = fixture();
    let h = &f["handoff"];
    let base = &f["snapshot"];
    assert_eq!(snapshot(base, &[])?, *base);
    let b = atomic_batch(h, base)?;
    assert_eq!(b, f["batch"]);
    let candidates = b["candidates"].as_array().unwrap();
    let d = dataset(f["dataset"]["cases"].as_array().unwrap())?;
    assert_eq!(d, f["dataset"]);
    let e = evaluate(&b["revisions"][0], candidates, &d, std::slice::from_ref(h))?;
    assert_eq!(e, f["evaluation"]);
    let p = curriculum(
        &e,
        candidates,
        "deep",
        "Retry target",
        base["snapshot_hash"].as_str().unwrap(),
        h["evidence_refs"].as_array().unwrap(),
        None,
    )?;
    assert_eq!(p, f["plan"]);
    let mut runs = begin(&p)?;
    assert_eq!(json!(runs), f["runs"]);
    for (i, r) in runs.iter_mut().enumerate() {
        *r = complete(r, &f["practice"][i])?
    }
    validate_batch(&p, &runs)?;
    let snap = reconcile(candidates, base)?;
    let frozen = freeze(&snap["snapshot"], &[e], &f["artifact"])?;
    assert_eq!(frozen, f["artifact"]);
    Ok(())
}
#[test]
fn rejects_modified_or_unbound_experience() {
    let mut f = fixture();
    assert!(complete(&f["runs"][0], &f["practice"][1]).is_err());
    assert!(validate_batch(&f["plan"], &[]).is_err());
    f["handoff"]["verdict"] = json!("fail");
    assert!(distill(&f["handoff"]).is_err());
    f["artifact"]["experiences"][0]["action"] = json!("modified");
    assert!(check("FrozenMemoryArtifact", &f["artifact"]).is_err());
}
#[test]
fn non_promotable_and_negative_transfer() -> anyhow::Result<()> {
    let f = fixture();
    let h = &f["practice"][0];
    let b = atomic_batch(h, &f["snapshot"])?;
    let c = b["candidates"].as_array().unwrap();
    let r = &b["revisions"][0];
    let mut case = f["dataset"]["cases"][0].clone();
    for (k, decision) in [
        ("supports_candidate", "accepted"),
        ("is_counterexample", "needs_experiment"),
        ("negative_transfer", "rejected"),
    ] {
        case[k] = json!(true);
        let e = evaluate(r, c, &dataset(&[case.clone()])?, std::slice::from_ref(h))?;
        assert_eq!(e["decision"], decision);
        assert_eq!(e["automatic_release_eligible"], false)
    }
    Ok(())
}

fn with_conclusion(h: &V, key: &str, claim: V) -> V {
    let mut item = h.clone();
    item["id"] = json!(key);
    item["conclusions"] = json!([claim.to_string()]);
    item.as_object_mut().unwrap().remove("handoff_hash");
    item["handoff_hash"] = json!(digest(&item));
    item
}
#[test]
fn broad_batch_orders_conflicts_and_skips_duplicates() -> anyhow::Result<()> {
    let f = fixture();
    let h = &f["handoff"];
    let mut claim = json!({"condition":"when A","action":"read B","expected_outcome":"C"});
    let first = with_conclusion(h, "a", claim.clone());
    let duplicate = with_conclusion(h, "b", claim.clone());
    claim["expected_outcome"] = json!("D");
    let conflict = with_conclusion(h, "c", claim);
    let result = broad(&[conflict, first, duplicate], &f["snapshot"])?;
    assert_eq!(result["candidates"][0]["counterexample_refs"], json!([]));
    let changes = &result["reconciliation"]["revisions"];
    assert_eq!(changes[0]["operation"], "add");
    assert_eq!(changes[1]["operation"], "no_change");
    assert_eq!(changes[2]["operation"], "qualify");
    assert_eq!(
        changes[2]["target_experience_id"],
        result["candidates"][0]["id"]
    );
    assert_eq!(
        changes[0]["proposed_snapshot_hash"],
        changes[2]["parent_memory_hash"]
    );
    let e = evaluate(&changes[1], &[], &f["dataset"], std::slice::from_ref(h))?;
    assert_eq!(e["automatic_release_eligible"], false);
    let mut newer = f["snapshot"].clone();
    newer["domain"] = json!("other");
    assert!(broad(std::slice::from_ref(h), &newer).is_err());
    Ok(())
}
#[test]
fn rejects_policy_changes_and_requires_independent_support() -> anyhow::Result<()> {
    let f = fixture();
    let h = &f["handoff"];
    let mut claim = json!({"condition":"A","action":"change policy","expected_outcome":"B"});
    assert!(distill(&with_conclusion(h, "a", claim.clone())).is_err());
    claim["action"] = json!("read input");
    claim["causal_status"] = json!("mechanism_hypothesis");
    assert!(distill(&with_conclusion(h, "a", claim.clone())).is_err());
    claim["mechanism_hypothesis"] = json!("A makes B possible");
    let source = with_conclusion(h, "a", claim);
    let b = atomic_batch(&source, &f["snapshot"])?;
    let cs = b["candidates"].as_array().unwrap();
    let eval = evaluate(&b["revisions"][0], cs, &f["dataset"], &[source])?;
    assert_eq!(eval["decision"], "needs_experiment");
    assert_eq!(eval["unsupported_causal_claims"], 1);
    let p = curriculum(
        &eval,
        cs,
        "broad",
        "Verify",
        h["parent_memory_hash"].as_str().unwrap(),
        &[json!("fixture")],
        None,
    )?;
    assert_eq!(p["budget"]["max_reasoning_calls"], 4);
    assert_eq!(p["practice_tasks"].as_array().unwrap().len(), 2);
    assert!(
        p["hypotheses"][0]
            .as_str()
            .unwrap()
            .contains("A makes B possible")
    );
    Ok(())
}
#[test]
fn canonical_numbers_and_key_order_match_nox() {
    assert_eq!(
        digest(&json!({"z":1.0,"a":-0.0})),
        digest(&json!({"a":0,"z":1}))
    );
    assert_eq!(
        digest(&json!({"\u{e000}":1e-8,"😀":1e-6})),
        include_str!("fixtures/canonical.sha256").trim()
    );
}
