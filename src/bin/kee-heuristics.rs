//! Local proposal registry. Never grants production authority or applies memory.
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::Path,
};

fn hash(v: &Value) -> String {
    format!("{:x}", Sha256::digest(v.to_string()))
}

fn update(root: &Path, req: Value) -> Result<Value> {
    let id = req["id"].as_str().context("missing id")?;
    ensure!(
        (1..=100).contains(&id.len())
            && id
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b'_'),
        "invalid id"
    );
    let dir = root.join(id);
    fs::create_dir_all(&dir)?;
    let lock = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join("registry.lock"))?;
    lock.lock()?;
    let mut history = vec![];
    let mut parent = Value::Null;
    for version in 1.. {
        let file = dir.join(format!("{version}.json"));
        if !file.try_exists()? {
            break;
        }
        let mut entry: Value = serde_json::from_slice(&fs::read(file)?)?;
        let digest = entry
            .as_object_mut()
            .context("invalid record")?
            .remove("digest")
            .context("missing digest")?;
        ensure!(
            entry["parent"] == parent
                && entry["version"] == version
                && entry["request"]["id"] == id
                && hash(&entry) == digest,
            "registry integrity failure"
        );
        entry["digest"] = digest.clone();
        parent = digest;
        history.push(entry);
    }
    if req["op"] == "history" {
        return Ok(json!(history));
    }
    let key = req["key"].as_str().context("missing idempotency key")?;
    ensure!(!key.trim().is_empty(), "empty key");
    if let Some(old) = history.iter().find(|v| v["request"]["key"] == key) {
        ensure!(old["request"] == req, "idempotency conflict");
        return Ok(old.clone());
    }
    ensure!(req.get("parent") == Some(&parent), "stale parent");
    let previous = history.last().and_then(|e| e["status"].as_str());
    let status = match req["op"].as_str() {
        Some("propose") => {
            ensure!(
                req["rule"].is_object()
                    && req["rule"]["domain"].is_string()
                    && req["rule"]["strategy"].is_object(),
                "invalid proposal"
            );
            "experimental"
        }
        Some("evaluate") if previous == Some("experimental") => {
            ensure!(req["metrics"].is_object(), "missing evaluation");
            "evaluated"
        }
        Some("withdraw") if matches!(previous, Some("experimental" | "evaluated")) => "withdrawn",
        _ => anyhow::bail!("unsupported transition"),
    };
    let source = req["reference"]
        .as_str()
        .context("missing evidence digest")?;
    ensure!(
        source.len() == 64 && source.bytes().all(|b| b.is_ascii_hexdigit()),
        "bad evidence digest"
    );
    let version = history.len() + 1;
    let mut entry = json!({"schema":"kee-heuristic/v1","version":version,"request":req,
        "parent":parent,"status":status,"promotion_eligible":false});
    entry["digest"] = json!(hash(&entry));
    let mut tmp = tempfile::NamedTempFile::new_in(&dir)?;
    writeln!(tmp, "{entry}")?;
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(dir.join(format!("{version}.json")))?;
    File::open(dir)?.sync_all()?;
    Ok(entry)
}

fn main() -> Result<()> {
    let req = serde_json::from_reader(io::stdin().lock())?;
    println!("{}", update(Path::new(".llm_kee/heuristics"), req)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lifecycle_and_integrity() -> Result<()> {
        let d = tempfile::tempdir()?;
        let mut req = json!({"id":"test","op":"propose","rule":{"domain":"test","strategy":{}},"key":"1","parent":null,"reference":"a".repeat(64)});
        let apply = |r: &Value| update(d.path(), r.clone());
        let a = apply(&req)?;
        assert_eq!(a, apply(&req)?);
        req["op"] = json!("evaluate");
        req["metrics"] = json!({"n":3});
        assert!(apply(&req).is_err());
        req["key"] = json!("2");
        assert!(apply(&req).is_err());
        req["parent"] = a["digest"].clone();
        let b = apply(&req)?;
        req["parent"] = b["digest"].clone();
        req["key"] = json!("3");
        req["op"] = json!("apply");
        assert!(apply(&req).is_err());
        req["op"] = json!("withdraw");
        assert_eq!(apply(&req)?["status"], "withdrawn");
        fs::write(d.path().join("test/2.json"), "{}")?;
        assert!(apply(&req).is_err());
        req["id"] = json!("../test");
        assert!(apply(&req).is_err());
        Ok(())
    }
}
