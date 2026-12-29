//! Native KEE engine. All persisted and wire objects follow the bundled JSON contracts.
use anyhow::{Context, Result, bail, ensure};
use chrono::Utc;
use serde_json::{Value as V, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex},
};
mod actions;
pub use actions::classify;
pub mod cli;
pub mod experience;
mod generation;
mod learning;
mod loops;
mod mape;
mod memory;
pub mod rpc;
pub mod runtime;
pub mod workers;

static RECORDS: LazyLock<V> =
    LazyLock::new(|| serde_json::from_str(include_str!("../config/records.json")).unwrap());
static CONTRACTS: LazyLock<V> =
    LazyLock::new(|| serde_json::from_str(include_str!("../config/contracts.json")).unwrap());
static VALIDATORS: LazyLock<Mutex<HashMap<String, Arc<jsonschema::Validator>>>> =
    LazyLock::new(Default::default);
fn now() -> String {
    Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Micros, true)
}
fn id(prefix: &str) -> String {
    format!("{prefix}_{}", uuid::Uuid::new_v4().simple())
}
fn hash(b: impl AsRef<[u8]>) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn s(v: &V) -> &str {
    v.as_str().unwrap_or_default()
}
fn a(v: &V) -> &[V] {
    v.as_array().map(Vec::as_slice).unwrap_or_default()
}
fn n(v: &V) -> f64 {
    v.as_f64().unwrap_or_default()
}
fn yes(v: &V) -> bool {
    match v {
        V::Null => false,
        V::Bool(b) => *b,
        V::Number(_) => n(v) != 0.,
        V::String(t) => !t.is_empty(),
        V::Array(x) => !x.is_empty(),
        V::Object(o) => !o.is_empty(),
    }
}
fn pick<'a>(v: &'a V, keys: &[&str]) -> &'a str {
    keys.iter()
        .find_map(|k| v[*k].as_str().filter(|x| !x.is_empty()))
        .unwrap_or_default()
}
fn or<'a>(v: &'a V, d: &'a str) -> &'a str {
    v.as_str().filter(|t| !t.is_empty()).unwrap_or(d)
}
fn ids(v: &[V]) -> Vec<V> {
    v.iter().map(|x| x["id"].clone()).collect()
}
fn select(v: &V, keys: &[&str]) -> V {
    V::Object(
        keys.iter()
            .map(|k| (k.to_string(), v[*k].clone()))
            .collect(),
    )
}
fn merge(mut v: V, extra: V) -> V {
    if let (Some(o), V::Object(e)) = (v.as_object_mut(), extra) {
        o.extend(e)
    }
    v
}
fn defaults(kind: &str, mut v: V) -> Result<V> {
    let o = v.as_object_mut().context("expected object")?;
    for (k, val) in RECORDS["defaults"][kind]
        .as_object()
        .context("unknown model")?
    {
        o.entry(k.clone()).or_insert_with(|| match s(val) {
            "$now" => json!(now()),
            t if t.starts_with("$id:") => json!(id(&t[4..])),
            _ => val.clone(),
        });
    }
    Ok(v)
}
pub fn validate(kind: &str, v: &V) -> Result<()> {
    let validator = {
        let mut cache = VALIDATORS.lock().unwrap();
        if !cache.contains_key(kind) {
            ensure!(
                CONTRACTS["$defs"].get(kind).is_some(),
                "unknown contract {kind}"
            );
            let mut schema = CONTRACTS.clone();
            schema["$ref"] = json!(format!("#/$defs/{kind}"));
            cache.insert(
                kind.into(),
                Arc::new(
                    jsonschema::validator_for(&schema)
                        .map_err(|e| anyhow::anyhow!(e.to_string()))?,
                ),
            );
        }
        cache[kind].clone()
    };
    if let Err(e) = validator.validate(v) {
        bail!("{kind} {}: {e}", e.instance_path())
    }
    Ok(())
}
pub fn model(kind: &str, v: V) -> Result<V> {
    let mut v = defaults(kind, v)?;
    let nested = match kind {
        "ReasoningTrace" | "ReasoningTraceCreate" => Some(("reasoning_steps", "ReasoningStep")),
        "WorkflowRun" => Some(("steps", "WorkflowStep")),
        "EvaluationRecord" | "ValidationResult" => Some(("metrics", "MetricResult")),
        "ImprovementProposal" => Some(("actions", "ImprovementAction")),
        _ => None,
    };
    if let Some((field, inner)) = nested
        && let Some(items) = v[field].as_array_mut()
    {
        for item in items {
            *item = defaults(inner, item.take())?;
        }
    }
    validate(kind, &v)?;
    Ok(v)
}
fn read(path: impl AsRef<Path>) -> Result<V> {
    let p = path.as_ref();
    Ok(serde_json::from_slice(
        &fs::read(p).with_context(|| p.display().to_string())?,
    )?)
}
fn atomic(path: &Path, data: impl AsRef<[u8]>) -> Result<()> {
    let dir = path.parent().context("missing parent")?;
    fs::create_dir_all(dir)?;
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(data.as_ref())?;
    temp.as_file().sync_all()?;
    temp.persist(path)?;
    Ok(())
}
fn write(path: &Path, v: &V) -> Result<()> {
    atomic(path, serde_json::to_vec_pretty(v)?)
}
fn lock(path: &Path, wait: bool) -> Result<fs::File> {
    let f = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    if wait {
        f.lock()?
    } else {
        f.try_lock().context("operation already running")?
    }
    Ok(f)
}
fn expand(x: &str) -> PathBuf {
    if let Some(t) = x.strip_prefix("~/") {
        PathBuf::from(env::var("HOME").unwrap_or_default()).join(t)
    } else {
        x.into()
    }
}
fn config(mut c: V) -> Result<V> {
    if c.get("workspace").is_none() && c["storage"]["workspace"].is_string() {
        c["workspace"] = c["storage"]["workspace"].clone()
    }
    let base = defaults("Settings", json!({}))?;
    for (k, v) in base.as_object().unwrap() {
        if let Some(x) = c.get_mut(k)
            && v.is_object()
        {
            ensure!(x.is_object(), "bad config {k}");
            *x = merge(v.clone(), x.take())
        }
    }
    let mut c = defaults("Settings", c)?;
    if let Some(j) = c["evaluation"]["judges"].as_array_mut() {
        for x in j {
            *x = model("JudgeConfig", x.take())?
        }
    }
    validate("Settings", &c)?;
    Ok(c)
}
pub fn settings() -> Result<V> {
    let ws = env::var("LLM_KEE_WORKSPACE").ok();
    let p = env::var("LLM_KEE_CONFIG")
        .map(|p| expand(&p))
        .unwrap_or_else(|_| expand(ws.as_deref().unwrap_or(".")).join("llm_kee.toml"));
    let mut c = if p.exists() {
        serde_json::to_value(toml::from_str::<toml::Value>(&fs::read_to_string(p)?)?)?
    } else {
        json!({})
    };
    if let Some(w) = ws {
        c["workspace"] = json!(w)
    }
    if let Ok(m) = env::var("LLM_KEE_RUNTIME_MODE") {
        c["runtime_mode"] = json!(m)
    }
    for (key, section, field) in [
        ("LLM_KG_WORKSPACE", "kg", "workspace"),
        ("LLM_KG_PROJECT_PATH", "kg", "project_path"),
        ("LLM_KEE_GENERATION_PROVIDER", "generation_llm", "provider"),
        ("LLM_KEE_GENERATION_MODEL", "generation_llm", "model"),
        ("LLM_KEE_REQUIRE_LLM", "generation_llm", "require_llm"),
        (
            "LLM_KEE_KG_ENABLE_DIRECT_ADAPTER",
            "kg",
            "enable_direct_adapter",
        ),
    ] {
        if let Ok(x) = env::var(key) {
            c[section][field] = if matches!(field, "require_llm" | "enable_direct_adapter") {
                json!(matches!(
                    x.to_lowercase().as_str(),
                    "true" | "1" | "yes" | "on"
                ))
            } else {
                json!(x)
            }
        }
    }
    config(c)
}
pub struct Engine {
    pub root: PathBuf,
    pub config: V,
    gateway: Option<V>,
}
impl Engine {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::new(json!({"workspace":path.as_ref()}))
    }
    pub fn new(cfg: V) -> Result<Self> {
        let config = config(cfg)?;
        let root = expand(s(&config["workspace"])).join(".llm_kee");
        fs::create_dir_all(&root)?;
        let e = Self {
            root: root.canonicalize()?,
            config,
            gateway: None,
        };
        let reg: V = serde_json::from_str(include_str!("../config/registry.json"))?;
        for (table, k) in [
            ("skills", "skills"),
            ("action_definitions", "actions"),
            ("intent_patterns", "intent"),
        ] {
            if e.config[k]["register_defaults"] == true {
                let existing = e.list(table)?;
                for item in a(&reg[table]) {
                    if !existing.iter().any(|x| x["id"] == item["id"]) {
                        e.put(table, item.clone())?;
                    }
                }
            }
        }
        Ok(e)
    }
    fn table(&self, t: &str) -> Result<(&'static str, PathBuf)> {
        Ok((
            RECORDS["tables"][t].as_str().context("unknown table")?,
            self.root.join(format!("{t}.json")),
        ))
    }
    pub fn list(&self, t: &str) -> Result<Vec<V>> {
        let (kind, p) = self.table(t)?;
        if !p.exists() || p.metadata()?.len() == 0 {
            return Ok(vec![]);
        }
        let rows: Vec<V> =
            serde_json::from_slice(&fs::read(p)?).with_context(|| format!("invalid {t} store"))?;
        rows.into_iter().map(|row| model(kind, row)).collect()
    }
    pub fn get(&self, t: &str, key: &str) -> Result<V> {
        self.list(t)?
            .into_iter()
            .find(|x| x["id"] == key)
            .with_context(|| format!("{t} not found: {key}"))
    }
    pub fn put(&self, t: &str, v: V) -> Result<V> {
        let (kind, p) = self.table(t)?;
        let record = model(kind, v)?;
        let _guard = lock(&p.with_extension("lock"), true)?;
        let mut items = self.list(t)?;
        if let Some(row) = items.iter_mut().find(|x| x["id"] == record["id"]) {
            *row = record.clone()
        } else {
            items.push(record.clone())
        }
        write(&p, &V::Array(items))?;
        Ok(record)
    }
    pub fn stats(&self) -> Result<V> {
        let mut out = json!({});
        for t in [
            "feedback",
            "traces",
            "proposals",
            "evaluations",
            "patterns",
            "schema_suggestions",
            "skills",
            "action_definitions",
            "workflow_runs",
            "evolution_events",
            "mape_cycles",
            "intent_patterns",
            "conversation_intents",
            "task_intents",
            "failure_records",
            "improvement_proposals",
            "knowledge_evolution_cycles",
            "skill_selection_cycles",
            "agent_improvement_cycles",
            "memory_files",
            "memory_drafts",
            "dream_runs",
            "dream_proposals",
            "dream_diaries",
        ] {
            let name = if t == "action_definitions" {
                "actions"
            } else {
                t
            };
            out[name] = json!(self.list(t)?.len());
        }
        Ok(out)
    }
}
