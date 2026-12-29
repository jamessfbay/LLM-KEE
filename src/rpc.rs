//! NOX RPC v3.5. Credentials stay request-local and never enter operation receipts.
use super::*;
use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode},
    routing::{get, post},
};
use subtle::ConstantTimeEq;
pub const SCHEMA: &str = "8763bd987a97f020f05a220167c21052c23aae47677862a91778aedb2773f242";
type Error = (u16, &'static str);
fn invalid(_: anyhow::Error) -> Error {
    (400, "invalid_request")
}
pub fn invoke(workspace: &Path, x: &V) -> std::result::Result<V, Error> {
    let mut cfg = settings().map_err(invalid)?;
    cfg["workspace"] = json!(workspace);
    invoke_configured(cfg, x)
}
pub fn invoke_configured(cfg: V, x: &V) -> std::result::Result<V, Error> {
    let workspace = expand(
        cfg["workspace"]
            .as_str()
            .ok_or((400, "missing_workspace"))?,
    );
    validate("EngineRpcRequest", x).map_err(invalid)?;
    let c = &x["command"];
    let g = &x["model_gateway"];
    if x["protocol_schema_hash"] != SCHEMA {
        return Err((409, "schema_mismatch"));
    }
    if x["engine"] != "llm-kee" || !matches!(s(&c["adapter_id"]), "kee" | "llm-kee") {
        return Err((400, "engine_mismatch"));
    }
    let planner = match (s(&c["capability"]), s(&c["operation"])) {
        ("planner", "plan") => true,
        ("learner", "propose") => false,
        _ => return Err((400, "unsupported_operation")),
    };
    if !c["authorization_permit"].is_null() {
        return Err((400, "authority_rejected"));
    }
    if c["deadline"].as_i64().unwrap_or(0) <= Utc::now().timestamp_millis() {
        return Err((408, "deadline_expired"));
    }
    let h = s(&c["input_hash"]);
    if h.len() != 64
        || !h
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err((400, "invalid_input_hash"));
    }
    if planner {
        if g.is_null() {
            return Err((400, "gateway_required"));
        }
        let url = reqwest::Url::parse(s(&g["base_url"])).map_err(|_| (400, "invalid_gateway"))?;
        if !url
            .port()
            .is_some_and(|p| p != 0 && format!("http://127.0.0.1:{p}/v1") == s(&g["base_url"]))
            || s(&g["bearer_token"]).len() < 32
        {
            return Err((400, "invalid_gateway"));
        }
    } else if !g.is_null() {
        return Err((400, "gateway_rejected"));
    }
    let (_guard, path) = runtime::receipt(
        &workspace.join(".llm_kee"),
        "rpc_operations",
        s(&c["idempotency_key"]),
    )
    .map_err(|_| (409, "operation_in_progress"))?;
    let replayed = path.exists();
    let output = if replayed {
        let old = read(&path).map_err(invalid)?;
        if old["input_hash"] != h || old.get("capability").is_some_and(|v| v != &c["capability"]) {
            return Err((409, "idempotency_conflict"));
        }
        old["response"]["reply"]["output"].clone()
    } else {
        let mut e = Engine::new(merge(
            cfg,
            json!({"workspace": workspace, "runtime_mode": "nox_adapter"}),
        ))
        .map_err(invalid)?;
        let p = &x["payload"];
        if planner {
            if !p.is_object() {
                return Err((400, "payload_required"));
            }
            e.gateway = Some(g.clone());
            let r = e.action("structured_generation", p).map_err(invalid)?;
            if r["status"] != "completed" {
                return Err((502, "generation_failed"));
            }
            e.get("action_artifacts", s(&r["artifact_ids"][0]))
                .map_err(|_| (502, "artifact_missing"))?["content"]
                .clone()
        } else {
            let payload = if p.is_object() {
                p.clone()
            } else {
                json!({
                    "scope": "org",
                    "title": "NOX 3.5 feedback proposal",
                    "summary": c["input"].to_string(),
                    "rationale": "Offline evaluation and explicit activation are required",
                    "source_run": c["run_id"]
                })
            };
            json!({
                "status": "pending_evaluation",
                "proposal": e.draft(&payload).map_err(invalid)?,
                "activation_allowed": false
            })
        }
    };
    let response = json!({
        "protocol_version": "3.5",
        "protocol_schema_hash": SCHEMA,
        "engine": "llm-kee",
        "replayed": replayed,
        "reply": {"protocol_version":"3.5","command_id":c["command_id"],"input_hash":h,"lease_token":c["lease_token"],"output":output,"usage":null,"metadata":{"transport":"http","engine":"llm-kee"}}
    });
    validate("EngineRpcResponse", &response).map_err(invalid)?;
    if !replayed {
        write(
            &path,
            &json!({"input_hash": h, "capability": c["capability"], "response": response}),
        )
        .map_err(invalid)?
    }
    Ok(response)
}
#[derive(Clone)]
struct Server {
    workspace: PathBuf,
    auth: String,
}
type Reply = (StatusCode, Json<V>);
fn fail((status, code): Error) -> Reply {
    (
        StatusCode::from_u16(status).unwrap(),
        Json(json!({"error": {"code":code,"message":code.replace('_'," ")}})),
    )
}
fn authorized(s: &Server, h: &HeaderMap) -> bool {
    h.get("authorization")
        .is_some_and(|v| bool::from(v.as_bytes().ct_eq(s.auth.as_bytes())))
}
async fn health(State(state): State<Server>, h: HeaderMap) -> Reply {
    if !authorized(&state, &h) {
        return fail((401, "unauthorized"));
    }
    (
        StatusCode::OK,
        Json(json!({
            "status": "ready",
            "engine": "llm-kee",
            "action_authority": false,
            "protocol_schema_hash": SCHEMA,
            "supported_protocol_versions": ["3.5"]
        })),
    )
}
async fn handle(State(state): State<Server>, h: HeaderMap, data: Bytes) -> Reply {
    if !authorized(&state, &h) {
        return fail((401, "unauthorized"));
    }
    if data.is_empty() {
        return fail((413, "request_size"));
    }
    let Ok(x) = serde_json::from_slice(&data) else {
        return fail((400, "invalid_request"));
    };
    match tokio::task::spawn_blocking(move || invoke(&state.workspace, &x)).await {
        Ok(Ok(v)) => (StatusCode::OK, Json(v)),
        Ok(Err(err)) => fail(err),
        _ => fail((500, "engine_failed")),
    }
}
pub async fn serve(host: &str, port: u16, workspace: PathBuf, token: String) -> Result<()> {
    ensure!(
        host == "127.0.0.1" && token.len() >= 32,
        "RPC requires loopback and NOX_ENGINE_RPC_TOKEN with at least 32 characters"
    );
    let router = Router::new()
        .route("/healthz", get(health))
        .route("/v3.5/invoke", post(handle))
        .layer(DefaultBodyLimit::max(8_000_000))
        .with_state(Server {
            workspace,
            auth: format!("Bearer {token}"),
        });
    axum::serve(tokio::net::TcpListener::bind((host, port)).await?, router)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
