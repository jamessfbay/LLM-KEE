use clap::Parser;
#[derive(Parser)]
struct Args {
    #[arg(long, env = "NOX_ENGINE_RPC_HOST", default_value = "127.0.0.1")]
    host: String,
    #[arg(long, env = "NOX_ENGINE_RPC_PORT", default_value = "7403")]
    port: u16,
    #[arg(long, env = "LLM_KEE_WORKSPACE", default_value = ".")]
    workspace: std::path::PathBuf,
}
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let a = Args::parse();
    llm_kee::rpc::serve(
        &a.host,
        a.port,
        a.workspace,
        std::env::var("NOX_ENGINE_RPC_TOKEN")?,
    )
    .await
}
