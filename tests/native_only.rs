//! Regression coverage for the native package and offline execution boundary.
use serde_json::{Value, json};
use std::{
    io::Write,
    path::Path,
    process::{Command, Stdio},
};

#[test]
fn retired_package_stays_out_of_the_engine() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(!root.join("pyproject.toml").exists());
    assert!(!root.join("src/llm_kee").exists());
    for entry in walkdir::WalkDir::new(root.join("src")) {
        let entry = entry.unwrap();
        if entry.file_type().is_file() {
            assert_eq!(
                entry.path().extension().unwrap(),
                "rs",
                "{}",
                entry.path().display()
            );
        }
    }
}

#[test]
fn learns_without_python_or_a_shell() -> anyhow::Result<()> {
    let work = tempfile::tempdir()?;
    let mut child = Command::new(env!("CARGO_BIN_EXE_kee-search"))
        .current_dir(work.path())
        .env_clear()
        .env("PATH", work.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let row = json!({"context":{"a":"0","b":"1"},"rewards":[1,0]});
    let request = json!({"op":"optimize","history":vec![row;252],"parent":[0,1,2,3,4,5],
                      "rejected":[],"cached":true});
    child
        .stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(&request)?)?;
    let output = child.wait_with_output()?;
    assert!(output.status.success());
    let reply: Value = serde_json::from_slice(&output.stdout)?;
    assert_eq!(reply["production_authorized"], false);
    assert_eq!(reply["validation_cases"], 84);
    assert_eq!(reply["score"], 84);
    assert_eq!(std::fs::read_dir(work.path())?.count(), 0);
    Ok(())
}
