use super::*;
use clap::{Arg, ArgAction, ArgMatches, Command};
fn flag(k: &'static str) -> Arg {
    Arg::new(k).long(k).action(ArgAction::SetTrue)
}
fn option(k: &'static str) -> Arg {
    Arg::new(k).long(k)
}
fn review(c: Command) -> Command {
    c.arg(Arg::new("id").required(true))
        .arg(
            flag("approve")
                .required_unless_present("reject")
                .conflicts_with("reject"),
        )
        .arg(flag("reject"))
}
fn group(name: &'static str) -> Command {
    Command::new(name)
        .subcommand_required(true)
        .arg_required_else_help(true)
}
fn single(name: &'static str, key: &'static str) -> Command {
    Command::new(name).arg(Arg::new(key).required(true))
}
fn file(name: &'static str) -> Command {
    single(name, "json")
}
pub fn command() -> Command {
    let mut cmd = group("llm-kee")
        .version(env!("CARGO_PKG_VERSION"))
        .about("Knowledge evolution engine")
        .arg(flag("event-stream").requires("runtime-context"))
        .arg(option("runtime-context"))
        .arg(option("idempotency-key"))
        .subcommand(Command::new("stats"))
        .subcommand(file("feedback"))
        .subcommand(single("evaluate", "id"))
        .subcommand(single("apply", "id"))
        .subcommand(
            group("action")
                .subcommand(single("run", "action-type").arg(Arg::new("json").required(true)))
                .subcommand(Command::new("list-runs").arg(option("type")))
                .subcommand(Command::new("artifacts").arg(option("run-id")))
                .subcommand(single("show-artifact", "id")),
        )
        .subcommand(
            group("monitor").subcommands(["scan", "signals", "diff"].map(|x| single(x, "path"))),
        )
        .subcommand(group("workflow").subcommands([file("plan"), file("run")]))
        .subcommand(group("evolution").subcommands([single("history", "id"), file("create")]))
        .subcommand(
            group("mape").subcommands([
                single("show", "id"),
                Command::new("run")
                    .arg(Arg::new("json").required_unless_present("from-path"))
                    .arg(option("from-path").conflicts_with("json")),
            ]),
        )
        .subcommand(group("intents").subcommands([file("detect"), Command::new("list")]))
        .subcommand(group("failures").subcommands([file("record"), Command::new("list")]))
        .subcommand(
            group("improvements")
                .subcommands([single("propose", "id"), review(Command::new("review"))]),
        )
        .subcommand(
            group("loops").subcommands(
                ["knowledge", "skill", "agent"].map(|k| group(k).subcommand(file("run"))),
            ),
        )
        .subcommand(
            group("memory").subcommands([
                Command::new("list"),
                single("search", "query"),
                single("read", "scope").arg(Arg::new("subject")),
                file("draft"),
                file("distill")
                    .about("Propose an unverified diagnostic template without storing the hint"),
                single("apply", "id").arg(flag("approve").required(true)),
                single("reject", "id"),
            ]),
        )
        .subcommand(
            group("dream").subcommands([
                file("run"),
                single("diary", "id"),
                review(Command::new("review")).arg(option("notes")),
                group("scheduler").subcommands([
                    Command::new("status"),
                    Command::new("run")
                        .arg(flag("once").required(true))
                        .arg(Arg::new("json")),
                    Command::new("start")
                        .arg(option("interval-minutes").default_value("60"))
                        .arg(Arg::new("json")),
                ]),
            ]),
        );
    for t in ["skills", "actions"] {
        cmd = cmd.subcommand(group(t).subcommand(Command::new("list")))
    }
    cmd
}
pub fn run() -> Result<()> {
    let args = command().get_matches();
    let mut leaf = &args;
    let mut route = vec![];
    while let Some((k, v)) = leaf.subcommand() {
        route.push(k);
        leaf = v
    }
    let route = route.join(" ");
    if route == "memory distill" {
        ensure!(
            !args.get_flag("event-stream"),
            "distill is an offline operation"
        );
        let input = read(leaf.get_one::<String>("json").unwrap())?;
        let result = memory::distill(s(&input["hint"]))?;
        writeln!(
            std::io::stdout(),
            "{}",
            serde_json::to_string_pretty(&result)?
        )?;
        return Ok(());
    }
    let e = Engine::new(settings()?)?;
    if args.get_flag("event-stream") {
        let mut c = model(
            "RuntimeCommand",
            read(args.get_one::<String>("runtime-context").unwrap())?,
        )?;
        if let Some(k) = args.get_one::<String>("idempotency-key") {
            c["idempotency_key"] = json!(k)
        }
        runtime::stream(&e, &route, leaf, c)
    } else {
        writeln!(
            std::io::stdout(),
            "{}",
            serde_json::to_string_pretty(&dispatch(&e, &route, leaf, &V::Null)?)?
        )?;
        Ok(())
    }
}
pub(crate) fn dispatch(e: &Engine, route: &str, m: &ArgMatches, c: &V) -> Result<V> {
    let arg = |k: &str| {
        m.try_get_one::<String>(k)
            .ok()
            .flatten()
            .map(String::as_str)
    };
    let key = arg("id").unwrap_or_default();
    let file = || {
        arg("json")
            .map(read)
            .transpose()
            .map(|v| v.unwrap_or(json!({})))
    };
    let list = |t: &str| e.list(t).map(V::Array);
    let filter = |t: &str, k: &str, value: Option<&str>| -> Result<V> {
        Ok(V::Array(
            e.list(t)?
                .into_iter()
                .filter(|v| value.is_none_or(|val| v[k] == val))
                .collect(),
        ))
    };
    match route {
        "stats" => e.stats(),
        "skills list" => list("skills"),
        "actions list" => list("action_definitions"),
        "feedback" => e.feedback(file()?),
        "evaluate" => e.evaluate(key),
        "apply" => e.apply(key),
        "action run" => e.action(arg("action-type").unwrap(), &file()?),
        "action list-runs" => filter("action_runs", "action_type", arg("type")),
        "action artifacts" => filter("action_artifacts", "action_run_id", arg("run-id")),
        "action show-artifact" => e.get("action_artifacts", key),
        "workflow plan" => e.workflow(&file()?),
        "workflow run" => e.run_workflow(file()?),
        "monitor scan" | "monitor signals" | "monitor diff" => {
            e.monitor(arg("path").unwrap(), route == "monitor diff")
        }
        "evolution history" => filter("evolution_events", "target_id", Some(key)),
        "evolution create" => e.evolution(file()?),
        "mape show" => e.get("mape_cycles", key),
        "mape run" | "loops knowledge run" => {
            let mut input = if let Some(p) = arg("from-path") {
                e.monitor(p, false)?
            } else {
                file()?
            };
            if !c.is_null() {
                for x in input.as_array_mut().context("expected signals")? {
                    *x = model("LearningSignal", x.take())?;
                    x["payload"] = merge(
                        x["payload"].take(),
                        json!({
                            "nox_decision_id": c["decision_id"],
                            "nox_run_id": c["run_id"],
                            "nox_step_id": c["step_id"],
                            "input_hash": c["input_hash"],
                            "claw_reference_ids": a(&c["input"]["claw_reference_ids"]),
                            "kg_trace_id": c["input"]["kg_trace_id"]
                        }),
                    )
                }
            }
            e.mape(&input, route != "mape run")
        }
        "intents detect" => e.intent(&file()?, false),
        "intents list" => Ok(json!({
            "patterns": e.list("intent_patterns")?,
            "conversation_intents": e.list("conversation_intents")?,
            "task_intents": e.list("task_intents")?
        })),
        "failures record" => e.failure(&file()?),
        "failures list" => list("failure_records"),
        "improvements propose" => e.improve(key),
        "improvements review" => e.review(
            "improvement_proposals",
            key,
            if m.get_flag("approve") {
                "approved"
            } else {
                "rejected"
            },
        ),
        "loops agent run" => e.agent_loop(&file()?),
        "loops skill run" => e.skill_loop(&file()?),
        "memory list" => e.memories(),
        "memory search" => e.search(arg("query").unwrap()),
        "memory read" => e.memory(arg("scope").unwrap(), arg("subject")),
        "memory draft" => e.draft(&file()?),
        "memory apply" | "memory reject" => e.review_draft(key, route == "memory apply"),
        "dream run" => e.dream(&file()?),
        "dream review" => e.review_dream(key, m.get_flag("approve"), arg("notes")),
        "dream diary" => e
            .list("dream_diaries")?
            .into_iter()
            .find(|x| x["dream_run_id"] == key)
            .context("Dream diary not found"),
        r if r.starts_with("dream scheduler ") => e.schedule(
            &r[16..],
            file()?,
            arg("interval-minutes")
                .unwrap_or("60")
                .parse::<i32>()?
                .max(1) as u64,
        ),
        _ => bail!("unknown command {route}"),
    }
}
