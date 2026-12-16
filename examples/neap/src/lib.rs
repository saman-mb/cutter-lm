//! Translate validated cutter task-router outputs. No action is executed here.
use neap::ActionCall;
use serde_json::{Map, Value};

pub const CATALOG: &str = r#"
[[action]]
name = "create_item"
description = "Create a named task"
risk = "write"
fields = [{ name = "title", type = "string", required = true }]

[[action]]
name = "revise_item"
description = "Revise a named or selected task"
risk = "write"
fields = [{ name = "title", type = "string" }, { name = "target", type = "string" }]

[[action]]
name = "answer"
description = "Answer or ask for clarification"
fields = [{ name = "reply", type = "string", required = true }]

[[action]]
name = "refuse"
description = "Decline an unsupported request"
fields = [{ name = "reply", type = "string" }]
fallback = true

[fallback]
text = "I cannot carry out that request."
"#;

pub fn adapt(value: &Value) -> Result<ActionCall, &'static str> {
    let intent = value["intent"].as_str().ok_or("missing intent")?;
    let keys: &[&str] = match (value["act"].as_str(), intent) {
        (Some("command"), "create_item") => &["title"],
        (Some("command"), "revise_item") => &["title", "target"],
        (Some("question" | "chat"), "answer") | (Some("refusal"), "refuse") => &["reply"],
        _ => return Err("incompatible act and intent"),
    };
    let mut args = Map::new();
    for &key in keys {
        if let Some(field) = value.get(key) {
            let text = field.as_str().ok_or("expected string")?.trim();
            if !text.is_empty() {
                args.insert(key.into(), Value::from(text));
            }
        }
    }
    if args.is_empty() && intent != "refuse" {
        return Err("missing required action fields");
    }
    Ok(ActionCall {
        name: intent.into(),
        args: Value::Object(args),
    })
}
