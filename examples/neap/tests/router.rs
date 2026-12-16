use cutter_neap::{adapt, CATALOG};
use serde_json::json;

#[test]
fn commands_are_explicit() {
    neap::compile(CATALOG).unwrap();
    for intent in ["create_item", "revise_item"] {
        let call = adapt(&json!({"act":"command","intent":intent,"title":"Walk","target":"today"}))
            .unwrap();
        assert_eq!(call.name, intent);
        assert_eq!(call.args["title"], "Walk");
        assert!(call.args.get("intent").is_none());
    }
}

#[test]
fn non_commands_cannot_write() {
    assert!(adapt(&json!({"act":"chat","intent":"create_item","title":"X"})).is_err());
    assert!(adapt(&json!({"act":"command","intent":"create_item"})).is_err());
    assert_eq!(
        adapt(&json!({"act":"refusal","intent":"refuse","reply":"No"}))
            .unwrap()
            .name,
        "refuse"
    );
    assert_eq!(
        adapt(&json!({"act":"question","intent":"answer","reply":"When?"}))
            .unwrap()
            .name,
        "answer"
    );
}
