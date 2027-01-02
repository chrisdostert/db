//! A function of the application's own, called in a query by its IRI.

use fluree_db_api::{FlureeBuilder, FormatterConfig};

const SHOUT: &str = "https://example.org/shout";

async fn ask(query: &str) -> Result<serde_json::Value, String> {
    let fluree = FlureeBuilder::memory().build_memory();
    let empty = fluree.create_ledger("x:main").await.unwrap();
    let data = "<urn:a> <urn:name> \"ann\" . <urn:b> <urn:name> \"bo\" ; <urn:age> 7 .";
    fluree.insert_turtle(empty, data).await.unwrap();
    let view = fluree.db("x:main").await.unwrap();
    let answer = fluree
        .query(&view, query)
        .await
        .map_err(|e| e.to_string())?;
    let config = FormatterConfig::sparql_json();
    Ok(answer.format_async_for_view(&view, &config).await.unwrap()["results"]["bindings"].clone())
}

#[tokio::test]
async fn a_registered_function_is_computed() {
    fluree_db_query::eval::register(SHOUT, |args| match args {
        [text, end] => Some(format!("{}{end}", text.to_uppercase())),
        _ => None,
    });
    let rows = ask(&format!(
        "SELECT ?said WHERE {{ ?s <urn:name> ?n BIND(<{SHOUT}>(?n, '!') AS ?said) }} ORDER BY ?said"
    ))
    .await
    .unwrap();
    let said: Vec<_> = rows
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["said"]["value"].as_str().unwrap())
        .collect();
    assert_eq!(said, ["ANN!", "BO!"]);
    let kept = ask(&format!(
        "SELECT ?s WHERE {{ ?s <urn:name> ?n FILTER(<{SHOUT}>(?n, '') = 'BO') }}"
    ))
    .await
    .unwrap();
    assert_eq!(kept.as_array().unwrap().len(), 1);
    // A number is no text: the call is unbound.
    let none = ask(&format!(
        "SELECT ?said WHERE {{ ?s <urn:age> ?n BIND(<{SHOUT}>(?n, '') AS ?said) }}"
    ))
    .await
    .unwrap();
    assert!(none[0].get("said").is_none());
}

#[tokio::test]
async fn one_nobody_registered_is_refused_in_a_filter() {
    let asked =
        ask("SELECT ?s WHERE { ?s <urn:name> ?n FILTER(<https://example.org/none>(?n) = 'x') }")
            .await;
    assert!(asked.map_or(true, |rows| rows.as_array().unwrap().is_empty()));
}
