//! What a search index holds: the answers of its indexing query.

use fluree_db_core::Tracker;
use fluree_db_query::execute::BatchSink;
use fluree_db_query::ir::Query;
use fluree_db_query::parse::parse_query;
use fluree_db_query::{binding::Batch, ExecutableQuery, QueryError, QueryOutput, VarRegistry};
use serde_json::Value as JsonValue;

use crate::view::GraphDb;
use crate::Result;

impl crate::Fluree {
    /// What an indexing `query` answers of `db`: a JSON-LD object for each
    /// document, its `@id` the document's.
    pub(crate) async fn indexing_answers(
        &self,
        db: &GraphDb,
        query: &JsonValue,
    ) -> Result<Vec<JsonValue>> {
        let mut all = Vec::new();
        self.each_indexing_answer(db, query, |some| all.extend(some))
            .await?;
        Ok(all)
    }

    /// Give `each` what `query` answers of `db`, some at a time: what its
    /// patterns read on the way (every document's vector, or text) is let go
    /// with each, not held until the last.
    pub(crate) async fn each_indexing_answer(
        &self,
        db: &GraphDb,
        query: &JsonValue,
        each: impl FnMut(Vec<JsonValue>) + Send,
    ) -> Result<()> {
        let mut vars = VarRegistry::new();
        let query = parse_query(query, db.snapshot.as_ref(), &mut vars, None)?;
        let mut executed = query.clone();
        // Hydration reads what the patterns bind: none of it projected away.
        if query.output.has_hydration() {
            executed.output = QueryOutput::wildcard();
        }
        let executed = ExecutableQuery::simple(executed);
        let (tracker, options) = (Tracker::disabled(), Default::default());
        let vars = &vars;
        let query = &query;
        let mut answers = Answers {
            db,
            vars,
            query,
            each,
        };
        self.execute_view_streaming(db, vars, &executed, &tracker, &options, &mut answers)
            .await?;
        Ok(())
    }
}

/// Where an indexing query's rows go: to `each`, as `query` answers them.
struct Answers<'a, F> {
    db: &'a GraphDb,
    vars: &'a VarRegistry,
    query: &'a Query,
    each: F,
}

impl<F: FnMut(Vec<JsonValue>) + Send> BatchSink for Answers<'_, F> {
    async fn push(&mut self, batch: Batch) -> std::result::Result<(), QueryError> {
        let result = crate::query::helpers::build_query_result(
            self.vars.clone(),
            self.query.clone(),
            vec![batch],
            Some(self.db.t),
            Some(self.db.overlay.clone()),
            self.db.binary_graph(),
        );
        let json = result.to_jsonld_async(self.db.as_graph_db_ref()).await;
        match json.map_err(|e| QueryError::Internal(e.to_string()))? {
            JsonValue::Array(some) => (self.each)(some),
            one @ JsonValue::Object(_) => (self.each)(vec![one]),
            _ => {}
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "native", feature = "vector"))]
mod tests {
    use super::*;
    use crate::graph_source::scope::subjects_query;
    use crate::FlureeBuilder;
    use serde_json::json;

    /// Delete the files of vectors under `path`; how many there were.
    fn without_vectors(path: &std::path::Path) -> usize {
        let mut gone = 0;
        for entry in std::fs::read_dir(path).unwrap() {
            let at = entry.unwrap().path();
            if at.is_dir() {
                gone += without_vectors(&at);
            } else if std::fs::read(&at).unwrap().starts_with(b"VAS1") {
                std::fs::remove_file(&at).unwrap();
                gone += 1;
            }
        }
        gone
    }

    /// Which documents there are is read without their vectors: of many,
    /// those are more than a process holds.
    #[tokio::test]
    async fn the_documents_are_listed_without_their_vectors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().to_string_lossy().to_string();
        let fluree = FlureeBuilder::file(&path).build_async().await.unwrap();
        fluree.create_ledger("docs").await.unwrap();
        let ledger = fluree.ledger("docs:main").await.unwrap();
        let docs: Vec<_> = (0..3)
            .map(|i| {
                json!({ "@id": format!("urn:doc:{i}"),
                        "urn:is": { "@value": [i, 1, 2], "@type": "@vector" } })
            })
            .collect();
        let docs = json!({ "@graph": docs });
        fluree.insert(ledger, &docs).await.unwrap();
        let index = fluree.trigger_index("docs:main", Default::default());
        index.await.unwrap();
        drop(fluree);

        let gone = without_vectors(dir.path());
        assert!(gone > 0, "the index has files of vectors");

        let fluree = FlureeBuilder::file(&path).build_async().await.unwrap();
        let db = GraphDb::from_ledger_state(&fluree.ledger("docs:main").await.unwrap());
        let query = json!({
            "where": [{ "@id": "?x", "urn:is": "?v" }],
            "select": { "?x": ["@id", "urn:is"] }
        });
        let subjects = subjects_query(&query).unwrap();
        let mut listed = fluree.indexing_answers(&db, &subjects).await.unwrap();
        listed.sort_by_key(ToString::to_string);
        assert_eq!(listed, ["urn:doc:0", "urn:doc:1", "urn:doc:2"]);
        let whole = fluree.indexing_answers(&db, &query).await;
        assert!(
            whole.is_err(),
            "a document whole reads its vector: {whole:?}"
        );
    }
}
