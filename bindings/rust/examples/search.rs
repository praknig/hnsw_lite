//! `cargo run --example search`: hybrid search over a few documents.
use hnsw_lite::Collection;

fn main() -> hnsw_lite::Result<()> {
    let docs = Collection::new(r#"{"dim": 3, "metric": "cosine"}"#)?;
    docs.call(
        "upsert",
        r#"{"documents": [
            {"id": 1, "vector": [0.9, 0.1, 0.0], "text": "Wireless headphones with noise cancelling", "metadata": {"price": 199.0}},
            {"id": 2, "vector": [0.8, 0.3, 0.1], "text": "Wired studio headphones", "metadata": {"price": 89.0}},
            {"id": 3, "vector": [0.0, 0.2, 0.9], "text": "Cast iron pan", "metadata": {"price": 35.0}}]}"#,
    )?;
    let hits = docs.call("search", r#"{"vector": [1, 0.2, 0], "text": "headphones", "filter": {"price": {"$lt": 150}}, "with_text": true}"#)?;
    println!("{hits}");
    Ok(())
}
