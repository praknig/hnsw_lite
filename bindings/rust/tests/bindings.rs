//! The crate against the library: every function, every kind of failure, threads.
use hnsw_lite::{metrics, sys, version, Collection, ErrorKind, Index, Metric};
use std::path::PathBuf;
use std::sync::Arc;

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let path = std::env::temp_dir().join(format!("hnsw_lite_rust_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Dir(path)
    }
    fn at(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Points on a line: vector i is (i, 1, 1, 1).
fn line(n: usize) -> (Vec<u64>, Vec<f32>) {
    ((0..n as u64).collect(), (0..n).flat_map(|i| [i as f32, 1.0, 1.0, 1.0]).collect())
}

#[test]
fn versions_agree() {
    assert_eq!(unsafe { sys::hnsw_lite_abi_version() }, sys::ABI_VERSION);
    assert_eq!(version(), env!("CARGO_PKG_VERSION"));
}

#[test]
fn both_kinds_of_index() {
    let (ids, vectors) = line(300);
    for index in [Index::hnsw(4, Metric::L2, r#"{"M": 8}"#).unwrap(), Index::flat(4, Metric::L2, "").unwrap()] {
        assert!(index.is_empty() && index.dim() == 4);
        let metadata: Vec<String> = ids.iter().map(|i| format!(r#"{{"even": {}}}"#, i % 2 == 0)).collect();
        index.add_batch(&ids, &vectors, &format!("[{}]", metadata.join(",")), 2).unwrap();
        assert_eq!(index.len(), 300);
        let hits = index.search(&[41.2, 1.0, 1.0, 1.0], 3, 100, "").unwrap();
        assert_eq!(hits.iter().map(|h| h.id).collect::<Vec<_>>(), [41, 42, 40]);
        let even = index.search(&[41.2, 1.0, 1.0, 1.0], 2, 0, r#"{"filter": {"even": true}}"#).unwrap();
        assert_eq!(even.iter().map(|h| h.id).collect::<Vec<_>>(), [42, 40]);
        assert!(index.search(&[0.0; 4], 0, 0, "").unwrap().is_empty());
        assert_eq!(index.search(&[0.0; 4], usize::MAX, 0, r#"{"strategy": "exact"}"#).unwrap().len(), 300);

        let batch = index.search_batch(&vectors[..40], 2, 0, "", 2).unwrap();
        assert!(batch.len() == 10 && batch.iter().enumerate().all(|(i, hits)| hits.len() == 2 && hits[0].id == i as u64));
        assert!(index.search_batch(&[], 2, 0, "", 0).unwrap().is_empty());

        index.add(u64::MAX, &[0.5; 4], r#"{"name": "café"}"#).unwrap();
        assert!(index.contains(u64::MAX).unwrap() && !index.contains(1 << 40).unwrap());
        assert_eq!(index.vector(u64::MAX).unwrap().unwrap(), [0.5; 4]);
        assert_eq!(index.vector(1 << 40).unwrap(), None);
        assert_eq!(index.metadata(u64::MAX).unwrap().unwrap(), r#"{"name":"café"}"#);
        assert_eq!(index.metadata(1 << 40).unwrap(), None);
        assert!(index.set_metadata(u64::MAX, r#"{"n": 1}"#).unwrap() && !index.set_metadata(1 << 40, "{}").unwrap());
        index.upsert(u64::MAX, &[0.25; 4], None).unwrap();
        assert_eq!(index.metadata(u64::MAX).unwrap().unwrap(), r#"{"n":1,"name":"café"}"#);
        index.upsert(u64::MAX, &[0.25; 4], Some("{}")).unwrap();
        assert_eq!(index.metadata(u64::MAX).unwrap().unwrap(), "{}");
        assert!(index.remove(u64::MAX).unwrap() && !index.remove(u64::MAX).unwrap());
        assert_eq!(index.call("count_where", r#"{"filter": {"even": false}}"#).unwrap(), r#"{"count":150}"#);
        assert!(index.call("info", "").unwrap().contains(r#""vectors":300"#));
    }
}

#[test]
fn failures() {
    let index = Index::hnsw(4, Metric::Cosine, "").unwrap();
    let kind = |r: hnsw_lite::Result<()>| r.unwrap_err().kind;
    assert_eq!(kind(index.add(1, &[1.0; 3], "")), ErrorKind::InvalidArgument);
    index.add(1, &[1.0; 4], "").unwrap();
    let error = index.add(1, &[1.0; 4], "").unwrap_err();
    assert!(error.kind == ErrorKind::InvalidArgument && !error.to_string().is_empty());
    assert_eq!(kind(index.add(2, &[1.0; 4], "{\0}")), ErrorKind::InvalidArgument);
    assert!(index.add(2, &[1.0; 4], "{").unwrap_err().message.contains("JSON"));
    assert_eq!(kind(index.add_batch(&[5, 6], &[1.0; 7], "", 1)), ErrorKind::InvalidArgument);
    assert_eq!(kind(index.search(&[1.0; 5], 1, 0, "").map(|_| ())), ErrorKind::InvalidArgument);
    assert_eq!(kind(index.search_batch(&[1.0; 5], 1, 0, "", 1).map(|_| ())), ErrorKind::InvalidArgument);
    assert!(index.search(&[1.0; 4], 1, 0, r#"{"fliter": {}}"#).unwrap_err().message.contains("fliter"));
    assert_eq!(kind(index.call("checkpoint", "").map(|_| ())), ErrorKind::NotPossible);
    assert_eq!(kind(Index::hnsw(0, Metric::L2, "").map(|_| ())), ErrorKind::InvalidArgument);
    let dir = Dir::new("failures");
    std::fs::write(dir.at("junk"), [7u8; 100]).unwrap();
    assert_eq!(kind(Index::load(dir.at("junk")).map(|_| ())), ErrorKind::BadFile);
    assert_eq!(kind(Index::load(dir.at("missing")).map(|_| ())), ErrorKind::Failed);
    assert_eq!(kind(Collection::load(dir.at("junk")).map(|_| ())), ErrorKind::BadFile);
    assert_eq!(kind(Collection::new(r#"{"dimension": 3}"#).map(|_| ())), ErrorKind::InvalidArgument);
    assert_eq!(index.len(), 1);
}

#[test]
fn files_and_directories() {
    let dir = Dir::new("files");
    let (ids, vectors) = line(50);
    {
        let index = Index::open_hnsw(dir.at("h"), 4, Metric::L2, r#"{"durability": "synced"}"#).unwrap();
        index.add_batch(&ids, &vectors, "", 0).unwrap();
        assert_eq!(Index::open_hnsw(dir.at("h"), 4, Metric::L2, "").unwrap_err().kind, ErrorKind::Failed); // in use
        index.save(dir.at("plain.idx")).unwrap();
        index.save_mapped(dir.at("mapped.idx")).unwrap();
        Index::open_flat(dir.at("f"), 4, Metric::L1, "").unwrap().add(9, &[1.0; 4], "").unwrap();
    }
    assert_eq!(Index::open_hnsw(dir.at("h"), 4, Metric::L2, "").unwrap().len(), 50);
    assert_eq!(Index::open_flat(dir.at("f"), 4, Metric::L1, "").unwrap().len(), 1);
    assert_eq!(Index::load(dir.at("plain.idx")).unwrap().len(), 50);
    let mapped = Index::open_mapped(dir.at("mapped.idx")).unwrap();
    assert_eq!(mapped.search(&[7.0, 1.0, 1.0, 1.0], 1, 0, "").unwrap()[0].id, 7);
    assert_eq!(mapped.remove(7).unwrap_err().kind, ErrorKind::NotPossible);
}

#[test]
fn collections() {
    let dir = Dir::new("collections");
    {
        let docs = Collection::open(dir.at("c"), r#"{"dim": 2, "string_ids": true, "maintenance": "manual"}"#).unwrap();
        assert!(docs.is_empty());
        let stored = docs.call("upsert", r#"{"documents": [{"id": "a", "vector": [1, 0], "text": "red apple"}, {"id": "b", "text": "grüner Tee"}]}"#).unwrap();
        assert_eq!(stored, r#"{"added":2,"replaced":0}"#);
        assert!(docs.call("search", r#"{"text": "tee", "with_text": true}"#).unwrap().contains("grüner Tee"));
        assert!(docs.call("search", "{}").is_err() && docs.call("nonsense", "").unwrap_err().message.contains("nonsense"));
        docs.save(dir.at("c.col")).unwrap();
    }
    assert_eq!(Collection::open(dir.at("c"), r#"{"dim": 2, "string_ids": true, "maintenance": "manual"}"#).unwrap().len(), 2);
    assert_eq!(Collection::load(dir.at("c.col")).unwrap().len(), 2);
}

#[test]
fn several_threads_and_metrics() {
    let index = Arc::new(Index::hnsw(4, Metric::L2, "").unwrap());
    index.observe(Some("rust"), 0).unwrap();
    std::thread::scope(|s| {
        for t in 0..4u64 {
            let index = Arc::clone(&index);
            s.spawn(move || {
                for i in 0..100 {
                    index.add(t * 1000 + i, &[t as f32, i as f32, 0.0, 1.0], "").unwrap();
                    assert_eq!(index.search(&[t as f32, i as f32, 0.0, 1.0], 1, 0, "").unwrap()[0].distance, 0.0);
                    // Each thread reads its own error.
                    assert!(index.call(&format!("nope{t}"), "").unwrap_err().message.contains(&format!("nope{t}")));
                }
            });
        }
    });
    assert_eq!(index.len(), 400);
    assert!(metrics().unwrap().contains(r#"hnsw_lite_searches_total{index="rust",kind="hnsw""#) || metrics().unwrap().contains(r#"index="rust""#));
    index.observe(None, 0).unwrap();
    let docs = Collection::new("").unwrap();
    docs.observe(Some("rust-docs"), 0).unwrap();
    docs.call("add", r#"{"document": {"id": 1, "text": "x"}}"#).unwrap();
    assert!(metrics().unwrap().contains(r#"index="rust-docs""#));
}
