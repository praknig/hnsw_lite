//! Vector search with [hnsw-lite](https://github.com/praknig/hnsw_lite): approximate (HNSW)
//! and exact indexes with metadata filters, and collections of documents with text search,
//! hybrid ranking and durability.
//!
//! ```
//! use hnsw_lite::{Index, Metric};
//!
//! # fn main() -> Result<(), hnsw_lite::Error> {
//! let index = Index::hnsw(3, Metric::L2, r#"{"M": 16}"#)?;
//! index.add(1, &[0.0, 0.0, 1.0], r#"{"lang": "en"}"#)?;
//! index.add(2, &[0.0, 1.0, 0.0], r#"{"lang": "de"}"#)?;
//! let hits = index.search(&[0.0, 0.1, 0.9], 1, 0, r#"{"filter": {"lang": "de"}}"#)?;
//! assert_eq!(hits[0].id, 2);
//! # Ok(())
//! # }
//! ```
//!
//! Settings, metadata, filters and a collection's documents are JSON text, `""` for none;
//! their forms are in the
//! [guide](https://github.com/praknig/hnsw_lite/blob/master/docs/c-api.md). The crate has
//! no dependencies: write and read them with whichever JSON crate you use, or by hand.
//!
//! Everything takes `&self` and may be used from several threads at once.
#![warn(missing_docs)]
use std::ffi::{c_char, c_int, CStr, CString};
use std::path::Path;
use std::{fmt, ptr};

pub mod sys;

/// Why a call failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// A wrong dimension, a duplicate ID, malformed JSON, ...
    InvalidArgument,
    /// Not in this state: a checkpoint of an index in memory, a change to a read-only one.
    NotPossible,
    /// Damaged, foreign, or of another version.
    BadFile,
    /// The system said no: files, disk space, a directory in use.
    Failed,
    /// Out of memory.
    OutOfMemory,
}

/// A failed call. Nothing was changed, unless the message says otherwise.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    /// What kind of failure.
    pub kind: ErrorKind,
    /// What exactly was wrong.
    pub message: String,
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for Error {}

/// What the calls of this crate return.
pub type Result<T> = std::result::Result<T, Error>;

fn invalid(message: impl Into<String>) -> Error {
    Error { kind: ErrorKind::InvalidArgument, message: message.into() }
}

fn check(status: c_int) -> Result<()> {
    let kind = match status {
        0 => return Ok(()),
        1 => ErrorKind::InvalidArgument,
        2 => ErrorKind::NotPossible,
        3 => ErrorKind::BadFile,
        5 => ErrorKind::OutOfMemory,
        _ => ErrorKind::Failed,
    };
    // SAFETY: never null, zero-terminated, and valid until this thread's next call.
    let message = unsafe { CStr::from_ptr(sys::hnsw_lite_last_error()) }.to_string_lossy().into_owned();
    Err(Error { kind, message })
}

fn c_string(s: &str, what: &str) -> Result<CString> {
    CString::new(s).map_err(|_| invalid(format!("{what} contains a zero byte")))
}
fn c_path(path: &Path) -> Result<CString> {
    c_string(path.to_str().ok_or_else(|| invalid("the path is not valid UTF-8"))?, "the path")
}

/// Takes over a string the library returned.
///
/// # Safety
/// `s` is null or a string returned through a `char**`, not freed yet.
unsafe fn taken(s: *mut c_char) -> Option<String> {
    if s.is_null() {
        return None;
    }
    let out = CStr::from_ptr(s).to_string_lossy().into_owned();
    sys::hnsw_lite_string_free(s);
    Some(out)
}

/// How distances are measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Metric {
    /// 1 - cosine similarity.
    Cosine = 0,
    /// Squared Euclidean distance.
    L2 = 1,
    /// Negative inner product.
    InnerProduct = 2,
    /// Sum of absolute differences.
    L1 = 3,
    /// Number of values that differ in sign.
    Hamming = 4,
}

/// One result of a search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// The vector's ID.
    pub id: u64,
    /// Its distance from the query: smaller is nearer.
    pub distance: f32,
}

/// Vectors with IDs and metadata: approximate search ([`Index::hnsw`]) or exact ([`Index::flat`]).
pub struct Index {
    raw: *mut sys::hnsw_lite_index,
    dim: usize,
}
// SAFETY: the library locks; only freeing must be last, which owning it ensures.
unsafe impl Send for Index {}
unsafe impl Sync for Index {}

impl fmt::Debug for Index {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Index").field("dim", &self.dim).field("len", &self.len()).finish()
    }
}
impl Drop for Index {
    fn drop(&mut self) {
        // SAFETY: ours, and nobody else can still be using it.
        unsafe { sys::hnsw_lite_index_free(self.raw) }
    }
}

const HNSW: c_int = 0;
const FLAT: c_int = 1;

impl Index {
    fn made(make: impl FnOnce(*mut *mut sys::hnsw_lite_index) -> c_int) -> Result<Index> {
        let mut raw = ptr::null_mut();
        check(make(&mut raw))?;
        // SAFETY: just made.
        Ok(Index { raw, dim: unsafe { sys::hnsw_lite_index_dim(raw) } })
    }
    fn create(kind: c_int, dim: usize, metric: Metric, options: &str) -> Result<Index> {
        let options = c_string(options, "options")?;
        // SAFETY: the pointers are valid during the call.
        Index::made(|out| unsafe { sys::hnsw_lite_index_create(kind, dim, metric as c_int, options.as_ptr(), out) })
    }
    fn open(path: &Path, kind: c_int, dim: usize, metric: Metric, options: &str) -> Result<Index> {
        let (path, options) = (c_path(path)?, c_string(options, "options")?);
        // SAFETY: as above.
        Index::made(|out| unsafe { sys::hnsw_lite_index_open(path.as_ptr(), kind, dim, metric as c_int, options.as_ptr(), out) })
    }

    /// An empty HNSW index in memory: approximate, fast at any size.
    pub fn hnsw(dim: usize, metric: Metric, options: &str) -> Result<Index> {
        Index::create(HNSW, dim, metric, options)
    }
    /// An empty flat index in memory: exact, or an inverted file with the option `ivf`.
    pub fn flat(dim: usize, metric: Metric, options: &str) -> Result<Index> {
        Index::create(FLAT, dim, metric, options)
    }
    /// A durable HNSW index in a directory: created, or recovered with everything in it.
    pub fn open_hnsw(path: impl AsRef<Path>, dim: usize, metric: Metric, options: &str) -> Result<Index> {
        Index::open(path.as_ref(), HNSW, dim, metric, options)
    }
    /// A durable flat index in a directory: created, or recovered with everything in it.
    pub fn open_flat(path: impl AsRef<Path>, dim: usize, metric: Metric, options: &str) -> Result<Index> {
        Index::open(path.as_ref(), FLAT, dim, metric, options)
    }
    /// From a file of [`Index::save`], of either kind.
    pub fn load(path: impl AsRef<Path>) -> Result<Index> {
        let path = c_path(path.as_ref())?;
        // SAFETY: as above.
        Index::made(|out| unsafe { sys::hnsw_lite_index_load(path.as_ptr(), 0, out) })
    }
    /// Uses a file of [`Index::save_mapped`] in place: opens at once, read-only.
    pub fn open_mapped(path: impl AsRef<Path>) -> Result<Index> {
        let path = c_path(path.as_ref())?;
        // SAFETY: as above.
        Index::made(|out| unsafe { sys::hnsw_lite_index_load(path.as_ptr(), 1, out) })
    }
    /// Saves it to a file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = c_path(path.as_ref())?;
        // SAFETY: as above.
        check(unsafe { sys::hnsw_lite_index_save(self.raw, path.as_ptr()) })
    }
    /// Saves it to a file for [`Index::open_mapped`].
    pub fn save_mapped(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = c_path(path.as_ref())?;
        // SAFETY: as above.
        check(unsafe { sys::hnsw_lite_index_save_mapped(self.raw, path.as_ptr()) })
    }

    /// Vectors stored.
    pub fn len(&self) -> usize {
        // SAFETY: ours.
        unsafe { sys::hnsw_lite_index_size(self.raw) }
    }
    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Values per vector.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Adds a vector. An ID already stored is refused.
    pub fn add(&self, id: u64, vector: &[f32], metadata: &str) -> Result<()> {
        let metadata = c_string(metadata, "metadata")?;
        // SAFETY: the pointers are valid during the call, and the length is the slice's.
        check(unsafe { sys::hnsw_lite_index_add(self.raw, id, vector.as_ptr(), vector.len(), metadata.as_ptr()) })
    }
    /// Adds a vector, or replaces the one stored under this ID. `None`: keeps its metadata.
    pub fn upsert(&self, id: u64, vector: &[f32], metadata: Option<&str>) -> Result<()> {
        let metadata = metadata.map(|m| c_string(m, "metadata")).transpose()?;
        let text = metadata.as_ref().map_or(ptr::null(), |m| m.as_ptr());
        // SAFETY: as above.
        check(unsafe { sys::hnsw_lite_index_upsert(self.raw, id, vector.as_ptr(), vector.len(), text) })
    }
    /// Adds many vectors, one after another in `vectors`: all or, if anything is wrong,
    /// none. `metadata`: `""`, or an array with an object for each. `threads` 0: one per CPU.
    pub fn add_batch(&self, ids: &[u64], vectors: &[f32], metadata: &str, threads: usize) -> Result<()> {
        if vectors.len() != ids.len().checked_mul(self.dim).ok_or_else(|| invalid("too many vectors"))? {
            return Err(invalid(format!("{} values for {} vectors of {}", vectors.len(), ids.len(), self.dim)));
        }
        let metadata = c_string(metadata, "metadata")?;
        // SAFETY: the lengths were just checked.
        check(unsafe { sys::hnsw_lite_index_add_batch(self.raw, ids.as_ptr(), vectors.as_ptr(), ids.len(), self.dim, metadata.as_ptr(), threads) })
    }
    /// Removes a vector; false if there was none.
    pub fn remove(&self, id: u64) -> Result<bool> {
        let mut yes = 0;
        // SAFETY: as above.
        check(unsafe { sys::hnsw_lite_index_remove(self.raw, id, &mut yes) })?;
        Ok(yes != 0)
    }
    /// Whether there is a vector under this ID.
    pub fn contains(&self, id: u64) -> Result<bool> {
        let mut yes = 0;
        // SAFETY: as above.
        check(unsafe { sys::hnsw_lite_index_contains(self.raw, id, &mut yes) })?;
        Ok(yes != 0)
    }
    /// The vector stored under this ID.
    pub fn vector(&self, id: u64) -> Result<Option<Vec<f32>>> {
        let (mut out, mut yes) = (vec![0.0; self.dim], 0);
        // SAFETY: `out` holds `dim` values.
        check(unsafe { sys::hnsw_lite_index_get_vector(self.raw, id, out.as_mut_ptr(), self.dim, &mut yes) })?;
        Ok((yes != 0).then_some(out))
    }
    /// The metadata stored under this ID, as a JSON object.
    pub fn metadata(&self, id: u64) -> Result<Option<String>> {
        let mut out = ptr::null_mut();
        // SAFETY: `out` is taken over once.
        unsafe {
            check(sys::hnsw_lite_index_get_metadata(self.raw, id, &mut out))?;
            Ok(taken(out))
        }
    }
    /// Changes the fields given (`null` removes one); false if there is no such vector.
    pub fn set_metadata(&self, id: u64, metadata: &str) -> Result<bool> {
        let (metadata, mut yes) = (c_string(metadata, "metadata")?, 0);
        // SAFETY: as above.
        check(unsafe { sys::hnsw_lite_index_set_metadata(self.raw, id, metadata.as_ptr(), &mut yes) })?;
        Ok(yes != 0)
    }

    /// The `k` nearest vectors, nearest first. `ef`: the beam width, wider finds more and
    /// takes longer (0: the default). `options`: `{"filter": {"lang": "en"}}` and so on.
    pub fn search(&self, query: &[f32], k: usize, ef: usize, options: &str) -> Result<Vec<Hit>> {
        let options = c_string(options, "options")?;
        let k = k.min(self.len()); // (no larger arrays than there can be results)
        let (mut ids, mut distances, mut count) = (vec![0; k], vec![0.0; k], 0);
        // SAFETY: the arrays hold `k` values each.
        check(unsafe { sys::hnsw_lite_index_search(self.raw, query.as_ptr(), query.len(), k, ef, options.as_ptr(), ids.as_mut_ptr(), distances.as_mut_ptr(), &mut count) })?;
        Ok(ids.into_iter().zip(distances).take(count).map(|(id, distance)| Hit { id, distance }).collect())
    }
    /// The results of many queries, one after another in `queries`, on `threads` threads (0:
    /// one per CPU).
    pub fn search_batch(&self, queries: &[f32], k: usize, ef: usize, options: &str, threads: usize) -> Result<Vec<Vec<Hit>>> {
        if queries.len() % self.dim != 0 {
            return Err(invalid(format!("{} values are not whole queries of {}", queries.len(), self.dim)));
        }
        let options = c_string(options, "options")?;
        let (n, k) = (queries.len() / self.dim, k.min(self.len()));
        let room = n.checked_mul(k).ok_or_else(|| invalid("too many results"))?;
        let (mut ids, mut distances, mut counts) = (vec![0; room], vec![0.0; room], vec![0; n]);
        // SAFETY: the arrays hold `n * k` and `n` values.
        check(unsafe { sys::hnsw_lite_index_search_batch(self.raw, queries.as_ptr(), n, self.dim, k, ef, options.as_ptr(), threads, ids.as_mut_ptr(), distances.as_mut_ptr(), counts.as_mut_ptr()) })?;
        Ok((0..n).map(|q| (q * k..q * k + counts[q]).map(|i| Hit { id: ids[i], distance: distances[i] }).collect()).collect())
    }
    /// Everything else (`"info"`, `"remove_where"`, `"compact"`, `"checkpoint"`, ...): JSON in, JSON out.
    pub fn call(&self, operation: &str, arguments: &str) -> Result<String> {
        let (operation, arguments, mut out) = (c_string(operation, "operation")?, c_string(arguments, "arguments")?, ptr::null_mut());
        // SAFETY: `out` is taken over once.
        unsafe {
            check(sys::hnsw_lite_index_call(self.raw, operation.as_ptr(), arguments.as_ptr(), &mut out))?;
            Ok(taken(out).unwrap_or_default())
        }
    }
    /// From now on, counts what it does under `name` (`None`: stops); see [`metrics`].
    /// `recall_every`: measures the recall of every Nth search (0: never).
    pub fn observe(&self, name: Option<&str>, recall_every: usize) -> Result<()> {
        let name = name.map(|n| c_string(n, "name")).transpose()?;
        // SAFETY: as above.
        check(unsafe { sys::hnsw_lite_index_observe(self.raw, name.as_ref().map_or(ptr::null(), |n| n.as_ptr()), recall_every) })
    }
}

/// Documents: vectors, text and metadata, searched together.
///
/// ```
/// # fn main() -> Result<(), hnsw_lite::Error> {
/// let docs = hnsw_lite::Collection::new(r#"{"dim": 2}"#)?;
/// docs.call("upsert", r#"{"document": {"id": 1, "vector": [1, 0], "text": "red apple"}}"#)?;
/// let found = docs.call("search", r#"{"vector": [1, 0], "text": "apple", "k": 5}"#)?;
/// assert!(found.starts_with(r#"{"hits":[{"id":1,"#));
/// # Ok(())
/// # }
/// ```
pub struct Collection {
    raw: *mut sys::hnsw_lite_collection,
}
// SAFETY: as for Index.
unsafe impl Send for Collection {}
unsafe impl Sync for Collection {}

impl fmt::Debug for Collection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Collection").field("len", &self.len()).finish()
    }
}
impl Drop for Collection {
    fn drop(&mut self) {
        // SAFETY: ours, and nobody else can still be using it.
        unsafe { sys::hnsw_lite_collection_free(self.raw) }
    }
}

impl Collection {
    fn made(make: impl FnOnce(*mut *mut sys::hnsw_lite_collection) -> c_int) -> Result<Collection> {
        let mut raw = ptr::null_mut();
        check(make(&mut raw))?;
        Ok(Collection { raw })
    }
    /// An empty one in memory.
    pub fn new(options: &str) -> Result<Collection> {
        let options = c_string(options, "options")?;
        // SAFETY: the pointers are valid during the call; a null path is allowed.
        Collection::made(|out| unsafe { sys::hnsw_lite_collection_open(ptr::null(), options.as_ptr(), out) })
    }
    /// A durable one in a directory: created, or recovered with everything in it.
    pub fn open(path: impl AsRef<Path>, options: &str) -> Result<Collection> {
        let (path, options) = (c_path(path.as_ref())?, c_string(options, "options")?);
        // SAFETY: as above.
        Collection::made(|out| unsafe { sys::hnsw_lite_collection_open(path.as_ptr(), options.as_ptr(), out) })
    }
    /// From a file of [`Collection::save`].
    pub fn load(path: impl AsRef<Path>) -> Result<Collection> {
        let path = c_path(path.as_ref())?;
        // SAFETY: as above.
        Collection::made(|out| unsafe { sys::hnsw_lite_collection_load(path.as_ptr(), out) })
    }
    /// Saves it to a file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = c_path(path.as_ref())?;
        // SAFETY: as above.
        check(unsafe { sys::hnsw_lite_collection_save(self.raw, path.as_ptr()) })
    }
    /// Documents stored.
    pub fn len(&self) -> usize {
        // SAFETY: ours.
        unsafe { sys::hnsw_lite_collection_size(self.raw) }
    }
    /// Whether there are none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// `"upsert"`, `"search"`, `"remove"`, `"facets"` and so on: JSON in, JSON out.
    pub fn call(&self, operation: &str, arguments: &str) -> Result<String> {
        let (operation, arguments, mut out) = (c_string(operation, "operation")?, c_string(arguments, "arguments")?, ptr::null_mut());
        // SAFETY: `out` is taken over once.
        unsafe {
            check(sys::hnsw_lite_collection_call(self.raw, operation.as_ptr(), arguments.as_ptr(), &mut out))?;
            Ok(taken(out).unwrap_or_default())
        }
    }
    /// As [`Index::observe`], but recall is not measured on collections: `recall_every` has no
    /// effect.
    pub fn observe(&self, name: Option<&str>, recall_every: usize) -> Result<()> {
        let name = name.map(|n| c_string(n, "name")).transpose()?;
        // SAFETY: as above.
        check(unsafe { sys::hnsw_lite_collection_observe(self.raw, name.as_ref().map_or(ptr::null(), |n| n.as_ptr()), recall_every) })
    }
}

/// What everything observed in this process has counted, in Prometheus' text format.
pub fn metrics() -> Result<String> {
    let mut out = ptr::null_mut();
    // SAFETY: `out` is taken over once.
    unsafe {
        check(sys::hnsw_lite_metrics(&mut out))?;
        Ok(taken(out).unwrap_or_default())
    }
}

/// The library's version.
pub fn version() -> &'static str {
    // SAFETY: a constant of the library.
    unsafe { CStr::from_ptr(sys::hnsw_lite_version()) }.to_str().unwrap_or("")
}
