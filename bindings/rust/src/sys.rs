//! The C functions (`include/hnsw_lite_c.h`), one to one. The safe types of the crate cover
//! them all; these are for what they do not express.
#![allow(non_camel_case_types, missing_docs)]
use std::ffi::{c_char, c_int};

pub const ABI_VERSION: u32 = 1;

#[repr(C)]
pub struct hnsw_lite_index {
    _private: [u8; 0],
}
#[repr(C)]
pub struct hnsw_lite_collection {
    _private: [u8; 0],
}

extern "C" {
    pub fn hnsw_lite_abi_version() -> u32;
    pub fn hnsw_lite_version() -> *const c_char;
    pub fn hnsw_lite_last_error() -> *const c_char;
    pub fn hnsw_lite_string_free(s: *mut c_char);

    pub fn hnsw_lite_index_create(kind: c_int, dim: usize, metric: c_int, options: *const c_char, out: *mut *mut hnsw_lite_index) -> c_int;
    pub fn hnsw_lite_index_open(path: *const c_char, kind: c_int, dim: usize, metric: c_int, options: *const c_char, out: *mut *mut hnsw_lite_index) -> c_int;
    pub fn hnsw_lite_index_load(path: *const c_char, mapped: c_int, out: *mut *mut hnsw_lite_index) -> c_int;
    pub fn hnsw_lite_index_save(index: *const hnsw_lite_index, path: *const c_char) -> c_int;
    pub fn hnsw_lite_index_save_mapped(index: *const hnsw_lite_index, path: *const c_char) -> c_int;
    pub fn hnsw_lite_index_free(index: *mut hnsw_lite_index);
    pub fn hnsw_lite_index_size(index: *const hnsw_lite_index) -> usize;
    pub fn hnsw_lite_index_dim(index: *const hnsw_lite_index) -> usize;
    pub fn hnsw_lite_index_add(index: *mut hnsw_lite_index, id: u64, vector: *const f32, dim: usize, metadata: *const c_char) -> c_int;
    pub fn hnsw_lite_index_upsert(index: *mut hnsw_lite_index, id: u64, vector: *const f32, dim: usize, metadata: *const c_char) -> c_int;
    pub fn hnsw_lite_index_add_batch(index: *mut hnsw_lite_index, ids: *const u64, vectors: *const f32, count: usize, dim: usize, metadata: *const c_char, threads: usize) -> c_int;
    pub fn hnsw_lite_index_remove(index: *mut hnsw_lite_index, id: u64, removed: *mut c_int) -> c_int;
    pub fn hnsw_lite_index_contains(index: *const hnsw_lite_index, id: u64, found: *mut c_int) -> c_int;
    pub fn hnsw_lite_index_get_vector(index: *const hnsw_lite_index, id: u64, vector: *mut f32, dim: usize, found: *mut c_int) -> c_int;
    pub fn hnsw_lite_index_get_metadata(index: *const hnsw_lite_index, id: u64, metadata: *mut *mut c_char) -> c_int;
    pub fn hnsw_lite_index_set_metadata(index: *mut hnsw_lite_index, id: u64, metadata: *const c_char, changed: *mut c_int) -> c_int;
    #[allow(clippy::too_many_arguments)]
    pub fn hnsw_lite_index_search(
        index: *const hnsw_lite_index,
        query: *const f32,
        dim: usize,
        k: usize,
        ef: usize,
        options: *const c_char,
        ids: *mut u64,
        distances: *mut f32,
        count: *mut usize,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    pub fn hnsw_lite_index_search_batch(
        index: *const hnsw_lite_index,
        query: *const f32,
        queries: usize,
        dim: usize,
        k: usize,
        ef: usize,
        options: *const c_char,
        threads: usize,
        ids: *mut u64,
        distances: *mut f32,
        counts: *mut usize,
    ) -> c_int;
    pub fn hnsw_lite_index_call(index: *mut hnsw_lite_index, operation: *const c_char, arguments: *const c_char, result: *mut *mut c_char) -> c_int;

    pub fn hnsw_lite_collection_open(path: *const c_char, options: *const c_char, out: *mut *mut hnsw_lite_collection) -> c_int;
    pub fn hnsw_lite_collection_load(path: *const c_char, out: *mut *mut hnsw_lite_collection) -> c_int;
    pub fn hnsw_lite_collection_save(collection: *const hnsw_lite_collection, path: *const c_char) -> c_int;
    pub fn hnsw_lite_collection_free(collection: *mut hnsw_lite_collection);
    pub fn hnsw_lite_collection_size(collection: *const hnsw_lite_collection) -> usize;
    pub fn hnsw_lite_collection_call(collection: *mut hnsw_lite_collection, operation: *const c_char, arguments: *const c_char, result: *mut *mut c_char) -> c_int;

    pub fn hnsw_lite_index_observe(index: *mut hnsw_lite_index, name: *const c_char, recall_every: usize) -> c_int;
    pub fn hnsw_lite_collection_observe(collection: *mut hnsw_lite_collection, name: *const c_char, recall_every: usize) -> c_int;
    pub fn hnsw_lite_metrics(text: *mut *mut c_char) -> c_int;
}
