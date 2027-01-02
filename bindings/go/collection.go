package hnswlite

/*
#include <hnsw_lite_c.h>
*/
import "C"

import (
	"runtime"
	"sync"
)

// M is a JSON object: options, metadata, filters, arguments.
type M = map[string]any

// Collection holds documents: vectors, text and metadata, searched together.
type Collection struct {
	mu sync.RWMutex // held for reading by every call, for writing by Close
	p  *C.hnsw_lite_collection
}

// Sparse is a sparse vector: values at some indices, the others 0.
type Sparse struct {
	Indices []uint32  `json:"indices"`
	Values  []float32 `json:"values"`
}

// Document is what a collection stores. It is named by Key in a collection with string IDs,
// and by ID otherwise.
type Document struct {
	ID        uint64
	Key       string
	Vector    []float32
	Text      string
	Sparse    *Sparse
	Vectors   M // named vectors: []float32, or [][]float32 for a field of several
	Metadata  M
	ExpiresAt any // a date ("2030-01-01T12:00:00Z") or milliseconds since 1970; nil: never, or the default
}

func (d Document) json() M {
	out := M{"id": name(d.ID, d.Key)}
	if d.Vector != nil {
		out["vector"] = d.Vector
	}
	if d.Text != "" {
		out["text"] = d.Text
	}
	if d.Sparse != nil {
		out["sparse"] = d.Sparse
	}
	if d.Vectors != nil {
		out["vectors"] = d.Vectors
	}
	if d.Metadata != nil {
		out["metadata"] = d.Metadata
	}
	if d.ExpiresAt != nil {
		out["expires_at"] = d.ExpiresAt
	}
	return out
}

func name(id uint64, key string) any {
	if key != "" {
		return key
	}
	return id
}

// Stored is a document as Get returns it. The numbers in Metadata are json.Number.
type Stored struct {
	ID        uint64    `json:"id"`
	Key       string    `json:"key"`
	Vector    []float32 `json:"vector"`
	Text      string    `json:"text"`
	Sparse    *Sparse   `json:"sparse"`
	Vectors   M         `json:"vectors"`
	Metadata  M         `json:"metadata"`
	ExpiresAt *int64    `json:"expires_at"` // milliseconds since 1970
}

// FoundVector is a document's place among the nearest to one named vector.
type FoundVector struct {
	Rank     int     `json:"rank"`
	Distance float32 `json:"distance"`
}

// Found is one result of a search in a collection. A rank of 0: not found by that part of the query.
type Found struct {
	ID             uint64                 `json:"id"`
	Key            string                 `json:"key"`
	Score          float64                `json:"score"` // larger is better
	BaseScore      *float64               `json:"base_score"`
	VectorRank     int                    `json:"vector_rank"`
	VectorDistance float32                `json:"vector_distance"`
	TextRank       int                    `json:"text_rank"`
	TextScore      float32                `json:"text_score"`
	SparseRank     int                    `json:"sparse_rank"`
	SparseScore    float32                `json:"sparse_score"`
	Vectors        map[string]FoundVector `json:"vectors"`  // by name of the vector, where it was found
	Metadata       M                      `json:"metadata"` // with "with_metadata"
	Text           string                 `json:"text"`     // with "with_text"
}

func newCollection(make func(**C.hnsw_lite_collection) C.hnsw_lite_status) (*Collection, error) {
	var p *C.hnsw_lite_collection
	if err := checked(func() C.hnsw_lite_status { return make(&p) }); err != nil {
		return nil, err
	}
	c := &Collection{p: p}
	runtime.SetFinalizer(c, func(c *Collection) { _ = c.Close() })
	return c, nil
}

// NewCollection makes an empty collection in memory. options (nil: text and metadata only): {"dim": 768, "metric": "cosine"} and so on.
func NewCollection(options any) (*Collection, error) {
	o, err := cJSON(options, "options")
	if err != nil {
		return nil, err
	}
	defer o.free()
	return newCollection(func(out **C.hnsw_lite_collection) C.hnsw_lite_status {
		return C.hnsw_lite_collection_open(nil, o.p, out)
	})
}

// OpenCollection makes or recovers a durable collection in the directory path.
func OpenCollection(path string, options any) (*Collection, error) {
	p, err := cString(path, "path")
	if err != nil {
		return nil, err
	}
	defer p.free()
	o, err := cJSON(options, "options")
	if err != nil {
		return nil, err
	}
	defer o.free()
	return newCollection(func(out **C.hnsw_lite_collection) C.hnsw_lite_status {
		return C.hnsw_lite_collection_open(p.p, o.p, out)
	})
}

// LoadCollection reads a file that Save wrote.
func LoadCollection(path string) (*Collection, error) {
	p, err := cString(path, "path")
	if err != nil {
		return nil, err
	}
	defer p.free()
	return newCollection(func(out **C.hnsw_lite_collection) C.hnsw_lite_status { return C.hnsw_lite_collection_load(p.p, out) })
}

func (c *Collection) use(f func(p *C.hnsw_lite_collection) C.hnsw_lite_status) error {
	c.mu.RLock()
	defer c.mu.RUnlock()
	if c.p == nil {
		return ErrClosed
	}
	return checked(func() C.hnsw_lite_status { return f(c.p) })
}

// Close frees the collection, once the calls running have finished; a durable one is safe
// on disk then. Closing twice is allowed.
func (c *Collection) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	C.hnsw_lite_collection_free(c.p)
	c.p = nil
	runtime.SetFinalizer(c, nil)
	return nil
}

// Len is the number of documents stored (0 once closed).
func (c *Collection) Len() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return int(C.hnsw_lite_collection_size(c.p))
}

// Save writes it to a file.
func (c *Collection) Save(path string) error {
	p, err := cString(path, "path")
	if err != nil {
		return err
	}
	defer p.free()
	return c.use(func(x *C.hnsw_lite_collection) C.hnsw_lite_status { return C.hnsw_lite_collection_save(x, p.p) })
}

// Call runs an operation by name ("search_groups", "facets", "recommend", "checkpoint", ...;
// see docs/c-api.md) and reads its JSON result into result (which may be nil).
func (c *Collection) Call(operation string, arguments, result any) error {
	return call(operation, arguments, result, func(op, args *C.char, out **C.char) error {
		return c.use(func(p *C.hnsw_lite_collection) C.hnsw_lite_status {
			return C.hnsw_lite_collection_call(p, op, args, out)
		})
	})
}

// Upsert stores documents, replacing those already there. If one is refused, those before
// it are stored; the error says how many.
func (c *Collection) Upsert(documents ...Document) error { return c.Tenant("").Upsert(documents...) }

// Get returns the documents with these IDs (uint64 or string), nil for those there are not.
func (c *Collection) Get(ids ...any) ([]*Stored, error) { return c.Tenant("").Get(ids...) }

// Remove removes the documents with these IDs (uint64 or string) and says how many there were.
func (c *Collection) Remove(ids ...any) (int, error) { return c.Tenant("").Remove(ids...) }

// RemoveWhere removes the documents that match a filter ({}: all of them).
func (c *Collection) RemoveWhere(filter M) (int, error) { return c.Tenant("").RemoveWhere(filter) }

// Count counts the documents that match a filter (nil: all of them).
func (c *Collection) Count(filter M) (int, error) { return c.Tenant("").Count(filter) }

// Search runs a query: {"vector": ..., "text": ..., "k": 10, "filter": ...}; see docs/c-api.md.
func (c *Collection) Search(query M) ([]Found, error) { return c.Tenant("").Search(query) }

// Tenant is one tenant's part of a collection made with "tenant_field". "": the whole collection.
func (c *Collection) Tenant(name string) Tenant { return Tenant{c, name} }

// Tenant is one tenant's documents: no call sees or changes another's.
type Tenant struct {
	c    *Collection
	name string
}

// Call is Collection.Call for this tenant's documents.
func (t Tenant) Call(operation string, arguments M, result any) error {
	if t.name != "" {
		all := M{"tenant": t.name}
		for k, v := range arguments {
			if k != "tenant" {
				all[k] = v
			}
		}
		arguments = all
	}
	return t.c.Call(operation, arguments, result)
}

// Upsert is Collection.Upsert for this tenant.
func (t Tenant) Upsert(documents ...Document) error {
	all := make([]M, len(documents))
	for i, d := range documents {
		all[i] = d.json()
	}
	return t.Call("upsert", M{"documents": all}, nil)
}

func given(ids []any) []any {
	if ids == nil {
		return []any{}
	}
	return ids
}

// Get is Collection.Get for this tenant.
func (t Tenant) Get(ids ...any) ([]*Stored, error) {
	var out struct{ Documents []*Stored }
	err := t.Call("get", M{"ids": given(ids)}, &out)
	return out.Documents, err
}

// Remove is Collection.Remove for this tenant.
func (t Tenant) Remove(ids ...any) (int, error) {
	var out struct{ Removed int }
	err := t.Call("remove", M{"ids": given(ids)}, &out)
	return out.Removed, err
}

// RemoveWhere is Collection.RemoveWhere for this tenant.
func (t Tenant) RemoveWhere(filter M) (int, error) {
	var out struct{ Removed int }
	err := t.Call("remove", M{"filter": filter}, &out)
	return out.Removed, err
}

// Count is Collection.Count for this tenant.
func (t Tenant) Count(filter M) (int, error) {
	var out struct{ Count int }
	arguments := M{}
	if filter != nil {
		arguments["filter"] = filter
	}
	err := t.Call("count", arguments, &out)
	return out.Count, err
}

// Search is Collection.Search among this tenant's documents.
func (t Tenant) Search(query M) ([]Found, error) {
	var out struct{ Hits []Found }
	err := t.Call("search", query, &out)
	return out.Hits, err
}

// Observe is Index.Observe for a collection, but recall is not measured on collections:
// recallEvery has no effect.
func (c *Collection) Observe(name string, recallEvery int) error {
	n, err := observedName(name)
	if err != nil {
		return err
	}
	defer n.free()
	return c.use(func(p *C.hnsw_lite_collection) C.hnsw_lite_status {
		return C.hnsw_lite_collection_observe(p, n.p, C.size_t(max(recallEvery, 0)))
	})
}
