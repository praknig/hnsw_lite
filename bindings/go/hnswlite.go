// Package hnswlite is vector search with hnsw-lite (https://github.com/praknig/hnsw_lite):
// approximate (HNSW) and exact indexes with metadata filters, and collections of documents
// with text search, hybrid ranking and durability.
//
// It uses the C interface through cgo, and finds the installed shared library with
// pkg-config (hnsw_lite_c); see the README.
//
// Settings, metadata, filters and documents are Go values that encoding/json turns into the
// JSON forms of docs/c-api.md: maps, structs, or json.RawMessage. Everything may be used
// from several goroutines at once, Close included: calls after it return ErrClosed.
package hnswlite

/*
#cgo pkg-config: hnsw_lite_c
#include <stdlib.h>
#include <hnsw_lite_c.h>
*/
import "C"

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"runtime"
	"strings"
	"sync"
	"unsafe"
)

// Metric says how distances are measured.
type Metric int32

// The metrics.
const (
	Cosine       Metric = C.HNSW_LITE_COSINE        // 1 - cosine similarity
	L2           Metric = C.HNSW_LITE_L2            // squared Euclidean distance
	InnerProduct Metric = C.HNSW_LITE_INNER_PRODUCT // negative inner product
	L1           Metric = C.HNSW_LITE_L1            // sum of absolute differences
	Hamming      Metric = C.HNSW_LITE_HAMMING       // number of values that differ in sign
)

// Kind is a kind of index.
type Kind int32

// The kinds.
const (
	HNSW Kind = C.HNSW_LITE_HNSW // approximate, fast at any size
	Flat Kind = C.HNSW_LITE_FLAT // exact, or an inverted file with the option "ivf"
)

// Kinds of failure, for errors.Is. The error itself says what exactly was wrong.
var (
	ErrInvalidArgument = errors.New("hnswlite: invalid argument") // a wrong dimension, a duplicate ID, ...
	ErrNotPossible     = errors.New("hnswlite: not possible")     // not in this state
	ErrBadFile         = errors.New("hnswlite: bad file")         // damaged, foreign, or of another version
	ErrFailed          = errors.New("hnswlite: failed")           // files, disk space, a directory in use
	ErrOutOfMemory     = errors.New("hnswlite: out of memory")
	ErrClosed          = errors.New("hnswlite: closed")
)

// Error is a failed call. Nothing was changed, unless the message says otherwise.
type Error struct {
	Kind    error // one of the Err... values
	Message string
}

func (e *Error) Error() string { return "hnswlite: " + e.Message }

// Unwrap makes errors.Is(err, ErrBadFile) and so on work.
func (e *Error) Unwrap() error { return e.Kind }

func invalid(format string, args ...any) error {
	return &Error{ErrInvalidArgument, fmt.Sprintf(format, args...)}
}

// checked runs f and turns its status into an error. The library keeps the message per
// thread, so the goroutine must not move to another one in between.
func checked(f func() C.hnsw_lite_status) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	status := f()
	if status == C.HNSW_LITE_OK {
		return nil
	}
	kind := ErrFailed
	switch status {
	case C.HNSW_LITE_INVALID_ARGUMENT:
		kind = ErrInvalidArgument
	case C.HNSW_LITE_NOT_POSSIBLE:
		kind = ErrNotPossible
	case C.HNSW_LITE_BAD_FILE:
		kind = ErrBadFile
	case C.HNSW_LITE_OUT_OF_MEMORY:
		kind = ErrOutOfMemory
	}
	return &Error{kind, C.GoString(C.hnsw_lite_last_error())}
}

// text is a C string to be freed; nil for a nil one.
type text struct{ p *C.char }

func (t text) free() { C.free(unsafe.Pointer(t.p)) }

func cString(s, what string) (text, error) {
	if strings.IndexByte(s, 0) >= 0 {
		return text{}, invalid("%s contains a zero byte", what)
	}
	return text{C.CString(s)}, nil
}

// cJSON writes v as JSON; nil (also a nil map or pointer) is no text at all.
func cJSON(v any, what string) (text, error) {
	if v == nil {
		return text{}, nil
	}
	b, err := json.Marshal(v)
	if err != nil {
		return text{}, invalid("%s: %v", what, err)
	}
	if string(b) == "null" {
		return text{}, nil
	}
	return cString(string(b), what)
}

func taken(s *C.char) string {
	defer C.hnsw_lite_string_free(s)
	return C.GoString(s)
}

// decode reads a result. Numbers in metadata become json.Number: float64 would round large ones.
func decode(s string, v any) error {
	d := json.NewDecoder(bytes.NewReader([]byte(s)))
	d.UseNumber()
	return d.Decode(v)
}

func floats(v []float32) *C.float { return (*C.float)(unsafe.Pointer(unsafe.SliceData(v))) }
func ids(v []uint64) *C.uint64_t  { return (*C.uint64_t)(unsafe.Pointer(unsafe.SliceData(v))) }

// Version is the library's version.
func Version() string { return C.GoString(C.hnsw_lite_version()) }

// Metrics is what everything observed in this process has counted, in Prometheus' text format.
func Metrics() (string, error) {
	var out *C.char
	if err := checked(func() C.hnsw_lite_status { return C.hnsw_lite_metrics(&out) }); err != nil {
		return "", err
	}
	return taken(out), nil
}

// ---------------------------------------------------------------- Index

// Index holds vectors with IDs and metadata.
type Index struct {
	mu  sync.RWMutex // held for reading by every call, for writing by Close
	p   *C.hnsw_lite_index
	dim int
}

// Hit is one result of a search.
type Hit struct {
	ID       uint64
	Distance float32 // from the query: smaller is nearer
}

func newIndex(make func(**C.hnsw_lite_index) C.hnsw_lite_status) (*Index, error) {
	var p *C.hnsw_lite_index
	if err := checked(func() C.hnsw_lite_status { return make(&p) }); err != nil {
		return nil, err
	}
	x := &Index{p: p, dim: int(C.hnsw_lite_index_dim(p))}
	runtime.SetFinalizer(x, func(x *Index) { _ = x.Close() })
	return x, nil
}

func checkDim(dim int) error {
	if dim <= 0 {
		return invalid("dim must be at least 1")
	}
	return nil
}

// NewIndex makes an empty index in memory. options (may be nil): {"M": 24, "quantization": {"codec": "sq8"}} and so on.
func NewIndex(kind Kind, dim int, metric Metric, options any) (*Index, error) {
	if err := checkDim(dim); err != nil {
		return nil, err
	}
	o, err := cJSON(options, "options")
	if err != nil {
		return nil, err
	}
	defer o.free()
	return newIndex(func(out **C.hnsw_lite_index) C.hnsw_lite_status {
		return C.hnsw_lite_index_create(C.hnsw_lite_kind(kind), C.size_t(dim), C.hnsw_lite_metric(metric), o.p, out)
	})
}

// OpenIndex makes or recovers a durable index in the directory path: every change is logged before it is made.
func OpenIndex(path string, kind Kind, dim int, metric Metric, options any) (*Index, error) {
	if err := checkDim(dim); err != nil {
		return nil, err
	}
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
	return newIndex(func(out **C.hnsw_lite_index) C.hnsw_lite_status {
		return C.hnsw_lite_index_open(p.p, C.hnsw_lite_kind(kind), C.size_t(dim), C.hnsw_lite_metric(metric), o.p, out)
	})
}

func load(path string, mapped C.int32_t) (*Index, error) {
	p, err := cString(path, "path")
	if err != nil {
		return nil, err
	}
	defer p.free()
	return newIndex(func(out **C.hnsw_lite_index) C.hnsw_lite_status { return C.hnsw_lite_index_load(p.p, mapped, out) })
}

// LoadIndex reads a file that Save wrote, of either kind.
func LoadIndex(path string) (*Index, error) { return load(path, 0) }

// OpenMapped uses a file that SaveMapped wrote in place: opens at once, read-only.
func OpenMapped(path string) (*Index, error) { return load(path, 1) }

// use runs f with the index, unless it is closed.
func (x *Index) use(f func(p *C.hnsw_lite_index) C.hnsw_lite_status) error {
	x.mu.RLock()
	defer x.mu.RUnlock()
	if x.p == nil {
		return ErrClosed
	}
	return checked(func() C.hnsw_lite_status { return f(x.p) })
}

// Close frees the index, once the calls running have finished. Closing twice is allowed.
func (x *Index) Close() error {
	x.mu.Lock()
	defer x.mu.Unlock()
	C.hnsw_lite_index_free(x.p)
	x.p = nil
	runtime.SetFinalizer(x, nil)
	return nil
}

// Len is the number of vectors stored (0 once closed).
func (x *Index) Len() int {
	x.mu.RLock()
	defer x.mu.RUnlock()
	return int(C.hnsw_lite_index_size(x.p))
}

// Dim is the number of values per vector.
func (x *Index) Dim() int { return x.dim }

func (x *Index) save(path string, f func(*C.hnsw_lite_index, *C.char) C.hnsw_lite_status) error {
	p, err := cString(path, "path")
	if err != nil {
		return err
	}
	defer p.free()
	return x.use(func(i *C.hnsw_lite_index) C.hnsw_lite_status { return f(i, p.p) })
}

// Save writes it to a file.
func (x *Index) Save(path string) error {
	return x.save(path, func(i *C.hnsw_lite_index, p *C.char) C.hnsw_lite_status { return C.hnsw_lite_index_save(i, p) })
}

// SaveMapped writes it to a file for OpenMapped.
func (x *Index) SaveMapped(path string) error {
	return x.save(path, func(i *C.hnsw_lite_index, p *C.char) C.hnsw_lite_status { return C.hnsw_lite_index_save_mapped(i, p) })
}

// Add stores a vector; an ID already stored is refused. metadata may be nil.
func (x *Index) Add(id uint64, vector []float32, metadata any) error {
	m, err := cJSON(metadata, "metadata")
	if err != nil {
		return err
	}
	defer m.free()
	return x.use(func(p *C.hnsw_lite_index) C.hnsw_lite_status {
		return C.hnsw_lite_index_add(p, C.uint64_t(id), floats(vector), C.size_t(len(vector)), m.p)
	})
}

// Upsert stores a vector, or replaces the one under this ID. metadata nil: keeps what it has.
func (x *Index) Upsert(id uint64, vector []float32, metadata any) error {
	m, err := cJSON(metadata, "metadata")
	if err != nil {
		return err
	}
	defer m.free()
	return x.use(func(p *C.hnsw_lite_index) C.hnsw_lite_status {
		return C.hnsw_lite_index_upsert(p, C.uint64_t(id), floats(vector), C.size_t(len(vector)), m.p)
	})
}

// AddBatch stores many vectors, one after another in vectors: all of them or, if anything is
// wrong, none. metadata: nil, or a slice with an element for each. threads 0: one per CPU.
func (x *Index) AddBatch(id []uint64, vectors []float32, metadata any, threads int) error {
	if len(vectors)/x.dim != len(id) || len(vectors)%x.dim != 0 {
		return invalid("%d values for %d vectors of %d", len(vectors), len(id), x.dim)
	}
	m, err := cJSON(metadata, "metadata")
	if err != nil {
		return err
	}
	defer m.free()
	return x.use(func(p *C.hnsw_lite_index) C.hnsw_lite_status {
		return C.hnsw_lite_index_add_batch(p, ids(id), floats(vectors), C.size_t(len(id)), C.size_t(x.dim), m.p, C.size_t(max(threads, 0)))
	})
}

// Remove removes a vector; false if there was none.
func (x *Index) Remove(id uint64) (bool, error) {
	var yes C.int32_t
	err := x.use(func(p *C.hnsw_lite_index) C.hnsw_lite_status {
		return C.hnsw_lite_index_remove(p, C.uint64_t(id), &yes)
	})
	return yes != 0, err
}

// Contains says whether there is a vector under this ID.
func (x *Index) Contains(id uint64) (bool, error) {
	var yes C.int32_t
	err := x.use(func(p *C.hnsw_lite_index) C.hnsw_lite_status {
		return C.hnsw_lite_index_contains(p, C.uint64_t(id), &yes)
	})
	return yes != 0, err
}

// Vector is the vector stored under id, nil if there is none.
func (x *Index) Vector(id uint64) ([]float32, error) {
	out := make([]float32, x.dim)
	var yes C.int32_t
	err := x.use(func(p *C.hnsw_lite_index) C.hnsw_lite_status {
		return C.hnsw_lite_index_get_vector(p, C.uint64_t(id), floats(out), C.size_t(x.dim), &yes)
	})
	if err != nil || yes == 0 {
		return nil, err
	}
	return out, nil
}

// Metadata is the metadata stored under id, nil if there is no such vector. Its numbers are json.Number.
func (x *Index) Metadata(id uint64) (map[string]any, error) {
	var s *C.char
	if err := x.use(func(p *C.hnsw_lite_index) C.hnsw_lite_status {
		return C.hnsw_lite_index_get_metadata(p, C.uint64_t(id), &s)
	}); err != nil || s == nil {
		return nil, err
	}
	var out map[string]any
	return out, decode(taken(s), &out)
}

// SetMetadata changes the fields given (nil removes one); false if there is no such vector.
func (x *Index) SetMetadata(id uint64, metadata any) (bool, error) {
	m, err := cJSON(metadata, "metadata")
	if err != nil {
		return false, err
	}
	defer m.free()
	var yes C.int32_t
	err = x.use(func(p *C.hnsw_lite_index) C.hnsw_lite_status {
		return C.hnsw_lite_index_set_metadata(p, C.uint64_t(id), m.p, &yes)
	})
	return yes != 0, err
}

// SearchOptions are the options of a search in an Index; nil and the zero value are the defaults.
type SearchOptions struct {
	EF           int     `json:"-"`                       // beam width: wider finds more, and takes longer (0: 64)
	Threads      int     `json:"-"`                       // of SearchBatch (0: one per CPU)
	Filter       any     `json:"filter,omitempty"`        // {"lang": "en", "year": {"$gte": 2020}}
	TargetRecall float64 `json:"target_recall,omitempty"` // 0 to 1: chooses EF itself
	Strategy     string  `json:"strategy,omitempty"`      // "auto", "exact", "graph", "acorn"
	Probes       int     `json:"probes,omitempty"`        // lists searched, of an inverted file
	Diversity    float64 `json:"diversity,omitempty"`     // 0 to 1; not in SearchBatch
	Modifiers    any     `json:"modifiers,omitempty"`     // of scores, by metadata; not in SearchBatch
	TimeoutMS    float64 `json:"timeout_ms,omitempty"`    // the best results so far when it runs out
}

func (o *SearchOptions) text() (t text, ef, threads C.size_t, err error) {
	if o == nil {
		return
	}
	t, err = cJSON(o, "options")
	return t, C.size_t(max(o.EF, 0)), C.size_t(max(o.Threads, 0)), err
}

// Search finds the k nearest vectors, nearest first.
func (x *Index) Search(query []float32, k int, options *SearchOptions) ([]Hit, error) {
	o, ef, _, err := options.text()
	if err != nil {
		return nil, err
	}
	defer o.free()
	k = max(0, min(k, x.Len())) // (no larger arrays than there can be results)
	id, distance := make([]uint64, k), make([]float32, k)
	var n C.size_t
	err = x.use(func(p *C.hnsw_lite_index) C.hnsw_lite_status {
		return C.hnsw_lite_index_search(p, floats(query), C.size_t(len(query)), C.size_t(k), ef, o.p, ids(id), floats(distance), &n)
	})
	if err != nil {
		return nil, err
	}
	return hits(id, distance, int(n)), nil
}

func hits(id []uint64, distance []float32, n int) []Hit {
	out := make([]Hit, n)
	for i := range out {
		out[i] = Hit{id[i], distance[i]}
	}
	return out
}

// SearchBatch finds the k nearest of each query; the queries are one after another in queries.
func (x *Index) SearchBatch(queries []float32, k int, options *SearchOptions) ([][]Hit, error) {
	if len(queries)%x.dim != 0 {
		return nil, invalid("%d values are not whole queries of %d", len(queries), x.dim)
	}
	o, ef, threads, err := options.text()
	if err != nil {
		return nil, err
	}
	defer o.free()
	n := len(queries) / x.dim
	k = max(0, min(k, x.Len()))
	if k > 0 && n > math.MaxInt/8/k {
		return nil, invalid("too many results")
	}
	id, distance, counts := make([]uint64, n*k), make([]float32, n*k), make([]C.size_t, n)
	err = x.use(func(p *C.hnsw_lite_index) C.hnsw_lite_status {
		return C.hnsw_lite_index_search_batch(p, floats(queries), C.size_t(n), C.size_t(x.dim), C.size_t(k), ef, o.p, threads, ids(id), floats(distance), unsafe.SliceData(counts))
	})
	if err != nil {
		return nil, err
	}
	out := make([][]Hit, n)
	for q := range out {
		out[q] = hits(id[q*k:], distance[q*k:], int(counts[q]))
	}
	return out, nil
}

// Call runs an operation by name ("info", "remove_where", "compact", "checkpoint", ...) and
// reads its JSON result into result (which may be nil).
func (x *Index) Call(operation string, arguments, result any) error {
	return call(operation, arguments, result, func(op, args *C.char, out **C.char) error {
		return x.use(func(p *C.hnsw_lite_index) C.hnsw_lite_status { return C.hnsw_lite_index_call(p, op, args, out) })
	})
}

func call(operation string, arguments, result any, run func(op, args *C.char, out **C.char) error) error {
	op, err := cString(operation, "operation")
	if err != nil {
		return err
	}
	defer op.free()
	args, err := cJSON(arguments, "arguments")
	if err != nil {
		return err
	}
	defer args.free()
	var out *C.char
	if err := run(op.p, args.p, &out); err != nil {
		return err
	}
	s := taken(out)
	if result == nil {
		return nil
	}
	return decode(s, result)
}

// Observe counts what the index does from now on under name, for Metrics ("": stops).
// recallEvery: measures the recall of every Nth search (0: never).
func (x *Index) Observe(name string, recallEvery int) error {
	n, err := observedName(name)
	if err != nil {
		return err
	}
	defer n.free()
	return x.use(func(p *C.hnsw_lite_index) C.hnsw_lite_status {
		return C.hnsw_lite_index_observe(p, n.p, C.size_t(max(recallEvery, 0)))
	})
}

func observedName(name string) (text, error) {
	if name == "" {
		return text{}, nil
	}
	return cString(name, "name")
}
