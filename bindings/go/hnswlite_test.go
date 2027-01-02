package hnswlite

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"sync"
	"testing"
)

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

func ok(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func is(t *testing.T, err, kind error) {
	t.Helper()
	if !errors.Is(err, kind) {
		t.Fatalf("%v, not %v", err, kind)
	}
}

// line makes points on a line: vector i is (i, 1, 1, 1).
func line(n int) ([]uint64, []float32) {
	ids, vectors := make([]uint64, n), make([]float32, 0, 4*n)
	for i := range ids {
		ids[i] = uint64(i)
		vectors = append(vectors, float32(i), 1, 1, 1)
	}
	return ids, vectors
}

func idsOf(hits []Hit) string {
	out := ""
	for _, h := range hits {
		out += fmt.Sprint(h.ID, " ")
	}
	return out
}

func TestIndexes(t *testing.T) {
	ids, vectors := line(300)
	for _, kind := range []Kind{HNSW, Flat} {
		x := must(NewIndex(kind, 4, L2, nil))
		defer x.Close()
		metadata := make([]M, len(ids))
		for i := range metadata {
			metadata[i] = M{"even": i%2 == 0}
		}
		ok(t, x.AddBatch(ids, vectors, metadata, 2))
		if x.Len() != 300 || x.Dim() != 4 {
			t.Fatal(x.Len(), x.Dim())
		}
		q := []float32{41.2, 1, 1, 1}
		if got := idsOf(must(x.Search(q, 3, &SearchOptions{EF: 100}))); got != "41 42 40 " {
			t.Fatal(got)
		}
		if got := idsOf(must(x.Search(q, 2, &SearchOptions{Filter: M{"even": true}}))); got != "42 40 " {
			t.Fatal(got)
		}
		if len(must(x.Search(q, 0, nil))) != 0 || len(must(x.Search(q, -1, nil))) != 0 || len(must(x.Search(q, math.MaxInt, &SearchOptions{Strategy: "exact"}))) != 300 {
			t.Fatal("k")
		}
		batch := must(x.SearchBatch(vectors[:40], 2, &SearchOptions{Threads: 2}))
		for i, hits := range batch {
			if len(hits) != 2 || hits[0] != (Hit{uint64(i), 0}) {
				t.Fatal(i, hits)
			}
		}
		if len(batch) != 10 || len(must(x.SearchBatch(nil, 2, nil))) != 0 {
			t.Fatal(len(batch))
		}

		const big = math.MaxUint64
		ok(t, x.Add(big, []float32{.5, .5, .5, .5}, M{"name": "café", "large": int64(math.MaxInt64)}))
		if !must(x.Contains(big)) || must(x.Contains(1<<40)) || !reflect.DeepEqual(must(x.Vector(big)), []float32{.5, .5, .5, .5}) || must(x.Vector(1<<40)) != nil {
			t.Fatal("stored")
		}
		if m := must(x.Metadata(big)); m["name"] != "café" || m["large"] != json.Number("9223372036854775807") {
			t.Fatal(m)
		}
		if must(x.Metadata(1<<40)) != nil || !must(x.SetMetadata(big, M{"name": nil})) || must(x.SetMetadata(1<<40, M{})) {
			t.Fatal("metadata")
		}
		ok(t, x.Upsert(big, []float32{1, 1, 1, 1}, nil))
		if len(must(x.Metadata(big))) != 1 {
			t.Fatal("upsert keeps metadata")
		}
		ok(t, x.Upsert(big, []float32{1, 1, 1, 1}, struct {
			A int `json:"a"`
		}{7}))
		if m := must(x.Metadata(big)); len(m) != 1 || m["a"] != json.Number("7") {
			t.Fatal(m)
		}
		if !must(x.Remove(big)) || must(x.Remove(big)) {
			t.Fatal("removed")
		}
		var counted struct{ Count int }
		ok(t, x.Call("count_where", M{"filter": M{"even": false}}, &counted))
		var info struct {
			Vectors int
			Kind    string
		}
		ok(t, x.Call("info", nil, &info))
		if counted.Count != 150 || info.Vectors != 300 || info.Kind != map[Kind]string{HNSW: "hnsw", Flat: "flat"}[kind] {
			t.Fatal(counted, info)
		}
	}
}

func TestFailures(t *testing.T) {
	x := must(NewIndex(HNSW, 4, Cosine, M{"M": 8}))
	v := []float32{1, 2, 3, 4}
	ok(t, x.Add(1, v, nil))
	is(t, x.Add(1, v, nil), ErrInvalidArgument)
	is(t, x.Add(2, v[:3], nil), ErrInvalidArgument)
	is(t, x.Add(2, nil, nil), ErrInvalidArgument)
	is(t, x.Add(2, v, M{"a": M{}}), ErrInvalidArgument)
	is(t, x.Add(2, v, func() {}), ErrInvalidArgument)
	is(t, x.AddBatch([]uint64{5, 6}, make([]float32, 7), nil, 0), ErrInvalidArgument)
	is(t, x.AddBatch([]uint64{5, 6}, make([]float32, 4), nil, 0), ErrInvalidArgument)
	_, err := x.Search(v[:2], 1, nil)
	is(t, err, ErrInvalidArgument)
	_, err = x.SearchBatch(v[:3], 1, nil)
	is(t, err, ErrInvalidArgument)
	_, err = x.Search(v, 1, &SearchOptions{Filter: M{"a": M{"$near": 1}}})
	if is(t, err, ErrInvalidArgument); !strings.Contains(err.Error(), "$near") {
		t.Fatal(err)
	}
	var e *Error
	if !errors.As(x.Call("nonsense", nil, nil), &e) || !strings.Contains(e.Message, "nonsense") {
		t.Fatal(e)
	}
	is(t, x.Call("checkpoint", nil, nil), ErrNotPossible)
	is(t, x.Call("a\x00b", nil, nil), ErrInvalidArgument)
	for _, dim := range []int{0, -1} {
		_, err = NewIndex(HNSW, dim, L2, nil)
		is(t, err, ErrInvalidArgument)
	}
	_, err = NewIndex(HNSW, 4, L2, M{"m": 8})
	is(t, err, ErrInvalidArgument)
	junk := filepath.Join(t.TempDir(), "junk")
	ok(t, os.WriteFile(junk, make([]byte, 100), 0o600))
	_, err = LoadIndex(junk)
	is(t, err, ErrBadFile)
	_, err = LoadIndex(junk + "none")
	is(t, err, ErrFailed)
	_, err = LoadCollection(junk)
	is(t, err, ErrBadFile)
	_, err = NewCollection(M{"dimension": 3})
	is(t, err, ErrInvalidArgument)

	ok(t, x.Close())
	ok(t, x.Close())
	is(t, x.Add(9, v, nil), ErrClosed)
	_, err = x.Search(v, 1, nil)
	is(t, err, ErrClosed)
	if x.Len() != 0 {
		t.Fatal("closed")
	}
}

func TestFiles(t *testing.T) {
	dir := t.TempDir()
	ids, vectors := line(50)
	x := must(OpenIndex(filepath.Join(dir, "h"), HNSW, 4, L2, M{"durability": "synced"}))
	ok(t, x.AddBatch(ids, vectors, nil, 0))
	_, err := OpenIndex(filepath.Join(dir, "h"), HNSW, 4, L2, nil)
	is(t, err, ErrFailed) // in use
	ok(t, x.Save(filepath.Join(dir, "plain")))
	ok(t, x.SaveMapped(filepath.Join(dir, "mapped")))
	ok(t, x.Close())
	again := must(OpenIndex(filepath.Join(dir, "h"), HNSW, 4, L2, nil))
	plain, mapped := must(LoadIndex(filepath.Join(dir, "plain"))), must(OpenMapped(filepath.Join(dir, "mapped")))
	for _, y := range []*Index{again, plain, mapped} {
		if y.Len() != 50 || must(y.Search([]float32{7, 1, 1, 1}, 1, nil))[0].ID != 7 {
			t.Fatal(y.Len())
		}
	}
	_, err = mapped.Remove(7)
	is(t, err, ErrNotPossible)
	ok(t, again.Close())
	ok(t, mapped.Close())
}

func TestCollections(t *testing.T) {
	dir := t.TempDir()
	options := M{"dim": 2, "string_ids": true, "sparse": true, "ttl": M{}, "maintenance": "manual", "vectors": []M{{"name": "p", "dim": 2, "multi": true}}}
	c := must(OpenCollection(filepath.Join(dir, "c"), options))
	ok(t, c.Upsert(
		Document{Key: "a", Vector: []float32{1, 0}, Text: "red apple", Metadata: M{"n": 1, "tags": []string{"x"}}, Sparse: &Sparse{[]uint32{3}, []float32{1}}, Vectors: M{"p": [][]float32{{1, 0}, {0, 1}}}, ExpiresAt: "2999-01-01"},
		Document{Key: "b", Text: "grüner <Tee> & mehr"}))
	docs := must(c.Get("a", "zz", "b"))
	a := docs[0]
	if len(docs) != 3 || docs[1] != nil || docs[2].Text != "grüner <Tee> & mehr" || a.Key != "a" || a.Metadata["n"] != json.Number("1") || a.Sparse.Indices[0] != 3 || a.ExpiresAt == nil || len(a.Vectors["p"].([]any)) != 2 {
		t.Fatal(docs)
	}
	if named := must(c.Search(M{"vectors": M{"p": [][]float32{{1, 0}}}})); len(named) == 0 || named[0].Key != "a" || named[0].Vectors["p"].Rank != 1 {
		t.Fatal(named)
	}
	hits := must(c.Search(M{"text": "tee", "vector": []float32{1, 0}, "with_metadata": true, "with_text": true}))
	if len(hits) != 2 || hits[0].Score < hits[1].Score {
		t.Fatal(hits)
	}
	for _, h := range hits {
		if h.Key == "a" && (h.VectorRank != 1 || h.TextRank != 0 || h.Metadata["n"] != json.Number("1")) || h.Key == "b" && (h.TextRank != 1 || h.Text == "") {
			t.Fatal(h)
		}
	}
	if must(c.Count(nil)) != 2 || must(c.Count(M{"n": 1})) != 1 || must(c.Remove("b", "zz")) != 1 || must(c.Remove()) != 0 {
		t.Fatal("counts")
	}
	_, err := c.RemoveWhere(nil) // (a nil filter never means everything)
	is(t, err, ErrInvalidArgument)
	ok(t, c.Save(filepath.Join(dir, "file")))
	ok(t, c.Close())
	is(t, c.Upsert(), ErrClosed)
	c = must(OpenCollection(filepath.Join(dir, "c"), options))
	defer c.Close()
	if c.Len() != 1 || must(LoadCollection(filepath.Join(dir, "file"))).Len() != 1 || must(c.RemoveWhere(M{})) != 1 || c.Len() != 0 {
		t.Fatal(c.Len())
	}
}

func TestTenants(t *testing.T) {
	c := must(NewCollection(M{"dim": 2, "tenant_field": "org"}))
	defer c.Close()
	ok(t, c.Tenant("a").Upsert(Document{ID: 1, Vector: []float32{1, 0}}, Document{ID: 2, Vector: []float32{0, 1}}))
	ok(t, c.Tenant("b").Upsert(Document{ID: 3, Vector: []float32{1, 0}}))
	is(t, c.Upsert(Document{ID: 4, Vector: []float32{1, 0}}), ErrInvalidArgument)
	hits := must(c.Tenant("b").Search(M{"vector": []float32{1, 0}, "tenant": "a"})) // (cannot be talked into another's)
	if len(hits) != 1 || hits[0].ID != 3 || must(c.Tenant("a").Count(nil)) != 2 || must(c.Count(nil)) != 3 {
		t.Fatal(hits)
	}
	if must(c.Tenant("a").Get(uint64(3)))[0] != nil || must(c.Tenant("a").Remove(3)) != 0 || must(c.Tenant("a").RemoveWhere(M{})) != 2 || c.Len() != 1 {
		t.Fatal("tenants")
	}
}

func TestGoroutinesAndMetrics(t *testing.T) {
	x := must(NewIndex(HNSW, 4, L2, nil))
	ok(t, x.Observe("go", 0))
	var wait sync.WaitGroup
	for g := 0; g < 8; g++ {
		g := g
		wait.Add(1)
		go func() {
			defer wait.Done()
			for i := 0; i < 100; i++ {
				v := []float32{float32(g), float32(i), 0, 1}
				if err := x.Add(uint64(g*1000+i), v, nil); err != nil {
					t.Error(err)
				}
				if hits, err := x.Search(v, 1, nil); err != nil || hits[0].Distance != 0 {
					t.Error(hits, err)
				}
				if err := x.Call(fmt.Sprint("nope", g), nil, nil); err == nil || !strings.Contains(err.Error(), fmt.Sprint("nope", g)) {
					t.Error("another goroutine's error:", err)
				}
			}
		}()
	}
	wait.Wait()
	if x.Len() != 800 || !strings.Contains(must(Metrics()), `index="go"`) || Version() == "" {
		t.Fatal(x.Len())
	}
	ok(t, x.Observe("", 0))
	c := must(NewCollection(nil))
	ok(t, c.Observe("go-docs", 0))
	ok(t, c.Upsert(Document{ID: 1, Text: "a"}))
	if !strings.Contains(must(Metrics()), `index="go-docs"`) {
		t.Fatal("metrics")
	}
	// Closing while others still search: they finish, or are told.
	for g := 0; g < 4; g++ {
		wait.Add(1)
		go func() {
			defer wait.Done()
			for {
				if _, err := x.Search([]float32{1, 1, 0, 1}, 5, nil); err != nil {
					if !errors.Is(err, ErrClosed) {
						t.Error(err)
					}
					return
				}
			}
		}()
	}
	ok(t, x.Close())
	wait.Wait()
	// One that is forgotten is freed with the rest of the garbage.
	for i := 0; i < 50; i++ {
		_ = must(NewIndex(HNSW, 64, L2, nil)).Add(1, make([]float32, 64), nil)
		runtime.GC()
	}
}

func ExampleCollection() {
	docs, err := NewCollection(M{"dim": 3})
	if err != nil {
		panic(err)
	}
	defer docs.Close()
	_ = docs.Upsert(
		Document{ID: 1, Vector: []float32{0.9, 0.1, 0}, Text: "Wireless headphones", Metadata: M{"price": 199}},
		Document{ID: 2, Vector: []float32{0.8, 0.3, 0.1}, Text: "Wired studio headphones", Metadata: M{"price": 89}},
		Document{ID: 3, Vector: []float32{0, 0.2, 0.9}, Text: "Cast iron pan", Metadata: M{"price": 35}})
	hits, _ := docs.Search(M{"vector": []float32{1, 0.2, 0}, "text": "headphones", "filter": M{"price": M{"$lt": 150}}, "k": 1, "with_text": true})
	fmt.Println(hits[0].ID, hits[0].Text)
	// Output: 2 Wired studio headphones
}
