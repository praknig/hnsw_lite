#!/usr/bin/env python3
"""Measures searches from several threads, alone and while other threads write, for
hnsw-lite and other libraries in one process.

    pip install hnsw-lite-lib hnswlib faiss-cpu usearch voyager h5py matplotlib numpy
    python bench/python/concurrent_load.py                       # SIFT: 200,000 vectors, about 25 minutes
    python bench/python/concurrent_load.py --synthetic --duration 2 --repeat 1    # a quick look, no download

read scaling   1, 2, 4 and 8 threads search an index that does not change
mixed load     6 threads search while 2 threads add vectors, one at a time and in
               batches; hnsw-lite in memory and durable (Grouped and Synced)

Every library is measured in a process of its own with a freshly built index (one for all
thread counts of read scaling), and the median of --repeat runs is reported, for the mixed
load with the slowest and the fastest. All libraries use the
same M, ef_construction and ef, so recall@10 (measured before the load) is shown beside
the speed: it should be about equal. hnswlib must not be searched while it is added to,
so a lock of the caller's goes around every call; USearch, concurrent by design, is
measured with such a lock and without one. Durable hnsw-lite is left out with another --M or
--ef-construction than the defaults: open_durable() takes no graph settings in Python. Everything is called from Python,
whose own lock (the GIL) limits every library alike.

Results go to --out as concurrent-load.json, .md and two charts, which
publish_comparison.py publishes beside compare.py's. Exits with 1 if a run failed.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

import compare

NAME = "concurrent-load"
K = 10
READERS = [1, 2, 4, 8]
MIXED_READERS, MIXED_WRITERS = 6, 2
SCALING = ["hnsw-lite", "hnsw-lite-mmap", "hnswlib", "faiss-hnsw", "usearch", "voyager"]
MIXED = ["hnsw-lite", "hnsw-lite-grouped", "hnsw-lite-synced", "hnswlib-lock", "usearch-lock", "usearch"]
DURABLE = ("hnsw-lite-grouped", "hnsw-lite-synced")
LABELS = {"hnsw-lite": "hnsw-lite, in memory", "hnsw-lite-mmap": "hnsw-lite, open_mmap", "hnsw-lite-grouped": "hnsw-lite, durable (Grouped)",
          "hnsw-lite-synced": "hnsw-lite, durable (Synced)", "hnswlib-lock": "hnswlib + lock", "usearch-lock": "USearch + lock",
          "usearch": "USearch, no lock", "faiss-hnsw": "FAISS HNSW", "voyager": "Voyager"}


# ---------------------------------------------------------------- one measurement (a worker process)

def open_index(kind: str, x: np.ndarray, room: int, args, folder: str):
    """Builds the index; returns search(vector) -> ids and add(ids, vectors)."""
    n, dim, ids, threads = len(x), x.shape[1], np.arange(len(x), dtype=np.uint64), os.cpu_count() or 1
    lock = threading.Lock() if kind.endswith("-lock") else contextlib.nullcontext()
    if kind.startswith("hnsw-lite"):
        import hnsw_lite_lib as hl
        p = hl.HnswParams()
        p.M, p.ef_construction = args.M, args.ef_construction
        if kind in DURABLE:
            o = hl.DurableOptions()
            o.durability = hl.Durability.GROUPED if kind.endswith("grouped") else hl.Durability.SYNCED
            index = hl.HnswIndex.open_durable(os.path.join(folder, "durable"), dim, hl.Metric.L2, o)
        else:
            index = hl.HnswIndex(dim, hl.Metric.L2, p)
        index.add(ids, x)
        if kind == "hnsw-lite-mmap":
            path = os.path.join(folder, "index")
            index.save_mapped(path)
            index = hl.HnswIndex.open_mmap(path)
        return (lambda q: index.search(q, k=K, ef=args.ef)[0]), (lambda i, v: index.add(i, v, threads=1))
    if kind.startswith("hnswlib"):
        import hnswlib
        index = hnswlib.Index("l2", dim)
        index.init_index(n + room, M=args.M, ef_construction=args.ef_construction)
        index.add_items(x, ids, num_threads=threads)
        index.set_ef(args.ef)

        def search(q):
            with lock:
                return index.knn_query(q, K, num_threads=1)[0][0]

        def add(i, v):
            with lock:
                index.add_items(v, i, num_threads=1)
        return search, add
    if kind.startswith("usearch"):
        from usearch.index import Index
        index = Index(ndim=dim, metric="l2sq", dtype="f32", connectivity=args.M, expansion_add=args.ef_construction, expansion_search=args.ef)
        index.add(ids, x, threads=threads)

        def search(q):
            with lock:
                return index.search(q, K, threads=1).keys

        def add(i, v):
            with lock:
                index.add(i, v, threads=1)
        return search, add
    if kind == "faiss-hnsw":
        import faiss
        index = faiss.IndexHNSWFlat(dim, args.M)
        index.hnsw.efConstruction = args.ef_construction
        index.add(x)
        index.hnsw.efSearch = args.ef
        faiss.omp_set_num_threads(1)

        def search(q):
            if not getattr(faiss_thread, "ready", False):  # OpenMP's setting is per thread
                faiss.omp_set_num_threads(1)
                faiss_thread.ready = True
            return index.search(q[None, :], K)[1][0]
        return search, None
    import voyager
    index = voyager.Index(voyager.Space.Euclidean, num_dimensions=dim, M=args.M, ef_construction=args.ef_construction)
    index.add_items(x, num_threads=threads)
    return (lambda q: index.query(q, K, num_threads=1, query_ef=args.ef)[0]), None


faiss_thread = threading.local()


def run_load(search, add, queries, spare, first_id, readers, writers, batch, seconds):
    """Searches (and writes) from threads for `seconds`: searches a second, latencies, vectors written a second."""
    latencies, written, errors = [[] for _ in range(readers)], [0] * writers, []
    start = threading.Barrier(readers + writers + 1)
    clock = {}

    def guarded(body):
        def run(*a):
            start.wait()
            try:
                body(*a)
            except Exception as e:  # a failed thread fails the run
                errors.append(repr(e))
        return run

    @guarded
    def reader(r):
        out, i, n = latencies[r], r * 997, len(queries)
        while not clock:
            time.sleep(0)
        while (t := time.perf_counter()) < clock["end"]:
            search(queries[i % n])
            out.append(time.perf_counter() - t)
            i += 1

    @guarded
    def writer(w):
        mine = spare[w::writers]  # each writer's own vectors and IDs
        ids = np.arange(first_id + w, first_id + len(spare), writers, dtype=np.uint64)[: len(mine)]
        while not clock:
            time.sleep(0)
        at = 0
        while time.perf_counter() < clock["end"]:
            if at + batch > len(mine):
                raise RuntimeError("the writers ran out of vectors: raise --spare")
            add(ids[at:at + batch], mine[at:at + batch])
            at += batch
            written[w] = at

    threads = [threading.Thread(target=reader, args=(r,)) for r in range(readers)] + [threading.Thread(target=writer, args=(w,)) for w in range(writers)]
    for t in threads:
        t.start()
    start.wait()
    begin = time.perf_counter()
    clock["end"] = begin + seconds
    for t in threads:
        t.join()
    took = time.perf_counter() - begin  # a call under way at the end is finished, and counted in both
    if errors:
        raise RuntimeError("; ".join(errors[:3]))
    lat = np.concatenate([np.asarray(l) for l in latencies]) * 1000
    return {"qps": len(lat) / took, "p50_ms": float(np.percentile(lat, 50)), "p99_ms": float(np.percentile(lat, 99)), "writes": sum(written) / took}


def worker(args) -> list:
    data = np.load(args.data)
    x, queries, truth, spare = data["train"], data["test"], data["neighbors"], data["spare"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        search, add = open_index(args.kind, x, len(spare) if args.test == "mixed" else 0, args, folder)
        found = compare.recall(np.array([search(q) for q in queries]), truth)  # also the warm-up
        if args.test == "mixed":
            return [{"recall": found, **run_load(search, add, queries, spare, len(x), MIXED_READERS, MIXED_WRITERS, args.batch, args.duration)}]
        return [{"readers": r, "recall": found, **run_load(search, None, queries, spare, 0, r, 0, 0, args.duration)} for r in READERS]


# ---------------------------------------------------------------- data, runs, report

def prepare(args) -> Path:
    """Vectors to index, more to add during the mixed load, queries and their exact neighbors."""
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    total = args.vectors + args.spare
    if args.synthetic:
        rng = np.random.default_rng(42)
        centers = rng.normal(size=(1000, 128))
        make = lambda n: (centers[rng.integers(0, 1000, n)] + 0.5 * rng.normal(size=(n, 128))).astype(np.float32)  # noqa: E731
        train, test = make(total), make(args.queries)
    else:
        import h5py
        file = cache / f"{args.dataset}.hdf5"
        if not file.exists():
            compare.download(args.dataset, file, args.dataset_url)
        with h5py.File(file, "r") as f:
            if f.attrs["distance"] != "euclidean":
                raise SystemExit("concurrent_load.py needs a euclidean dataset")
            if len(f["train"]) < total:
                raise SystemExit(f"{args.dataset} has {len(f['train']):,} vectors; --vectors and --spare need {total:,}")
            train, test = np.asarray(f["train"][:total], dtype=np.float32), np.asarray(f["test"][:args.queries], dtype=np.float32)
    path = Path(args.out) / f"{NAME}.npz"
    base = train[: args.vectors]
    np.savez(path, train=base, spare=train[args.vectors:], test=test, neighbors=compare.exact_neighbors(base, test, "l2", K))
    return path


def measure(args, data: Path, kind: str, test: str, batch: int = 0) -> list | None:
    """One measurement in a process of its own; None (and a note) if it failed."""
    cmd = [sys.executable, __file__, "--worker", kind, "--data", str(data), "--test", test, "--batch", str(batch), "--duration", str(args.duration),
           "--M", str(args.M), "--ef-construction", str(args.ef_construction), "--ef", str(args.ef)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    print(f"  {kind}: failed ({(proc.stderr.strip().splitlines() or [f'exit code {proc.returncode}'])[-1]})", flush=True)
    return None


def middle(runs: list) -> dict:
    """The medians of several runs, with the range of the searches a second."""
    out = {k: float(np.median([r[k] for r in runs])) for k in runs[0]}
    return {**out, "qps_min": min(r["qps"] for r in runs), "qps_max": max(r["qps"] for r in runs)}


def label(kind: str) -> str:
    return LABELS.get(kind, kind)


def report(meta: dict, scaling: dict, mixed: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ours, others = "#1f5fd0", "#b4bac5"
    source = f"{meta['dataset']}, {meta['n']:,} vectors, {meta['cpu']}, {meta['threads']} threads, {meta['date']}"
    if scaling:
        fig, ax = plt.subplots(figsize=(10.5, 5))
        for kind, points in scaling.items():
            ax.plot([p["readers"] for p in points], [p["qps"] for p in points], **{**compare.style(kind), "label": "USearch" if kind == "usearch" else label(kind)})
        ax.set_xticks(READERS), ax.set_ylim(bottom=0), ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        ax.yaxis.set_major_formatter("{x:,.0f}")
        ax.set_xlabel(f"threads searching at once (the machine runs {meta['threads']})"), ax.set_ylabel("searches per second")
        ax.set_title("Searching from several threads (higher is better)", loc="left", fontweight="bold")
        fig.text(0.01, 0.01, source, fontsize=8, color="#555")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(out / f"{NAME}-read-scaling.png", dpi=130)
    if mixed:
        fig, axes = plt.subplots(len(mixed), 3, figsize=(14, 1.2 + 2.9 * len(mixed)), squeeze=False, sharey="row")
        for row, (batch, results) in zip(axes, mixed.items()):
            kinds = list(results)[::-1]
            how = "one vector at a time" if int(batch) == 1 else f"{int(batch)} vectors at a time"
            panels = (("qps", "Searches per second (higher is better)", 0), ("p99_ms", "99% of searches within, ms (lower is better)", 1),
                      ("writes", "Vectors added per second (higher is better)", 0))
            row[0].annotate(f"Writing {how}", (0, 1.16), xycoords="axes fraction", fontsize=12, fontweight="bold")
            for ax, (key, title, digits) in zip(row, panels):
                values = [results[k][key] for k in kinds]
                bars = ax.barh([label(k) for k in kinds], values, color=[ours if k.startswith("hnsw-lite") else others for k in kinds], height=0.66)
                ax.bar_label(bars, [f"{v:,.{digits}f}" for v in values], padding=4)
                ax.set_xlim(0, max(values) * 1.22), ax.set_title(title, loc="left", fontsize=10)
                ax.xaxis.set_major_locator(plt.MaxNLocator(4)), ax.xaxis.set_major_formatter("{x:,.0f}")
                ax.spines[["top", "right"]].set_visible(False), ax.tick_params(axis="y", length=0)
        fig.suptitle(f"{MIXED_READERS} threads searching while {MIXED_WRITERS} write", x=0.01, ha="left", fontsize=14, fontweight="bold")
        fig.text(0.01, 0.01, source, fontsize=8, color="#555")
        fig.tight_layout(rect=(0, 0.03, 1, 0.99))
        fig.savefig(out / f"{NAME}-mixed.png", dpi=130)
    plt.close("all")
    lines = [f"# {NAME}", "", f"The first {meta['n']:,} vectors of {meta['dataset']} ({meta['dim']} dimensions, l2); M {meta['M']}, ef_construction {meta['ef_construction']}, "
             f"ef {meta['ef']}; {meta['cpu']}, {meta['threads']} threads; {meta['duration']:g} s a measurement, median of {meta['repeat']} runs; {meta['date']}.", ""]
    if scaling:
        lines += ["Searches per second from several threads at once, on an index that does not change:", "",
                  "| Library | recall@10 | " + " | ".join(f"{r} thread" + ("s" if r > 1 else "") for r in READERS) + " |", "|---|---|" + "---|" * len(READERS)]
        lines += [f"| {'USearch' if k == 'usearch' else label(k)} | {p[0]['recall']:.3f} | " + " | ".join(f"{q['qps']:,.0f}" for q in p) + " |" for k, p in scaling.items()] + [""]
    for batch, results in mixed.items():
        how = "one at a time" if int(batch) == 1 else f"{int(batch)} at a time"
        lines += [f"{MIXED_READERS} threads searching while {MIXED_WRITERS} threads add vectors, {how}:", "",
                  "| Library | recall@10 before | searches/s | range | p50 (ms) | p99 (ms) | vectors added/s |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {label(k)} | {r['recall']:.3f} | {r['qps']:,.0f} | {r['qps_min']:,.0f} to {r['qps_max']:,.0f} | {r['p50_ms']:.2f} | {r['p99_ms']:.2f} | {r['writes']:,.0f} |" for k, r in results.items()] + [""]
    lines += ["The threads share the processor, so a library that adds fewer vectors has more time left for searches: read the two together. "
              "\"+ lock\": every call goes through a lock of the caller's. "
              "\"Grouped\" and \"Synced\" are hnsw-lite writing every change to a log; only Synced keeps every acknowledged change after a power loss.", "",
              "Versions: " + ", ".join(f"{k} {v}" for k, v in meta["versions"].items() if v != "not installed") + f"; Python {meta['python']}.", ""]
    (out / f"{NAME}.md").write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="sift-128-euclidean", help="a euclidean ann-benchmarks dataset")
    ap.add_argument("--synthetic", action="store_true", help="clustered random vectors instead (no download)")
    ap.add_argument("--vectors", type=int, default=200_000, help="vectors indexed before the load")
    ap.add_argument("--spare", type=int, default=600_000, help="vectors kept to add during the mixed load")
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--duration", type=float, default=5, help="seconds per measurement")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 100], help="vectors per write in the mixed load")
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--ef-construction", type=int, default=200)
    ap.add_argument("--ef", type=int, default=64)
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/hnsw-lite-bench"))
    ap.add_argument("--dataset-url", default=os.environ.get("HNSW_BENCH_DATASET_URL"), help="a mirror, as for compare.py")
    ap.add_argument("--out", default="bench-results")
    for hidden in ("--data", "--test"):
        ap.add_argument(hidden, help=argparse.SUPPRESS)
    ap.add_argument("--worker", dest="kind", help=argparse.SUPPRESS)
    ap.add_argument("--batch", type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.kind:
        print("RESULT " + json.dumps(worker(args)), flush=True)
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = prepare(args)
    meta = {"dataset": "clustered random data" if args.synthetic else args.dataset, "n": args.vectors, "dim": int(np.load(data)["train"].shape[1]), "M": args.M,
            "ef_construction": args.ef_construction, "ef": args.ef, "duration": args.duration, "repeat": args.repeat, "threads": os.cpu_count(),
            "cpu": compare.cpu_name(), "python": platform.python_version(), "date": time.strftime("%Y-%m-%d"), "versions": compare.library_versions()}
    failed = []
    mixed_kinds = MIXED
    if (args.M, args.ef_construction) != (ap.get_default("M"), ap.get_default("ef_construction")):
        mixed_kinds = [k for k in MIXED if k not in DURABLE]
        print("not measured: durable hnsw-lite (open_durable() takes no graph settings in Python, so its M and ef_construction are always the defaults)", flush=True)
    tests = [("scaling", kind, 0) for kind in SCALING] + [("mixed", kind, batch) for batch in args.batches for kind in mixed_kinds]
    runs: dict = {t: [] for t in tests}
    try:
        for round_ in range(args.repeat):  # round by round, so a slow spell of the machine touches every library
            for test, kind, batch in tests:
                got = measure(args, data, kind, test, batch)
                if got is None:
                    failed.append(f"{kind} ({test})")
                    continue
                runs[test, kind, batch].append(got)
                best = max(got, key=lambda r: r["qps"])
                print(f"round {round_ + 1}: {test:7s} {'batch ' + str(batch) if batch else '':9s} {kind:18s} {best['qps']:9,.0f} searches/s, p99 {best['p99_ms']:7.2f} ms, {best['writes']:7,.0f} added/s", flush=True)
    finally:
        data.unlink(missing_ok=True)
    scaling = {k: [middle([r[i] for r in got]) for i in range(len(READERS))] for (t, k, _), got in runs.items() if t == "scaling" and got}
    mixed = {str(b): {k: middle([r[0] for r in got]) for (t, k, b2), got in runs.items() if t == "mixed" and b2 == b and got} for b in args.batches}
    mixed = {b: r for b, r in mixed.items() if r}
    if not scaling and not mixed:
        raise SystemExit("every measurement failed")
    (out / f"{NAME}.json").write_text(json.dumps({"meta": meta, "scaling": scaling, "mixed": mixed, "failed": failed}, indent=1))
    report(meta, scaling, mixed, out)
    print((out / f"{NAME}.md").read_text())
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
