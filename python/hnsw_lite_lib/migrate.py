"""One-command CLI to migrate existing Faiss, hnswlib, or ChromaDB indexes to hnsw-lite.

Examples::

    hnsw-lite-migrate hnswlib old.bin out.hnsw --space cosine
    hnsw-lite-migrate hnswlib old.bin out.hnswm --space l2 --mmap
    hnsw-lite-migrate faiss faiss.index out.hnsw --M 16 --ef-construction 200
    hnsw-lite-migrate chroma ./chroma_db my_collection ./out_durable_dir
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence

from . import Metric, importers

_METRICS = {
    "l2": Metric.L2,
    "euclidean": Metric.L2,
    "cosine": Metric.COSINE,
    "ip": Metric.INNER_PRODUCT,
    "inner_product": Metric.INNER_PRODUCT,
    "dot": Metric.INNER_PRODUCT,
    "l1": Metric.L1,
    "manhattan": Metric.L1,
    "hamming": Metric.HAMMING,
}


def _parse_metric(name: Optional[str]) -> Optional[Metric]:
    if name is None:
        return None
    key = name.lower()
    if key not in _METRICS:
        raise ValueError(f"Unknown metric {name!r}; expected one of {sorted(_METRICS)}")
    return _METRICS[key]


def _save_index(idx, output: str, mmap: bool) -> None:
    if mmap:
        idx.save_mapped(output)
    else:
        idx.save(output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hnsw-lite-migrate",
        description="Convert existing hnswlib, Faiss, or ChromaDB indexes to hnsw-lite format.",
    )
    sub = parser.add_subparsers(dest="source", required=True)

    p_hl = sub.add_parser("hnswlib", help="Migrate an hnswlib saved index file")
    p_hl.add_argument("input", help="Path to hnswlib index file")
    p_hl.add_argument("output", help="Destination path (.hnsw or .hnswm with --mmap)")
    p_hl.add_argument("--space", required=True, choices=["l2", "cosine", "ip"], help="hnswlib space name")
    p_hl.add_argument("--M", type=int, default=None, help="Override HNSW M (defaults to file header M)")
    p_hl.add_argument("--ef-construction", type=int, default=None, help="Override ef_construction")
    p_hl.add_argument("--mmap", action="store_true", help="Write zero-copy v4 mmap file (save_mapped)")

    p_f = sub.add_parser("faiss", help="Migrate a Faiss saved index file (requires faiss installed)")
    p_f.add_argument("input", help="Path to Faiss index file")
    p_f.add_argument("output", help="Destination path (.hnsw or .hnswm with --mmap)")
    p_f.add_argument("--metric", default=None, help="Override metric (l2, cosine, ip, l1)")
    p_f.add_argument("--M", type=int, default=16, help="HNSW M parameter (default: 16)")
    p_f.add_argument("--ef-construction", type=int, default=200, help="HNSW ef_construction (default: 200)")
    p_f.add_argument("--mmap", action="store_true", help="Write zero-copy v4 mmap file (save_mapped)")

    p_c = sub.add_parser("chroma", help="Migrate a persistent ChromaDB collection (requires chromadb installed)")
    p_c.add_argument("chroma_dir", help="Path to ChromaDB PersistentClient directory")
    p_c.add_argument("collection", help="Chroma collection name")
    p_c.add_argument("output_dir", help="Destination durable hnsw-lite Collection directory")
    p_c.add_argument("--mixed-as-text", action="store_true",
                     help="Store metadata fields that hold different types in different documents as text (default: refuse them)")
    p_c.add_argument("--batch", type=int, default=1000, help="Migration batch size (default: 1000)")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """0, or 1 after one line on stderr saying what is wrong."""
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except Exception as e:
        reason = " ".join(str(e).split()) or type(e).__name__
        print(f"hnsw-lite-migrate: {reason}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace) -> int:
    source = args.chroma_dir if args.source == "chroma" else args.input
    if not os.path.exists(source):
        raise FileNotFoundError(f"{source}: no such file or directory")

    if args.source == "hnswlib":
        idx = importers.from_hnswlib(
            args.input,
            args.space,
            M=args.M,
            ef_construction=args.ef_construction,
        )
        _save_index(idx, args.output, args.mmap)
        print(f"Migrated {len(idx)} vectors (dim={idx.dim}) from hnswlib -> {args.output}")
        return 0

    if args.source == "faiss":
        idx = importers.from_faiss(
            args.input,
            metric=_parse_metric(args.metric),
            M=args.M,
            ef_construction=args.ef_construction,
        )
        _save_index(idx, args.output, args.mmap)
        print(f"Migrated {len(idx)} vectors (dim={idx.dim}) from Faiss -> {args.output}")
        return 0

    if args.source == "chroma":
        try:
            import chromadb as _real_chroma
        except ImportError as exc:
            raise ImportError("chromadb must be installed to migrate a ChromaDB directory: pip install chromadb") from exc
        if not os.path.isfile(os.path.join(args.chroma_dir, "chroma.sqlite3")):  # (the client would make a new one there)
            raise ValueError(f"{args.chroma_dir}: not a ChromaDB directory (it has no chroma.sqlite3)")
        client = _real_chroma.PersistentClient(path=args.chroma_dir)
        src_col = client.get_collection(args.collection)
        dst_col = importers.from_chroma(src_col, batch=args.batch, path=args.output_dir,
                                        mixed="text" if args.mixed_as_text else "error")
        count = len(dst_col)
        dst_col.close()
        print(f"Migrated {count} documents from Chroma '{args.collection}' -> {args.output_dir}")
        return 0

    raise ValueError(f"Unknown source: {args.source}")


if __name__ == "__main__":
    raise SystemExit(main())
