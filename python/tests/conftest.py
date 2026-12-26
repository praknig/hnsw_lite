"""HNSW_LITE_NO_SKIPS=1: a skipped test fails. For the CI job that has every library the
compatible modules are compared with, so that a comparison cannot quietly stop running."""
import os

import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.skipped and os.environ.get("HNSW_LITE_NO_SKIPS") == "1":
        report.outcome = "failed"
        report.longrepr = f"skipped, with HNSW_LITE_NO_SKIPS=1: {report.longrepr}"


@pytest.fixture(autouse=True)
def no_collections_left_in_memory():
    """The in-memory clients of the chromadb module share their collections, as ChromaDB's do."""
    from hnsw_lite_lib import chromadb
    yield
    for name in chromadb._MEMORY.names():
        chromadb._MEMORY.delete(name)
