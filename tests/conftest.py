import os
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def bench_path() -> str:
    """Resolve a CausalInteractionBench clone, or skip data-dependent tests."""
    env = os.environ.get("TESSERA_DATA")
    if env and Path(env, "pairs").is_dir():
        return env
    sibling = Path(__file__).resolve().parents[2] / "CausalInteractionBench"
    if (sibling / "pairs").is_dir():
        return str(sibling)
    pytest.skip("CausalInteractionBench not available; set TESSERA_DATA")


@pytest.fixture(scope="session")
def go_data_path() -> str:
    """Resolve the pinned GO data dir (go-basic.obo + mgi.gaf), or skip."""
    env = os.environ.get("TESSERA_GO_DATA")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.append(Path(__file__).resolve().parents[1] / "data" / "go")
    for cand in candidates:
        if (cand / "go-basic.obo").is_file() and (cand / "mgi.gaf").is_file():
            return str(cand)
    pytest.skip("GO data not available; set TESSERA_GO_DATA to a dir with go-basic.obo+mgi.gaf")
