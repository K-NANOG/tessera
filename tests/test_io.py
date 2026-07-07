import pytest

from tessera import Benchmark, list_terms, load_go_map, load_pairs


def test_lists_133_terms(bench_path):
    terms = list_terms(bench_path)
    assert len(terms) == 133
    assert terms == sorted(terms)
    assert "cytokine" in terms


def test_load_pairs_uppercased_nonempty(bench_path):
    prod, resp = load_pairs("cytokine", bench_path)
    assert prod and resp
    assert all(g == g.upper() for g in prod)
    assert all(g == g.upper() for g in resp)


def test_load_pairs_no_uppercase(bench_path):
    prod, _ = load_pairs("cytokine", bench_path, uppercase=False)
    # the raw symbols are mixed-case (e.g. Il6), so at least one differs from its upper form
    assert any(g != g.upper() for g in prod)


def test_unknown_term_raises(bench_path):
    with pytest.raises(KeyError):
        load_pairs("definitely_not_a_real_term", bench_path)


def test_go_map(bench_path):
    go = load_go_map(bench_path)
    assert {"production", "response"} <= set(go.columns)
    assert all(isinstance(v, list) for v in go["production"])
    assert any(len(v) > 0 for v in go["production"])


def test_benchmark_handle(bench_path):
    bench = Benchmark(bench_path)
    assert len(bench.terms) == 133
    prod, resp = bench.pairs("cytokine")
    assert prod and resp


def test_benchmark_missing_path_errors():
    with pytest.raises(FileNotFoundError):
        Benchmark("/nonexistent/path/to/bench")
