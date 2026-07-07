import numpy as np
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from tessera import CausalOracle, compute_ces, perturbation_grid, run_term, spearman

PRODUCTION = ["Il6", "Tnf", "Il1b"]
RESPONSE = ["Socs3", "Nfkbia", "Cxcl10"]
LEVELS = perturbation_grid(10)


def test_swapping_sender_receiver_flips_sign():
    """Forward and reverse are swapped -> a causal CES must change sign."""
    oracle = CausalOracle(sender=PRODUCTION, n_cells=80, seed=0)
    forward = run_term(oracle, PRODUCTION, RESPONSE, LEVELS).ces
    swapped = run_term(oracle, RESPONSE, PRODUCTION, LEVELS).ces
    assert forward > 0.5
    assert swapped < -0.5
    assert np.sign(forward) == -np.sign(swapped)


def test_permuting_levels_destroys_ces():
    """Breaking the level<->response association collapses CES to ~0."""
    res = run_term(
        CausalOracle(sender=PRODUCTION, n_cells=100, seed=0), PRODUCTION, RESPONSE, LEVELS
    )
    rng = np.random.default_rng(0)
    shuffled = compute_ces(rng.permutation(res.prop), res.fwd, res.rev)
    assert res.ces > 0.5
    assert abs(shuffled) < 0.15


def test_ces_invariant_under_monotone_response_rescale():
    """CES is rank-based -> a strictly increasing transform of responses leaves it unchanged."""
    res = run_term(
        CausalOracle(sender=PRODUCTION, n_cells=60, seed=3), PRODUCTION, RESPONSE, LEVELS
    )
    base = compute_ces(res.prop, res.fwd, res.rev)
    rescaled = compute_ces(res.prop, np.expm1(res.fwd), np.expm1(res.rev))
    assert base == rescaled


_finite = st.floats(min_value=-1000.0, max_value=1000.0, allow_nan=False, allow_infinity=False)


@settings(max_examples=40, deadline=None)
@given(st.lists(st.tuples(_finite, _finite), min_size=5, max_size=60))
def test_spearman_invariant_to_monotone_transform(pairs):
    x = np.array([p[0] for p in pairs], dtype=float)
    y = np.array([p[1] for p in pairs], dtype=float)
    assume(np.unique(x).size > 1 and np.unique(y).size > 1)
    tx = np.arctan(x)  # arctan is strictly increasing -> ranks preserved...
    # ...unless its saturation collapses far-apart x to the same float64 (e.g. arctan(-1000)
    # == arctan(-999.9999)), which *creates* ties and genuinely changes Spearman. Require the
    # transform to have preserved the rank structure before asserting invariance.
    assume(np.unique(tx).size == np.unique(x).size)
    r1 = spearman(x, y)
    r2 = spearman(tx, y)
    assert abs(r1 - r2) < 1e-9
