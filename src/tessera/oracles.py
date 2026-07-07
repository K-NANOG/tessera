"""Synthetic oracle models.

These fabricate normalized responses with no data and no real model, so the whole harness --
CES, calibration, aggregation -- can be exercised and validated end to end. A causal oracle
responds to the perturbed *sender* set and stays flat in reverse (CES > 0); an anti-causal one
inverts that (CES < 0); random and neutral oracles carry no directional signal (CES ~ 0).

A causal/anti-causal oracle must be told which set is the true sender (so the forward/reverse
asymmetry is grounded), via ``sender=`` (one list), ``senders=`` (many), or ``.for_benchmark``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

import numpy as np


def _norm_set(genes: Sequence[str]) -> frozenset[str]:
    return frozenset(g.upper() for g in genes)


class _OracleBase:
    """Shared machinery: deterministic per-call RNG + a level-driven response generator."""

    _REQUIRE_SENDER = False

    def __init__(
        self,
        sender: Sequence[str] | None = None,
        senders: Iterable[Sequence[str]] | None = None,
        effect: float = 1.0,
        noise: float = 0.05,
        n_cells: int = 200,
        seed: int = 0,
    ) -> None:
        self.effect = float(effect)
        self.noise = float(noise)
        self.n_cells = int(n_cells)
        self.seed = int(seed)
        s: set[frozenset[str]] = set()
        if sender is not None:
            s.add(_norm_set(sender))
        if senders is not None:
            for gs in senders:
                s.add(_norm_set(gs))
        self._senders = s
        if type(self)._REQUIRE_SENDER and not self._senders:
            raise ValueError(
                f"{type(self).__name__} needs the true sender set; pass sender=, senders=, "
                "or build it with .for_benchmark(bench)."
            )

    @classmethod
    def for_benchmark(cls, bench, **kwargs):
        """Build an oracle whose sender sets are every production set in ``bench``."""
        senders = [bench.pairs(t)[0] for t in bench.terms]
        return cls(senders=senders, **kwargs)

    def _is_sender(self, perturbed_genes: Sequence[str]) -> bool:
        return _norm_set(perturbed_genes) in self._senders

    def _rng(self, perturbed: Sequence[str], measured: Sequence[str]) -> np.random.Generator:
        key = "|".join(sorted(perturbed)) + "||" + "|".join(sorted(measured))
        h = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "big")
        return np.random.default_rng((h ^ (self.seed * 0x9E3779B97F4A7C15)) % (2**64))

    def _slope(self, perturbed_genes: Sequence[str]) -> float:
        """Per-direction slope of the response in log10(level). Overridden by subclasses."""
        return 0.0

    def predict_normalized_response(
        self,
        perturbed_genes: list[str],
        measured_genes: list[str],
        levels: np.ndarray,
    ) -> np.ndarray:
        levels = np.asarray(levels, dtype=float).ravel()
        drive = np.log10(levels)  # in [0, 1] over the [1, 10] grid
        rng = self._rng(perturbed_genes, measured_genes)
        slope = self._slope(perturbed_genes)
        resp = 1.0 + slope * drive[None, :]
        resp = resp + rng.normal(0.0, self.noise, size=(self.n_cells, levels.size))
        return np.clip(resp, 0.0, None)


class CausalOracle(_OracleBase):
    """Responds to the perturbed sender (forward rises with level), flat in reverse -> CES > 0."""

    _REQUIRE_SENDER = True

    def _slope(self, perturbed_genes: Sequence[str]) -> float:
        return self.effect if self._is_sender(perturbed_genes) else 0.0


class AntiCausalOracle(_OracleBase):
    """Forward response *falls* with level for the sender, flat in reverse -> CES < 0."""

    _REQUIRE_SENDER = True

    def _slope(self, perturbed_genes: Sequence[str]) -> float:
        return -self.effect if self._is_sender(perturbed_genes) else 0.0


class RandomOracle(_OracleBase):
    """No level dependence in either direction; pure noise -> CES ~ 0."""

    def __init__(self, noise: float = 0.5, n_cells: int = 200, seed: int = 0) -> None:
        super().__init__(noise=noise, n_cells=n_cells, seed=seed)

    def _slope(self, perturbed_genes: Sequence[str]) -> float:
        return 0.0


class NeutralOracle(_OracleBase):
    """A perfectly flat predictor (response == 1 everywhere) -> CES == 0 exactly."""

    def __init__(self, n_cells: int = 200) -> None:
        super().__init__(n_cells=n_cells)

    def predict_normalized_response(
        self,
        perturbed_genes: list[str],
        measured_genes: list[str],
        levels: np.ndarray,
    ) -> np.ndarray:
        levels = np.asarray(levels, dtype=float).ravel()
        return np.ones((self.n_cells, levels.size), dtype=float)


class CelltypeLocalizedOracle(_OracleBase):
    """Causal forward response **only** for cells of one receiver celltype; flat for all others.

    The ground truth for the cell-type-resolved path (Phase 4): when scored by
    :func:`tessera.ces.celltype_ces` / ``run_*_celltype``, the enrichment must localize to
    ``target_celltype`` (CES > 0) and read ~0 for every other cell type — the cell-type analogue
    of the transcript-count-matched neutral control. Exposes :attr:`celltypes`, the per-cell
    receiver labels aligned to the response rows, to feed straight into the celltype scorers.

    Like the causal/anti oracles it must know the true sender set (``sender=`` / ``senders=`` /
    :meth:`for_benchmark`) so the forward/reverse asymmetry is grounded.
    """

    _REQUIRE_SENDER = True

    def __init__(
        self,
        target_celltype: str,
        celltypes: Sequence[str] | None = None,
        n_cells_per_type: int = 80,
        celltype_names: Sequence[str] = ("A", "B", "C"),
        effect: float = 1.0,
        noise: float = 0.05,
        seed: int = 0,
        sender: Sequence[str] | None = None,
        senders: Iterable[Sequence[str]] | None = None,
    ) -> None:
        if celltypes is None:
            celltypes = np.repeat(np.asarray(list(celltype_names), dtype=object), n_cells_per_type)
        self.celltypes = np.asarray(celltypes, dtype=object).ravel()
        super().__init__(
            sender=sender, senders=senders, effect=effect, noise=noise,
            n_cells=int(self.celltypes.size), seed=seed,
        )
        self.target_celltype = str(target_celltype)
        if not np.any(self.celltypes == self.target_celltype):
            raise ValueError(
                f"target_celltype {target_celltype!r} not among labels "
                f"{sorted(set(self.celltypes.tolist()))}"
            )

    def predict_normalized_response(
        self,
        perturbed_genes: list[str],
        measured_genes: list[str],
        levels: np.ndarray,
    ) -> np.ndarray:
        levels = np.asarray(levels, dtype=float).ravel()
        drive = np.log10(levels)  # in [0, 1] over the [1, 10] grid
        rng = self._rng(perturbed_genes, measured_genes)
        slope = self.effect if self._is_sender(perturbed_genes) else 0.0
        # only the target celltype's cells carry the causal slope; the rest stay flat
        cell_slope = np.where(self.celltypes == self.target_celltype, slope, 0.0)[:, None]
        resp = 1.0 + cell_slope * drive[None, :]
        resp = resp + rng.normal(0.0, self.noise, size=(self.n_cells, levels.size))
        return np.clip(resp, 0.0, None)
