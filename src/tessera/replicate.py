"""Recovering the biological replicate label for each scored cell.

The spatially-valid interval in :mod:`tessera.calibration` is generic in its cluster label: it
takes whatever per-cell grouping you hand it and derives the standard error from the spread
*between* groups. Which grouping you hand it is the scientific question, and the two candidates
are not equivalent.

``SpatialPropAdapter`` exposes ``center_regions`` because the built graphs carry a ``region``
attribute. They do not carry the animal: the dataset builder subsets cells by ``mouse_id`` to
choose which cells enter a sample, then stores only ``region``, ``age``, ``condition`` and the
originating cell barcode on each subgraph. So the animal is not *absent* from a built dataset,
it is one join away -- the barcode in ``original_cell_id`` indexes straight back into the source
``AnnData.obs``, where ``mouse_id`` lives. This module does that join, so animal-as-replicate
runs against datasets that are already on disk, with no change to the dataset builder and no
rebuild.

Why it matters rather than being a relabelling: in the aging-coronal test split the design is
*crossed*, four animals by four regions, with every region sampled in every animal. Clustering on
region alone therefore leaves the between-animal variance in the residual (and clustering on
animal alone leaves the between-region variance there). :func:`tessera.crossed_ces_inference`
is the estimator for that design; this module supplies the labels it needs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

__all__ = ["labels_from_obs", "obs_column_from_h5ad", "crossing_table"]


def labels_from_obs(
    cell_ids: Sequence,
    obs_labels: Mapping,
    *,
    missing: str = "raise",
) -> np.ndarray:
    """Map per-cell barcodes to replicate labels through a barcode -> label mapping.

    Parameters
    ----------
    cell_ids
        Per-cell barcodes, in the row order the scorer stacks them
        (``SpatialPropAdapter.center_cell_ids``).
    obs_labels
        Mapping from barcode to label, e.g. ``AnnData.obs["mouse_id"]`` (a pandas Series is a
        Mapping over its index) or the dict returned by :func:`obs_column_from_h5ad`.
    missing
        ``"raise"`` (default) to fail on a barcode absent from the mapping, ``"none"`` to emit
        ``None`` for it. Silent misalignment of replicate labels would corrupt every downstream
        interval, so the default refuses to guess.

    Returns
    -------
    Object array of labels, aligned elementwise to ``cell_ids``.
    """
    if missing not in {"raise", "none"}:
        raise ValueError(f"missing must be 'raise' or 'none', got {missing!r}")
    out: list = []
    absent: list = []
    for cid in cell_ids:
        key = cid if cid in obs_labels else str(cid)
        if key in obs_labels:
            out.append(obs_labels[key])
        else:
            absent.append(cid)
            out.append(None)
    if absent and missing == "raise":
        head = ", ".join(repr(a) for a in absent[:5])
        raise KeyError(
            f"{len(absent)} of {len(out)} cell ids absent from the label mapping (e.g. {head}). "
            "Check that the mapping comes from the same AnnData the graphs were built from."
        )
    return np.asarray(out, dtype=object)


def obs_column_from_h5ad(path, column: str) -> dict:
    """Read one ``obs`` column of an ``.h5ad`` as a ``{barcode: value}`` dict.

    A convenience so recovering the animal does not require loading the expression matrix, which
    for the aging-coronal MERFISH is 1.45M cells wide. Reads the categorical codes directly.
    Requires ``h5py``, which comes with the ``[spatialprop]`` extra rather than the core install:
    anyone holding built graphs already has it.
    """
    try:
        import h5py
    except ModuleNotFoundError as exc:  # pragma: no cover - environment-dependent
        raise ModuleNotFoundError(
            "obs_column_from_h5ad needs h5py (install the [spatialprop] extra), or pass "
            "AnnData.obs[column] to labels_from_obs directly."
        ) from exc

    def _decode(arr) -> np.ndarray:
        return np.asarray([x.decode() if isinstance(x, bytes) else x for x in arr], dtype=object)

    with h5py.File(path, "r") as f:
        obs = f["obs"]
        if column not in obs:
            raise KeyError(f"{column!r} not in obs; available: {sorted(obs.keys())}")
        index_key = obs.attrs.get("_index", "_index")
        if isinstance(index_key, bytes):
            index_key = index_key.decode()
        barcodes = _decode(obs[index_key][:])
        node = obs[column]
        if isinstance(node, h5py.Group):  # categorical: codes + categories
            categories = _decode(node["categories"][:])
            values = categories[node["codes"][:]]
        else:
            values = _decode(node[:])
    return dict(zip(barcodes, values, strict=True))


def crossing_table(a: Sequence, b: Sequence) -> tuple[list, list, np.ndarray]:
    """Cell counts for every ``(a, b)`` label pair: the design of the replicate structure.

    Returns ``(a_levels, b_levels, counts)`` with ``counts[i, j]`` the number of cells at
    ``a_levels[i]`` and ``b_levels[j]``. Read it before choosing an estimator: a table with no
    zeros is crossed (use :func:`tessera.crossed_ces_inference`, since clustering on either
    factor alone leaves the other's variance in the residual); a table where each row has one
    non-zero column is nested (the outer factor is the replicate, and a one-way cluster interval
    on it is correct).
    """
    a = np.asarray(a, dtype=object).ravel()
    b = np.asarray(b, dtype=object).ravel()
    if a.size != b.size:
        raise ValueError(f"length mismatch: a={a.size}, b={b.size}")
    a_levels = _stable_unique(a)
    b_levels = _stable_unique(b)
    ai = {lab: i for i, lab in enumerate(a_levels)}
    bi = {lab: j for j, lab in enumerate(b_levels)}
    counts = np.zeros((len(a_levels), len(b_levels)), dtype=int)
    for av, bv in zip(a, b, strict=True):
        counts[ai[av], bi[bv]] += 1
    return a_levels, b_levels, counts


def _stable_unique(values: np.ndarray) -> list:
    seen: dict = {}
    for v in values:
        if v not in seen:
            seen[v] = None
    return list(seen)
