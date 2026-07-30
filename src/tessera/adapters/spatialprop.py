"""SpatialProp adapter, drives Sun/Buendia's spatial GNN through the CES protocol.

This is the single integration point between ``tessera`` (the model-agnostic CES
harness) and ``spatial_gnn`` (the SpatialProp reference model, ``abuendia/spatial-prop``).
It implements :class:`tessera.ces.PerturbationModel` by *reusing* SpatialProp's own
``predict`` / ``temper`` / ``perturb_by_multiplier``, none of the GIN, the SparseRenorm
tempering, or the spatial-graph construction is reimplemented here (reimplementing them
would shift the CES away from the published value).

**Faithfulness note, raw vs log1p gene-set sums.** SpatialProp's repo carries two
conventions: ``metric_utils.get_gene_set_sum_of_log1p`` (used only for *plotting*) and the
actual scoring path in ``scripts/run_go_causal_eval.py``, which sums the **raw** expression
(``torch.sum(actual[bi, idx])``, no log1p). The published mean CES ≈ 0.094 comes from the
*raw* path, so this adapter sums raw by default (``log1p=False``), and the harness's own
``response.gene_set_sum`` now also defaults to raw, both paths agree with the scoring
convention; ``log1p=True`` reproduces the plotting helper only.

The adapter holds the model plus the test graphs and, per interaction, computes for every
center cell and every perturbation level::

    normalized_response = Σ(measured set, tempered-perturbed) / Σ(measured set, true-unperturbed)

exactly mirroring ``run_go_causal_eval.go_causal_interaction``. The harness then takes the
forward/reverse contrast, the validity gate, calibration, and aggregation.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

# SpatialProp (the cloned ``spatial_gnn`` package), reused verbatim, never reimplemented.
from spatial_gnn.models.gnn_model import GNN
from spatial_gnn.utils.perturbation_utils import perturb_by_multiplier, predict, temper


def _gene_lookup(gene_names: Sequence[str]) -> dict[str, int]:
    """First-occurrence, upper-cased name -> column index (matches ``response._gene_indices``)."""
    lookup: dict[str, int] = {}
    for i, name in enumerate(gene_names):
        key = str(name).upper()
        if key not in lookup:
            lookup[key] = i
    return lookup


def _extract_per_graph(data, attr_name: str, n_graphs: int) -> list:
    """Per-graph string values from a batched ``Data.<attr_name>`` (center_celltype, region, ...).

    SpatialProp stores per-subgraph fields as array-likes whose ``[0]`` is the string (cf.
    ``trainers.py`` ``item[0]``); batched, the attribute is a length-n_graphs list of those items.
    Falls back to ``None`` labels if the attribute is absent (e.g. a hand-built test graph).
    """
    attr = getattr(data, attr_name, None)
    if attr is None:
        return [None] * n_graphs
    out: list = []
    for item in attr:
        if isinstance(item, str):
            out.append(item)
        else:
            try:
                out.append(str(item[0]))
            except (TypeError, IndexError, KeyError):
                out.append(str(item))
    if len(out) != n_graphs:  # defensive: never silently misalign rows
        raise ValueError(f"{attr_name} length {len(out)} != n_graphs {n_graphs} in a batch")
    return out


def _extract_center_celltypes(data, n_graphs: int) -> list:
    """Per-graph center (receiver) cell-type strings (kept for the existing API)."""
    return _extract_per_graph(data, "center_celltype", n_graphs)


class SpatialPropAdapter:
    """Adapt a trained SpatialProp GIN to ``PerturbationModel.predict_normalized_response``.

    Parameters
    ----------
    model : torch.nn.Module
        A SpatialProp ``GNN`` (``pool="center"``, ``output_dim == n_genes``). Trained for a
        real reproduction; a randomly-initialised net is fine for plumbing tests.
    loader : iterable of torch_geometric ``Batch``
        Test graphs, **deterministically ordered** (build with ``shuffle=False``) so the
        per-cell rows align across perturbation levels and across forward/reverse calls.
    gene_names : sequence of str
        Column labels of the model's gene axis (upper-cased internally).
    device : str
        Torch device; CPU for a CPU environment.
    temper_method : str
        Tempering method passed to SpatialProp's ``temper`` (default the paper's SparseRenorm).
    log1p : bool
        Sum log1p(expr) instead of raw expression. Default False to match the scoring path
        that produced mean CES ≈ 0.094.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        loader,
        gene_names: Sequence[str],
        device: str = "cpu",
        temper_method: str = "distribution_renormalize",
        log1p: bool = False,
    ) -> None:
        self.device = device
        self.model = model.to(device).eval()
        self.gene_names = [str(g).upper() for g in gene_names]
        self._lookup = _gene_lookup(self.gene_names)
        self.temper_method = temper_method
        self.log1p = log1p

        # Cache the level-independent unperturbed forward pass once: the perturbed pass and
        # the tempering still run per level (temper's quantiles are batch-local, so we keep
        # the original batching), but the unperturbed prediction never changes.
        self._cache: list[tuple] = []  # (data_on_device, actual[n_graphs, n_genes], out[...])
        center_celltypes: list = []  # per-cell receiver type, aligned to the vstack row order
        center_regions: list = []    # per-cell tissue region (a spatial cluster label)
        center_cell_ids: list = []   # per-cell source barcode, the join key back to AnnData.obs
        with torch.no_grad():
            for data in loader:
                data = data.to(device)
                out = predict(self.model, data, inject=False)
                actual = (
                    torch.reshape(data.y.float(), out.shape)
                    if data.y.shape != out.shape
                    else data.y.float()
                )
                ng = int(actual.shape[0])
                center_celltypes.extend(_extract_per_graph(data, "center_celltype", ng))
                center_regions.extend(_extract_per_graph(data, "region", ng))
                center_cell_ids.extend(_extract_per_graph(data, "original_cell_id", ng))
                self._cache.append((data, actual, out))
        if not self._cache:
            raise ValueError("empty loader: no graphs to score")
        self.n_genes = int(self._cache[0][2].shape[1])
        #: per-cell labels, ordered exactly as ``predict_normalized_response`` stacks its rows.
        #: ``center_celltypes`` feeds ``run_benchmark_by_celltype``; ``center_regions`` is a spatial
        #: cluster label for ``run_benchmark_clustered`` (spatially-valid inference).
        self.center_celltypes = np.asarray(center_celltypes, dtype=object)
        self.center_regions = np.asarray(center_regions, dtype=object)
        #: per-cell source barcode. The built graphs record ``region`` but not the animal: the
        #: dataset builder subsets cells by ``mouse_id`` to choose a sample and then keeps only the
        #: barcode. So the animal is one join away, and :func:`tessera.labels_from_obs` recovers it
        #: from ``AnnData.obs["mouse_id"]`` without rebuilding the dataset. ``None`` entries mean
        #: the attribute was absent (a hand-built test graph).
        self.center_cell_ids = np.asarray(center_cell_ids, dtype=object)

    def _indices(self, genes: Sequence[str]) -> np.ndarray:
        return np.array(
            [self._lookup[g.upper()] for g in genes if g.upper() in self._lookup],
            dtype=int,
        )

    def _gene_sum(self, expr: torch.Tensor, idx: np.ndarray) -> np.ndarray:
        """Per-graph (raw or log1p) sum over ``idx`` columns → numpy ``(n_graphs,)``."""
        if idx.size == 0:
            return np.zeros(expr.shape[0], dtype=float)
        sub = expr[:, torch.as_tensor(idx, device=expr.device, dtype=torch.long)]
        if self.log1p:
            sub = torch.log1p(sub)
        return sub.sum(dim=1).detach().cpu().numpy()

    def predict_normalized_response(
        self,
        perturbed_genes: list[str],
        measured_genes: list[str],
        levels: np.ndarray,
    ) -> np.ndarray:
        """Σ(measured, perturbed)/Σ(measured, unperturbed) per cell×level → ``(n_cells, n_levels)``.

        Center cells whose measured-set unperturbed sum is zero are returned as NaN; the
        harness gates them out (and, across the forward+reverse pair, this reproduces the
        benchmark's "both production and response nonzero" filter).
        """
        levels = np.asarray(levels, dtype=float).ravel()
        p_idx = self._indices(perturbed_genes)
        m_idx = self._indices(measured_genes)

        blocks: list[np.ndarray] = []
        with torch.no_grad():
            for data, actual, out in self._cache:
                n_graphs = int(actual.shape[0])
                block = np.full((n_graphs, levels.size), np.nan, dtype=float)
                start = self._gene_sum(actual, m_idx)  # unperturbed denominator
                nz = start != 0.0
                for li, level in enumerate(levels):
                    if p_idx.size:
                        pdata = perturb_by_multiplier(
                            data, p_idx, prop=float(level), device=self.device
                        )
                        pout = predict(self.model, pdata, inject=False)
                        perturbed = temper(actual, out, pout, method=self.temper_method)
                    else:
                        # nothing to perturb: response is unchanged → ratio 1
                        perturbed = actual
                    psum = self._gene_sum(perturbed, m_idx)
                    block[nz, li] = psum[nz] / start[nz]
                blocks.append(block)

        return np.vstack(blocks)

    def predict_response_program(
        self,
        perturbed_genes: list[str],
        levels: np.ndarray,
        reduce: str = "top",
    ) -> np.ndarray:
        """The model's predicted *response program*: per-gene predicted change in the center cell
        when ``perturbed_genes`` are scaled up in the microenvironment.

        Returns a length-``n_genes`` vector = mean over center cells of (predicted perturbed −
        predicted unperturbed) for every gene in the panel. ``reduce="top"`` uses the maximum
        perturbation level (the strongest response); ``reduce="mean"`` averages over levels. Unlike
        :meth:`predict_normalized_response` this is NOT restricted to a measured gene set, it is
        the model's full predicted transcriptomic response, the object a model-level validation
        scores against an independent experimental signature.
        """
        levels = np.asarray(levels, dtype=float).ravel()
        p_idx = self._indices(perturbed_genes)
        per_level: list[np.ndarray] = []  # each: mean over cells of Δ per gene
        with torch.no_grad():
            for level in levels:
                num = np.zeros(self.n_genes, dtype=np.float64)
                n = 0
                for data, actual, out in self._cache:
                    if p_idx.size:
                        pdata = perturb_by_multiplier(data, p_idx, prop=float(level),
                                                      device=self.device)
                        pout = predict(self.model, pdata, inject=False)
                        perturbed = temper(actual, out, pout, method=self.temper_method)
                    else:
                        perturbed = out
                    delta = (perturbed - out).detach().cpu().numpy()  # (n_graphs, n_genes)
                    num += delta.sum(axis=0)
                    n += int(delta.shape[0])
                per_level.append(num / max(n, 1))
        arr = np.asarray(per_level)  # (n_levels, n_genes)
        return arr[-1] if reduce == "top" else arr.mean(axis=0)

    def actual_expression(self) -> np.ndarray:
        """The true center-cell expression, ``(n_cells, n_genes)``, in the row order of every
        per-cell method here (and ``center_celltypes`` / ``center_regions``)."""
        return np.vstack([actual.detach().cpu().numpy() for _, actual, _ in self._cache])

    def predict_delta_percell(self, perturbed_genes: list[str], levels: np.ndarray) -> np.ndarray:
        """Per-cell predicted response, ``(n_cells, n_genes)`` = predicted change in the center cell
        (perturbed − unperturbed prediction) at the maximum perturbation level. The per-cell form of
        :meth:`predict_response_program`, kept un-aggregated so callers can test how the response
        varies cell-by-cell (e.g. against cognate-receptor expression, within cell type)."""
        levels = np.asarray(levels, dtype=float).ravel()
        top = float(levels.max())
        p_idx = self._indices(perturbed_genes)
        blocks: list[np.ndarray] = []
        with torch.no_grad():
            for data, actual, out in self._cache:
                if p_idx.size:
                    pdata = perturb_by_multiplier(data, p_idx, prop=top, device=self.device)
                    pout = predict(self.model, pdata, inject=False)
                    perturbed = temper(actual, out, pout, method=self.temper_method)
                else:
                    perturbed = out
                blocks.append((perturbed - out).detach().cpu().numpy())
        return np.vstack(blocks)


def make_random_model(
    n_genes: int,
    celltypes_to_index: dict[str, int],
    hidden_channels: int = 16,
    num_layers: int = 2,
) -> GNN:
    """A small randomly-initialised SpatialProp GIN for plumbing tests (not for the number).

    Matches the reproduction architecture in kind, ``method="GIN"``, ``pool="center"``,
    ``output_dim == n_genes``, at a smaller width so a forward pass is cheap.
    """
    return GNN(
        hidden_channels=hidden_channels,
        input_dim=n_genes,
        output_dim=n_genes,
        num_layers=num_layers,
        method="GIN",
        pool="center",
        celltypes_to_index=celltypes_to_index,
    )
