"""Plumbing smoke-test for the SpatialProp adapter.

Validates the *integration* (shapes, gene-set masking, normalization, level alignment,
``run_term`` wiring) on the 8 MB ``small_data.h5ad`` dry-run subset with a tiny
randomly-initialised GIN. It does **not** check the published CES number — that is the real
training run in 03-03.

The whole module skips cleanly when the heavy Stage-1 stack is unavailable (bare host), so
the rest of the suite stays green outside the Docker environment.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

# Skip the entire module unless the Stage-1 ML stack + the spatial_gnn clone are importable.
pytest.importorskip("torch", reason="Stage-1 ML stack absent (run inside the spatialprop image)")
pytest.importorskip("torch_geometric", reason="torch-geometric absent")
pytest.importorskip("spatial_gnn", reason="spatial-prop clone not on PYTHONPATH")
pytest.importorskip("squidpy", reason="squidpy absent")

import anndata  # noqa: E402

from tessera.adapters.spatialprop import SpatialPropAdapter, make_random_model  # noqa: E402
from tessera.ces import run_term, run_term_celltype  # noqa: E402
from tessera.perturb import perturbation_grid  # noqa: E402

# Dry-run subset shipped with the public SpatialAgingClock repo; override via TESSERA_SMOKE_ADATA.
_DEFAULT_ADATA = os.environ.get(
    "TESSERA_SMOKE_ADATA", "../SpatialAgingClock/data/small_data.h5ad"
)


def _resolve_adata() -> str:
    for cand in (_DEFAULT_ADATA, "SpatialAgingClock/data/small_data.h5ad",
                 "../SpatialAgingClock/data/small_data.h5ad"):
        if os.path.exists(cand):
            return cand
    pytest.skip(f"small_data.h5ad not found (looked near {_DEFAULT_ADATA})")


@pytest.fixture(scope="module")
def adapter_and_genes(tmp_path_factory):
    from spatial_gnn.datasets.spatial_dataset import SpatialAgingCellDataset
    from spatial_gnn.utils.dataset_utils import create_dataloader_from_dataset

    adata_path = _resolve_adata()
    adata = anndata.read_h5ad(adata_path)
    gene_names = [str(g) for g in adata.var_names]
    celltypes_to_index = {ct: i for i, ct in enumerate(sorted(adata.obs["celltype"].unique()))}
    # SpatialAgingCellDataset requires a flat list of sub_id values (its scripts always pass
    # one; use_ids=None hits an UnboundLocalError in their __init__). Mirror that contract.
    use_ids = [str(m) for m in sorted(adata.obs["mouse_id"].unique())]

    root = str(tmp_path_factory.mktemp("gnn_ds"))
    dataset = SpatialAgingCellDataset(
        root=root,
        dataset_prefix="smoke",
        processed_folder_name="gnn_datasets",
        subfolder_name="test",
        target="expression",
        node_feature="expression",
        inject_feature=None,
        k_hop=2,
        augment_hop=0,
        num_cells_per_ct_id=5,
        center_celltypes="all",
        raw_filepaths=[adata_path],
        use_ids=use_ids,
        celltypes_to_index=celltypes_to_index,
        normalize_total=True,
        overwrite=True,
        use_mp=False,
    )
    dataset.process()
    _, loader = create_dataloader_from_dataset(
        dataset, batch_size=256, shuffle=False,
        num_workers=0, pin_memory=False, persistent_workers=False,
    )

    model = make_random_model(n_genes=adata.shape[1], celltypes_to_index=celltypes_to_index)
    adapter = SpatialPropAdapter(model, loader, gene_names=gene_names, device="cpu")
    return adapter, gene_names


def test_predict_normalized_response_shape_and_unperturbed_ratio(adapter_and_genes):
    adapter, gene_names = adapter_and_genes
    production = gene_names[:5]
    response = gene_names[5:10]
    levels = perturbation_grid(4)  # 10**linspace(0,1,4); levels[0] == 1.0

    resp = adapter.predict_normalized_response(production, response, levels)

    assert resp.ndim == 2
    assert resp.shape[1] == 4
    assert np.isfinite(resp).any(), "expected at least some valid center cells"

    # level[0] == 1.0 → production unchanged → measured (response) unchanged → ratio ≈ 1.0
    assert abs(levels[0] - 1.0) < 1e-12
    col0 = resp[:, 0]
    finite0 = col0[np.isfinite(col0)]
    assert finite0.size > 0
    assert np.allclose(finite0, 1.0, atol=1e-4), "unperturbed-level ratio must be ~1.0"


def test_run_term_returns_finite_ces(adapter_and_genes):
    adapter, gene_names = adapter_and_genes
    production = gene_names[:5]
    response = gene_names[5:10]
    levels = perturbation_grid(4)

    result = run_term(adapter, production, response, levels, term="smoke")
    assert np.isfinite(result.ces), "CES must be a finite float"
    assert result.n_cells > 0
    assert result.rho_forward == result.rho_forward  # not NaN


def test_center_celltypes_aligned_and_resolved_benchmark(adapter_and_genes):
    """Route B: per-cell center celltypes align to the rows, and the celltype-resolved CES
    reconciles to the pooled CES as a cell-count-weighted mix."""
    adapter, gene_names = adapter_and_genes
    n_cells = adapter.predict_normalized_response(gene_names[:1], gene_names[1:2],
                                                  perturbation_grid(2)).shape[0]
    # aligned, correctly typed, drawn from the data's celltype set
    assert adapter.center_celltypes.shape[0] == n_cells
    assert all(isinstance(c, str) for c in adapter.center_celltypes)

    production = gene_names[:5]
    response = gene_names[5:10]
    levels = perturbation_grid(4)

    # min_cells=1 so every present celltype is scored (small_data has few cells/type)
    groups = run_term_celltype(adapter, production, response, levels,
                               adapter.center_celltypes, term="smoke", min_cells=1)
    scored = [g for g in groups if np.isfinite(g.ces)]
    assert scored, "expected at least one above-floor celltype"
    assert {g.celltype for g in groups} <= set(adapter.center_celltypes.tolist())

    # union reconciliation: the cell-count-weighted mean of per-celltype CES ≈ pooled CES
    pooled = run_term(adapter, production, response, levels, term="smoke")
    w = np.array([g.n_cells for g in scored], dtype=float)
    mix = float(np.average([g.ces for g in scored], weights=w))
    assert abs(mix - pooled.ces) < 0.35, (mix, pooled.ces)
