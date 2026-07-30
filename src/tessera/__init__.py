"""tessera, model-agnostic harness + calibration for CausalInteractionBench.

The Causality Enrichment Score (CES = rho_forward - rho_reverse) and everything needed to
report it honestly: confidence intervals (Zou 2007, dependent overlapping correlations),
permutation p-values over the level vector, BH-FDR, baselines, and synthetic oracles.
Studentization and the inter-gene-correlation-aware nulls (``camera_vif``,
``rotation_null_ces``) are exported for callers who want them and are not used by the
default pipeline. The core runs no model code and downloads no data.
"""

from tessera.aggregate import (
    CelltypeLeaderboard,
    aggregate_ces,
    benchmark_dataframe,
    celltype_leaderboard,
    positive_forward_filter,
)
from tessera.baselines import (
    CelltypeMeanBaseline,
    GlobalMeanBaseline,
)
from tessera.calibration import (
    ClusterCI,
    CrossedCI,
    MixedCI,
    bh_fdr,
    camera_vif,
    cluster_ces_inference,
    crossed_ces_inference,
    fisher_z,
    inv_fisher_z,
    mixed_ces_inference,
    overlap_corr_of_corrs,
    permutation_pvalue_ces,
    rotation_null_ces,
    spearman,
    studentized_permutation_pvalue,
    zou2007_difference_ci,
)
from tessera.ces import (
    CESResult,
    PerturbationModel,
    celltype_ces,
    ces_from_arrays_clustered,
    compute_ces,
    run_benchmark,
    run_benchmark_by_celltype,
    run_benchmark_clustered,
    run_term,
    run_term_celltype,
    run_term_clustered,
)
from tessera.concordance import (
    LRConcordanceReport,
    TermLRConcordance,
    audit_both_resources,
    audit_go_vs_lr,
    format_lr_concordance,
)
from tessera.io import (
    Benchmark,
    list_terms,
    load_go_map,
    load_pairs,
    resolve_bench_path,
)
from tessera.lr import (
    LREdgeSupport,
    load_lr_resource,
    lr_edge_support,
)
from tessera.oracles import (
    AntiCausalOracle,
    CausalOracle,
    CelltypeLocalizedOracle,
    NeutralOracle,
    RandomOracle,
)
from tessera.perturb import perturb_multiplicative, perturbation_grid
from tessera.replicate import crossing_table, labels_from_obs, obs_column_from_h5ad
from tessera.response import gene_set_sum, normalized_response

__version__ = "0.1.0"

__all__ = [
    # io
    "Benchmark",
    "list_terms",
    "load_pairs",
    "load_go_map",
    "resolve_bench_path",
    # perturb / response primitives
    "perturbation_grid",
    "perturb_multiplicative",
    "gene_set_sum",
    "normalized_response",
    # core CES
    "compute_ces",
    "run_term",
    "run_benchmark",
    "CESResult",
    "PerturbationModel",
    # cell-type-resolved CES
    "celltype_ces",
    "run_term_celltype",
    "run_benchmark_by_celltype",
    # calibration
    "spearman",
    "fisher_z",
    "inv_fisher_z",
    "overlap_corr_of_corrs",
    "zou2007_difference_ci",
    "studentized_permutation_pvalue",
    "permutation_pvalue_ces",
    "camera_vif",
    "rotation_null_ces",
    "bh_fdr",
    # spatially-valid (cluster-robust) inference
    "cluster_ces_inference",
    "ClusterCI",
    "mixed_ces_inference",
    "MixedCI",
    # crossed replicate designs (animal x region) and the labels they need
    "crossed_ces_inference",
    "CrossedCI",
    "labels_from_obs",
    "obs_column_from_h5ad",
    "crossing_table",
    "ces_from_arrays_clustered",
    "run_term_clustered",
    "run_benchmark_clustered",
    # oracles + baselines
    "CausalOracle",
    "AntiCausalOracle",
    "RandomOracle",
    "NeutralOracle",
    "CelltypeLocalizedOracle",
    "GlobalMeanBaseline",
    "CelltypeMeanBaseline",
    # ligand-receptor prior
    "load_lr_resource",
    "lr_edge_support",
    "LREdgeSupport",
    # GO-vs-LR concordance audit
    "audit_go_vs_lr",
    "format_lr_concordance",
    "audit_both_resources",
    "LRConcordanceReport",
    "TermLRConcordance",
    # aggregate
    "positive_forward_filter",
    "aggregate_ces",
    "benchmark_dataframe",
    "celltype_leaderboard",
    "CelltypeLeaderboard",
]
