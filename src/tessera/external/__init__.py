"""External experimental validation of benchmark interactions.

CES (and CausalInteractionBench itself) is *agreement-based*: it tests whether a model's
predicted directional response tracks GO-curated gene sets, with no experimental ground truth.
This subpackage scores each interaction's GO-curated receiver set against an INDEPENDENT
experimental perturbation signature (e.g. the Immune Dictionary's measured cytokine responses),
turning "the model agrees with GO co-annotation" into "the benchmark's response definition matches
real in-vivo biology." See :mod:`tessera.external.immune_dictionary`.
"""

from tessera.external.immune_dictionary import (
    INTERACTION_TO_CYTOKINE,
    validate_interactions,
)
from tessera.external.specificity import (
    SpecificityResult,
    decode_specificity,
)

__all__ = [
    "validate_interactions",
    "INTERACTION_TO_CYTOKINE",
    "decode_specificity",
    "SpecificityResult",
]
