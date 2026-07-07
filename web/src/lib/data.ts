// Every number is from the tessera test suite + canonical experiments (verified, not illustrative).
// Sources: examples/headtohead_calibration.py, examples/clustered_ces_run.py, oracles.py,
// FINDING-spatially-valid-CES.md, FINDING-headtohead-calibration.md, FINDING-celltype-localization.md,
// FINDING-experimental-validation.md, FINDING-model-level-validation.md.

export const META = {
  name: "tessera",
  tagline: "A model-agnostic, calibrated grader for directional cell–cell signaling.",
  blurb:
    "CausalInteractionBench shipped as data. The score that grades a model on it stayed welded inside one analysis repo, and it carried no interval, no honest null, and no correction for testing 133 things at once. tessera is that score rebuilt to stand on its own, for any model, wrapped in the calibration the release left out.",
  tests: 223,
  deps: 4,
  interactions: 133,
};

// Anchor nav — one page, ten beats.
export const NAV = [
  { id: "tissue", label: "Tissue" },
  { id: "mechanism", label: "Mechanism" },
  { id: "oracles", label: "Self-test" },
  { id: "pipeline", label: "Pipeline" },
  { id: "interactions", label: "Interactions" },
  { id: "behaviour", label: "Behaviour" },
  { id: "calibration", label: "Calibration" },
  { id: "spatial-validity", label: "Spatial validity" },
  { id: "results", label: "Results" },
  { id: "review", label: "Review" },
];

// --- mechanism --------------------------------------------------------------

export const CES_STEPS = [
  {
    k: "01",
    title: "Push the sender",
    body: "Take one cell and scale its sender genes across ten steps, from 1× to 10×, reading the receiver at each step.",
  },
  {
    k: "02",
    title: "Measure forward",
    body: "The receiver climbs as the sender pushes harder, and that coupling is a Spearman correlation, ρ₟.",
  },
  {
    k: "03",
    title: "Measure reverse",
    body: "Now push the receiver and watch the sender, where a one-way cause leaves the sender flat or negative, giving ρᵣ.",
  },
  {
    k: "04",
    title: "Subtract",
    body: "CES is ρ₟ minus ρᵣ. A symmetric coincidence moves both ways together and cancels, so only a directional cause survives.",
  },
];

export const THREE_METHODS = [
  {
    key: "naive",
    name: "naive",
    sub: "cell-as-unit",
    desc: "It pools every cell across every animal into one correlation, which is the status quo. Because it counts spatially-correlated cells as independent draws, the certainty it reports is fiction.",
    verdict: "broken",
  },
  {
    key: "pseudobulk",
    name: "pseudobulk",
    sub: "cluster as the unit",
    desc: "It computes CES within each region, then takes the spread between regions (Squair 2021). Thousands of correlated cells collapse to a handful of real replicates.",
    verdict: "calibrated",
  },
  {
    key: "mixed",
    name: "mixed-effects",
    sub: "NEBULA-class",
    desc: "The cell stays the unit while the region enters as a random intercept, the way a single-cell mixed model absorbs the subject. It gives a second, independent reading.",
    verdict: "calibrated",
  },
];

// --- oracles: the grader grades itself (oracles.py + test_metamorphic.py) ----

export const ORACLES = [
  {
    name: "causal",
    build: "the response rises with the perturbation, only when the true sender is pushed",
    must: "CES > 0",
    detail: "≈ +0.9",
  },
  {
    name: "anti-causal",
    build: "the response falls as the sender is pushed",
    must: "CES < 0",
    detail: "≈ −0.9",
  },
  {
    name: "random",
    build: "pure noise, with no dependence on the perturbation level",
    must: "CES ≈ 0",
    detail: "no signal",
  },
  {
    name: "neutral",
    build: "a blind model whose response is identical at every level",
    must: "CES = 0",
    detail: "exactly zero",
  },
];

export const INVARIANTS = [
  "Swap the sender and receiver, and the sign of CES flips.",
  "Rescale every response by any increasing function, and CES holds, because the score reads rank rather than magnitude.",
  "Shuffle the perturbation levels, and CES collapses toward zero.",
];

// --- benchmarks: head-to-head calibration (G=4, reps=400) -------------------

export type HeadRow = {
  regime: string;
  metric: "FPR" | "power";
  layout: string;
  naive: number;
  pseudobulk: number;
  mixed: number;
};

export const HEAD_TO_HEAD: HeadRow[] = [
  { regime: "NULL", metric: "FPR", layout: "balanced", naive: 0.475, pseudobulk: 0.035, mixed: 0.018 },
  { regime: "NULL", metric: "FPR", layout: "unbalanced", naive: 0.44, pseudobulk: 0.052, mixed: 0.045 },
  { regime: "SIGNAL", metric: "power", layout: "balanced", naive: 0.985, pseudobulk: 0.425, mixed: 0.333 },
  { regime: "SIGNAL", metric: "power", layout: "unbalanced", naive: 0.98, pseudobulk: 0.422, mixed: 0.425 },
];

export const GSWEEP = [
  { g: 4, pseudobulkFpr: 0.044, mixedFpr: 0.048, pseudobulkPow: 0.344, mixedPow: 0.356 },
  { g: 8, pseudobulkFpr: 0.036, mixedFpr: 0.044, pseudobulkPow: 0.88, mixedPow: 0.884 },
  { g: 16, pseudobulkFpr: 0.056, mixedFpr: 0.052, pseudobulkPow: 0.992, mixedPow: 0.992 },
  { g: 32, pseudobulkFpr: 0.068, mixedFpr: 0.072, pseudobulkPow: 1.0, mixedPow: 1.0 },
];

export const NOMINAL_ALPHA = 0.05;

// --- results: real aging-coronal MERFISH ------------------------------------

export const REAL = {
  measurable: 53,
  naiveSig: 28,
  clusterSig: 11,
  inflation: 2.5,
  posForward: 47,
  meanCes: 0.056,
  publishedCes: 0.094,
};

export type Survivor = { term: string; ces: number; lo: number; hi: number };

export const SURVIVORS: Survivor[] = [
  { term: "GM-CSF", ces: 0.42, lo: 0.28, hi: 0.55 },
  { term: "IL-1", ces: 0.38, lo: 0.27, hi: 0.49 },
  { term: "TGF-β", ces: 0.32, lo: 0.27, hi: 0.37 },
  { term: "glucagon", ces: 0.29, lo: 0.19, hi: 0.37 },
  { term: "NGF", ces: 0.24, lo: 0.09, hi: 0.38 },
  { term: "amino-acid", ces: 0.21, lo: 0.09, hi: 0.32 },
  { term: "prolactin", ces: 0.16, lo: 0.02, hi: 0.3 },
  { term: "prostaglandin", ces: 0.11, lo: 0.01, hi: 0.21 },
  { term: "fatty-acid", ces: 0.08, lo: 0.01, hi: 0.15 },
  { term: "IL-12", ces: 0.07, lo: 0.01, hi: 0.13 },
  { term: "IFN-α", ces: 0.06, lo: 0.01, hi: 0.11 },
];

export const COLLAPSED = [
  { term: "epinephrine", lo: -0.01, hi: 0.58 },
  { term: "peptide", lo: -0.06, hi: 0.33 },
  { term: "histamine", lo: -1.37, hi: 1.63 },
];

export const CAVEATS = [
  "With only four regions the power is low. The 3-df interval is conservative, so the 11 survivors are a floor rather than a verdict that the other 17 are null.",
  "A region is not an animal. Regions share the animal batch, the animal is the cleaner replicate, and the mixed model carries it.",
  "Absolute CES is scored under the base config. The surviving set is stable, though exact values could shift under matched aug=2 scoring.",
  "This rests on one method and one training run. The 0.056 to 0.094 gap is a named open question, not a claim that the benchmark is wrong.",
];

// --- review: what survived, what died (adversarial review) ------------------

export type Verdict = {
  status: "survived" | "died";
  claim: string;
  round: string;
  why: string;
};

export const GRAVEYARD: Verdict[] = [
  {
    status: "survived",
    claim: "Spatially-valid CES inference",
    round: "17 attacks · 3 refinements held",
    why: "A correction that only ever deflates the count cannot overclaim, and the heaviest charges were already conceded in its own caveats. What remained were wordings rather than kills.",
  },
  {
    status: "died",
    claim: "Cell-type localization",
    round: "19 charges · 9 survived",
    why: "It carried an out-of-distribution confound and a winner's curse on the selected top hits. The decisive blow is that the benchmark's own author already reported CES flat across cell types, in his Fig 4E.",
  },
  {
    status: "died",
    claim: "Experimental validation",
    round: "13 charges · 10 survived",
    why: "The test is near-tautological, since the ontology's 'response to X' and the experiment's 'response to X' encode the same target by construction. The atlas is lymph node while the model is brain, so the tissues do not match.",
  },
  {
    status: "died",
    claim: "Model-level specificity",
    round: "honest null · 0 of 12 decoded",
    why: "The predicted cytokine programs did not decode back to their sender, at p = 1.0. That null is ambiguous under the same brain-versus-lymph-node tissue mismatch, so it stays in the appendix.",
  },
];
