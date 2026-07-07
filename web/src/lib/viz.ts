"use client";

import { useEffect, useState } from "react";

// ---- types mirroring scripts/export_data.py output -------------------------

export type Spatial = {
  n_cells_total: number;
  n_genes: number;
  n_mice: number;
  legend_celltype: string[];
  legend_region: string[];
  celltype_counts: number[];
  region_counts: number[];
  ages: number[];
  sections: {
    slide: string;
    age: number;
    mouse: string;
    n: number;
    cells: [number, number, number, number][]; // x, y, celltypeIdx, regionIdx
  }[];
};

export type LeaderRow = {
  term: string;
  ces: number | null;
  rf: number | null;
  rr: number | null;
  lo: number | null;
  hi: number | null;
  q: number | null;
  n: number;
  pass: boolean;
};

export type ClusterRow = {
  term: string;
  ces: number | null;
  lo: number | null;
  hi: number | null;
  nq: number | null;
  cces: number | null;
  clo: number | null;
  chi: number | null;
  cq: number | null;
  k: number | null;
  n: number | null;
};

export type CelltypeRow = {
  term: string;
  ct: string;
  ces: number;
  n: number;
  pass: boolean;
};

export type ResponseData = {
  levels: number[];
  curves: { term: string; n: number; fwd: (number | null)[]; rev: (number | null)[] }[];
};

export type GoPair = { term: string; np: number; nr: number };

// ---- tiny fetch hook -------------------------------------------------------

export function useJson<T>(path: string): T | null {
  const [data, setData] = useState<T | null>(null);
  useEffect(() => {
    let live = true;
    fetch(path)
      .then((r) => r.json())
      .then((d) => live && setData(d))
      .catch(() => live && setData(null));
    return () => {
      live = false;
    };
  }, [path]);
  return data;
}

// ---- helpers ---------------------------------------------------------------

/** pretty-print a GO term slug: granulocyte_macrophage... -> readable label */
export function prettyTerm(t: string): string {
  const ALIAS: Record<string, string> = {
    granulocyte_macrophage_colony_stimulating_factor: "GM-CSF",
    granulocyte_colony_stimulating_factor: "G-CSF",
    macrophage_colony_stimulating_factor: "M-CSF",
    transforming_growth_factor_beta: "TGF-β",
    nerve_growth_factor: "NGF",
    fibroblast_growth_factor: "FGF",
    epidermal_growth_factor: "EGF",
    insulin_like_growth_factor: "IGF",
    vascular_endothelial_growth_factor: "VEGF",
    tumor_necrosis_factor: "TNF",
    platelet_derived_growth_factor: "PDGF",
    type_i_interferon: "IFN-I",
    type_ii_interferon: "IFN-γ",
    type_iii_interferon: "IFN-III",
  };
  if (ALIAS[t]) return ALIAS[t];
  return t
    .replace(/interleukin_(\d+)/, "IL-$1")
    .replace(/_/g, " ");
}

export const prettyShort = (t: string, max = 16) => {
  const p = prettyTerm(t);
  return p.length > max ? p.slice(0, max - 1) + "…" : p;
};

/** clamp + map a value from [lo,hi] domain into [0,100] percent */
export const pct = (x: number, lo: number, hi: number) =>
  ((Math.max(lo, Math.min(hi, x)) - lo) / (hi - lo)) * 100;

// ---- categorical palettes (theme-independent; chosen for separability) -----
// salient axle reserved for the most signal-bearing immune types.

export const CELLTYPE_COLORS: Record<string, string> = {
  Astrocyte: "#6b9bd1",
  Endothelial: "#2E5EFF",
  Microglia: "#e8843c",
  "Neuron-Excitatory": "#3a3a44",
  "Neuron-Inhibitory": "#8a8a92",
  Oligodendrocyte: "#7b5ea7",
  OPC: "#b58fd6",
  Pericyte: "#d4a017",
  VLMC: "#5fa777",
  VSMC: "#2e8b8b",
  Neutrophil: "#c0392b",
  "T cell": "#16a085",
  Ependymal: "#c99a6b",
  Macrophage: "#a0522d",
  "B cell": "#1f6f8b",
  NK: "#9b59b6",
  Monocyte: "#cd853f",
  Other: "#b8b8be",
};

export const REGION_COLORS: Record<string, string> = {
  CTX: "#2E5EFF", // cortex — axle
  STR: "#3a7ca5", // striatum
  "CC/ACO": "#e8a33c", // white matter
  VEN: "#5fa777", // ventricle
};

export const ctColor = (name: string) => CELLTYPE_COLORS[name] ?? "#9a9aa2";
export const rgColor = (name: string) => REGION_COLORS[name] ?? "#9a9aa2";
