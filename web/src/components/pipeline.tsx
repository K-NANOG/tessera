"use client";

import { Section } from "@/components/primitives";
import { CesPipeline } from "@/components/viz/ces-pipeline";

export function Pipeline() {
  return (
    <Section
      id="pipeline"
      index="04"
      title="The whole score, on one interaction"
      lead="Press play to run it. The sender climbs the ten-step grid and the receiver draws live; the forward slope rises while the reverse stays flat, and that visible gap is the score. CES lands as the real computed difference. The naive interval then widens into the spatially-valid one. Pick GM-CSF for a clean survivor or histamine for a collapse, and pause or scrub anywhere. Every number comes from the canonical SpatialProp run on the aging-coronal data."
    >
      <CesPipeline />
    </Section>
  );
}
