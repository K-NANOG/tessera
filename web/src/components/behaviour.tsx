"use client";

import { Section, Kicker } from "@/components/primitives";
import { BehaviourSpace } from "@/components/viz/behaviour-space";
import { Reproducibility } from "@/components/viz/reproducibility";

export function Behaviour() {
  return (
    <Section
      id="behaviour"
      index="06"
      title="Whether the scores hold"
      lead="Two readings test the score before it is trusted. On the left, every interaction is placed by how the model answers a forward push against a reverse push, so a real cause falls below the diagonal while a symmetric coincidence sits on it. On the right, the same model is scored on two test-set builds, and the ranking holds across the configuration."
    >
      <div className="grid grid-cols-1 gap-10 lg:grid-cols-2">
        <div>
          <Kicker>behaviour space · forward vs reverse at full push</Kicker>
          <div className="mt-4">
            <BehaviourSpace />
          </div>
        </div>
        <div>
          <Kicker>run reproducibility · base vs augmented test set</Kicker>
          <div className="mt-4">
            <Reproducibility />
          </div>
        </div>
      </div>
    </Section>
  );
}
