import { Hero } from "@/components/hero";
import { Dataset } from "@/components/dataset";
import { Mechanism } from "@/components/mechanism";
import { Oracles } from "@/components/oracles";
import { Pipeline } from "@/components/pipeline";
import { Interactions } from "@/components/interactions";
import { Behaviour } from "@/components/behaviour";
import { Benchmarks } from "@/components/benchmarks";
import { SpatialValidity } from "@/components/spatial-validity";
import { Results } from "@/components/results";
import { Graveyard } from "@/components/graveyard";

export default function Home() {
  return (
    <>
      <Hero />
      <Dataset />
      <Mechanism />
      <Oracles />
      <Pipeline />
      <Interactions />
      <Behaviour />
      <Benchmarks />
      <SpatialValidity />
      <Results />
      <Graveyard />
    </>
  );
}
