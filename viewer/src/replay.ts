// Written by scripts/types.ts out of schema/replay.schema.json. Nobody edits it.

export interface Author {
  readonly players: Players;
  readonly level: number;
  readonly weights: Weights | null;
}

export interface Columns {
  readonly cell: readonly (readonly number[])[];
  readonly heading: readonly (readonly number[])[];
  readonly load: readonly (readonly number[])[];
  readonly goal: readonly (readonly number[])[];
  readonly events: readonly (readonly number[])[];
  readonly energy: readonly (readonly number[])[];
}

export interface Component {
  readonly name: string;
  readonly options: { readonly [name: string]: unknown };
}

export interface Energy {
  readonly capacity: number;
  readonly wait: number;
  readonly move: number;
  readonly move_loaded: number;
  readonly turn: number;
  readonly toggle: number;
  readonly charge: number;
}

export interface Floor {
  readonly name: string;
  readonly sha256: string;
  readonly rows: readonly string[];
  readonly seconds_per_step: number;
}

export interface Players {
  readonly simulator: Component;
  readonly dispatcher: Component;
  readonly controller: Component;
}

export interface Recipe {
  readonly package: string;
  readonly commit: string;
  readonly rules_version: number;
  readonly rules: Rules;
  readonly seed: number;
  readonly demand_seed: number;
  readonly env: number;
  readonly episode: number;
  readonly actions: readonly string[];
  readonly digests: readonly (readonly [number, string])[];
}

export interface Rules {
  readonly robots: number;
  readonly open_orders: number;
  readonly arrivals_per_step: number | null;
  readonly reissue_lifted: boolean;
  readonly episode_steps: number;
  readonly sensor_range: number;
  readonly following: boolean;
  readonly tie: "random" | "index" | "given";
  readonly energy: Energy;
  readonly lift_steps: number;
  readonly service_steps: number;
  readonly fault_probability: number;
  readonly fault_steps: number;
  readonly sensor_dropout: number;
}

export interface Weights {
  readonly sha256: string;
  readonly run: string;
  readonly training_seed: number;
  readonly decisions: number;
  readonly commit: string;
}

export interface Replay {
  readonly format: "swarmops-replay";
  readonly version: 1;
  readonly recipe: Recipe;
  readonly author: Author;
  readonly floor: Floor;
  readonly robots: number;
  readonly steps: number;
  readonly columns: Columns;
  readonly orders: readonly (readonly [number, number, number, number])[];
}
