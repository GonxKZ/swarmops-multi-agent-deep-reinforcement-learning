// Small episodes written by hand, state by state, so that what they should show can be worked out by looking.

import { check } from "../src/check.ts";
import { Event } from "../src/grid.ts";
import type { Replay } from "../src/replay.ts";
import { said } from "./broken.ts";

export interface Robot {
  /** Before the first step and after each one. What is not said is 0, or -1 for the shelf and the goal. */
  readonly cell: readonly number[];
  readonly heading?: readonly number[];
  readonly load?: readonly number[];
  readonly goal?: readonly number[];
  readonly energy?: readonly number[];
  /** One per step: a state less. */
  readonly events?: readonly number[];
}

export type Order = readonly [shelf: number, born: number, done: number, robot: number];

const EVENTS = Object.values(Event).reduce((all, bit) => all | bit, 0);

export function build(rows: readonly string[], robots: readonly Robot[], orders: readonly Order[] = []): Replay {
  const real = said("uncoordinated") as unknown as Replay;
  const states = robots[0]?.cell.length ?? 0;
  const steps = states - 1;
  const column = (field: keyof Robot, missing: number, count = states): number[][] =>
    robots.map((robot) => {
      const values = robot[field] ?? Array(count).fill(missing);
      return values.map((value, k) => value - (k === 0 ? 0 : (values[k - 1] ?? 0)));
    });
  const replay: Replay = {
    ...real,
    recipe: {
      ...real.recipe,
      rules: {
        ...real.recipe.rules,
        robots: robots.length,
        episode_steps: steps,
        energy: { ...real.recipe.rules.energy, capacity: robots.some((robot) => robot.energy) ? 100 : 0 },
      },
      actions: robots.map(() => "0".repeat(steps)),
      digests: [0, steps].map((step) => [step, "0123456789abcdef"] as const),
    },
    floor: { ...real.floor, rows },
    robots: robots.length,
    steps,
    columns: {
      cell: column("cell", 0),
      heading: column("heading", 0),
      load: column("load", -1),
      goal: column("goal", -1),
      events: column("events", 0, steps),
      energy: column("energy", 0),
    },
    orders,
  };
  check(replay);
  if (robots.some((robot) => robot.events?.some((events) => (events & ~EVENTS) !== 0)))
    throw new Error("no such event");
  return replay;
}
