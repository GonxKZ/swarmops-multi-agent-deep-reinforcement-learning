// What has to hold in an episode to show it. The schema looks at each value on its own; here they are looked at
// together. `swarmops/replay/check.py` says the same with the same words, and tests/broken.json is for both.

import { Event, HEADINGS, Mark } from "./grid.ts";
import { Refused } from "./refused.ts";
import type { Replay } from "./replay.ts";

const MOST_CELLS = 65535; // that can be numbered
const EVENTS = Object.values(Event).reduce((all, bit) => all | bit, 0);
const LEVELS = 4;

export function check(replay: Replay): void {
  const { robots, steps, recipe, columns } = replay;
  const cells = checkFloor(replay);
  if (robots !== recipe.rules.robots || steps !== recipe.rules.episode_steps) {
    const { robots: those, episode_steps: many } = recipe.rules;
    throw new Refused(`it says ${robots} robots and ${steps} steps, and its rules, ${those} and ${many}`);
  }
  checkRecipe(replay);

  const shelves = cells.split(Mark.STORAGE).length - 1;
  const limits: readonly (readonly [keyof typeof columns, number, number, number])[] = [
    ["cell", steps + 1, 0, cells.length - 1],
    ["heading", steps + 1, 0, HEADINGS.length - 1],
    ["load", steps + 1, -1, shelves - 1],
    ["goal", steps + 1, -1, cells.length - 1],
    ["events", steps, 0, EVENTS],
    ["energy", steps + 1, 0, recipe.rules.energy.capacity],
  ];
  for (const [name, count, least, most] of limits) {
    const series = columns[name];
    if (series.length !== robots) {
      throw new Refused(`columns.${name}: it is about ${series.length} robots, and the episode has ${robots}`);
    }
    for (const [robot, row] of series.entries()) {
      if (row.length !== count) {
        throw new Refused(`columns.${name}: robot ${robot} has ${row.length} values, and they should be ${count}`);
      }
      let value = 0;
      for (const [step, more] of row.entries()) {
        value += more;
        if (value < least || value > most) {
          throw new Refused(`robot ${robot}, step ${step}: ${name} is ${value}, and it goes from ${least} to ${most}`);
        }
        if (name === "cell" && cells[value] === Mark.WALL) {
          throw new Refused(`robot ${robot}, step ${step}: cell ${value} is a wall`);
        }
      }
    }
  }
  for (const [number, [shelf, born, done, robot]] of replay.orders.entries()) {
    const delivered = born <= done && done <= steps && robot >= 0 && robot < robots;
    const pending = done === -1 && robot === -1;
    if (!(shelf >= 0 && shelf < shelves && born >= 0 && born <= steps && (delivered || pending))) {
      throw new Refused(`order ${number} cannot be: ${shelf}, ${born}, ${done}, ${robot}`);
    }
  }
}

/** The marks of all the cells, in reading order. */
function checkFloor({ floor }: Replay): string {
  const { name, rows, seconds_per_step: seconds } = floor;
  const cells = rows.join("");
  if (cells.length > MOST_CELLS) {
    throw new Refused(`the plan has more than the ${MOST_CELLS} cells that can be numbered`);
  }
  if (new Set(rows.map((row) => row.length)).size !== 1 || !/^[.#XGC]*$/.test(cells)) {
    throw new Refused(`map '${name}': rows of different length or unknown marks`);
  }
  if (!cells.includes(Mark.STORAGE) || !cells.includes(Mark.STATION)) {
    throw new Refused(`map '${name}': it needs storage cells and at least one station`);
  }
  if (!(seconds >= 0.001 && seconds <= 3600)) {
    throw new Refused(`map '${name}': seconds_per_step goes from 0.001 to 3600, and here it is ${seconds}`);
  }
  return cells;
}

function checkRecipe({ author, recipe, robots, steps }: Replay): void {
  const { actions, digests, env, episode } = recipe;
  if (author.level < 1 || author.level > LEVELS) throw new Refused(`author.level: there is no level ${author.level}`);
  for (const [name, number] of Object.entries({ env, episode })) {
    if (number < 0) throw new Refused(`recipe.${name}: ${number} is not from 0 to 2**53 - 1`);
  }
  if (actions.length !== robots) {
    throw new Refused(`recipe.actions: it is about ${actions.length} robots, and the episode has ${robots}`);
  }
  for (const [robot, row] of actions.entries()) {
    if (row.length !== steps || !/^[0-9]*$/.test(row)) {
      throw new Refused(`recipe.actions: robot ${robot} should have ${steps} digits`);
    }
  }
  const signed = digests.map(([step]) => step);
  if (signed[0] !== 0 || signed.at(-1) !== steps || signed.some((step, k) => k > 0 && step <= (signed[k - 1] ?? 0))) {
    throw new Refused(`recipe.digests: they go in order from step 0 to step ${steps}`);
  }
  for (const [step, digest] of digests) {
    if (!/^[0-9a-f]{16}$/.test(digest)) {
      throw new Refused(`recipe.digests: that of step ${step} is not made of 16 hexadecimal digits`);
    }
  }
}
