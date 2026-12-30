// Says with words what the plan shows. Robots, shelves, rows, columns and steps are counted from 0, as in the files.

import { type Episode, LONG, type Moment, most } from "./episode.ts";
import { Event, Mark } from "./grid.ts";
import type { Component, Replay } from "./replay.ts";

export const LEVELS = [
  "sees only what is around it", // 1
  "sees what is around it, and knows where it has to go",
  "sees what is around it, knows where it has to go, and hears its neighbours",
  "sees the whole warehouse",
];

/** What an event says about a step from which nothing came, and in this order. */
const REASONS: readonly (readonly [event: number, words: string])[] = [
  [Event.INVALID, "it was told to do something that does not exist"],
  [Event.DEPLETED, "it has not enough energy left"],
  [Event.HIT_WALL, "there is a wall ahead"],
  [Event.HIT_SHELF, "there is a shelf ahead, and it carries another one"],
  [Event.LOST_RACE, "another robot took the cell ahead first"],
  [Event.SWAP, "it is face to face with a robot that wants its cell"],
  [Event.QUEUED, "the robot ahead stays where it is"],
  [Event.DRAGGED, "the robot ahead could not leave, because of another one"],
];
const LIFT = "4"; // the action that lifts a shelf or puts it down

/** By what keeps it busy. */
const BUSY: Readonly<Record<number, string>> = {
  [Event.FAULT]: "was broken down",
  [Event.LIFTED]: "was still lifting the shelf",
  [Event.STOWED]: "was still putting the shelf down",
  [Event.DELIVERED]: "was still at the station",
};

export function place(episode: Episode, cell: number): string {
  return `row ${Math.floor(cell / episode.width)}, column ${cell % episode.width}`;
}

/** Where a robot goes, and what for. The file has the cell; the plan and the load say the rest. */
export function purpose(episode: Episode, robot: number, step: number): string {
  const goal = episode.columns.goal.at(robot, step);
  const load = episode.columns.load.at(robot, step);
  if (goal === -1) return "has nothing to do";
  const there = place(episode, goal);
  const mark = episode.cells[goal];
  if (mark === Mark.CHARGER) return `goes to the charger in ${there}`;
  if (load !== -1 && mark === Mark.STATION) return `takes shelf ${load} to the station in ${there}`;
  if (load !== -1 && mark === Mark.STORAGE) return `takes shelf ${load} back to storage, to ${there}`;
  if (load === -1 && mark === Mark.STORAGE) {
    const shelf = episode.shelfAt(goal, step);
    return shelf === -1 ? `goes for a shelf, in ${there}, that is not there` : `goes for shelf ${shelf}, in ${there}`;
  }
  return `goes to ${there}`;
}

/** What came of the last step of a robot, and why if it was nothing. */
export function outcome(episode: Episode, robot: number, step: number): string {
  if (step === 0) return "has not started";
  const happened = episode.happened(robot, step);
  const load = episode.columns.load.at(robot, step);
  const did: string[] = [];
  if (happened & Event.MOVED) did.push("moved");
  if (happened & Event.TURNED) did.push("turned");
  if (happened & Event.LIFTED) did.push(`lifted shelf ${load}`);
  if (happened & Event.STOWED) did.push(`put shelf ${episode.columns.load.at(robot, step - 1)} down`);
  if (happened & Event.DELIVERED) did.push(`delivered shelf ${load}`);
  if (happened & Event.FAULT) did.push("broke down");
  if (did.length > 0) return did.join(" and ");
  if (happened & Event.BUSY) return BUSY[episode.busyWith(robot, step)] ?? "was busy";
  if (happened & Event.CHARGING) return "charged";
  return `waited: ${reason(episode, robot, step)}`;
}

function reason(episode: Episode, robot: number, step: number): string {
  const happened = episode.happened(robot, step);
  const { actions, rules } = episode.replay.recipe;
  if (happened & Event.QUEUED && !rules.following) return "there was a robot in the cell ahead";
  for (const [event, words] of REASONS) if (happened & event) return words;
  if (actions[robot]?.[step - 1] === LIFT) {
    return episode.columns.load.at(robot, step) === -1
      ? "there was no shelf to lift"
      : "it cannot leave the shelf there";
  }
  return episode.columns.goal.at(robot, step - 1) === -1 ? "it has nothing to do" : "it was told to";
}

/** A step in a line: what the followed robot did in it, and who else delivered an order or broke down. */
export function news(episode: Episode, step: number, follow: number): string {
  const told = (moments: readonly Moment[], what: string): string => {
    const robots = moments.filter((one) => one.step === step && one.robot !== follow).map(({ robot }) => robot);
    if (robots.length === 0) return "";
    return `${robots.length === 1 ? "Robot" : "Robots"} ${robots.join(", ")} ${what}.`;
  };
  const known = follow >= 0 && follow < episode.robots;
  return [
    known ? `Robot ${follow} ${outcome(episode, follow, step)}.` : "",
    told(episode.deliveries, "delivered"),
    told(episode.faults, "broke down"),
  ]
    .filter((part) => part !== "")
    .join(" ");
}

/** A component as `--controller` takes it. */
export function player({ name, options }: Component): string {
  const said = Object.entries(options).map(
    ([key, value]) => `${key}=${typeof value === "string" ? value : JSON.stringify(value)}`,
  );
  return said.length === 0 ? name : `${name}:${said.join(",")}`;
}

/** What to call some episodes: who moves the robots, and all that tells one from the other. */
export function names(replays: readonly Replay[]): string[] {
  const said = replays.map(({ author: { players, weights } }) => [
    `Controller ${player(players.controller)}`,
    weights === null ? "" : `training seed ${weights.training_seed}`,
    `dispatcher ${player(players.dispatcher)}`,
    `simulator ${player(players.simulator)}`,
  ]);
  const telling = (k: number): boolean => k === 0 || new Set(said.map((parts) => parts[k])).size > 1;
  return said.map((parts) => parts.filter((part, k) => part !== "" && telling(k)).join(", "));
}

export function count(number: number, one: string, many = `${one}s`): string {
  return `${number} ${number === 1 ? one : many}`;
}

/** Names and values, as the rules have them, in a line that can be read. */
export function listed(values: object): string {
  return Object.entries(values)
    .map(([name, value]) => {
      const said = typeof value === "object" && value !== null ? `(${listed(value)})` : (value ?? "none");
      return `${name.replaceAll("_", " ")} ${said}`;
    })
    .join(", ");
}

/** The whole episode in a line. */
export function summary(episode: Episode): string {
  const { deliveries, faults, waits } = episode;
  const longest = most(waits.map(({ from, to }) => to - from));
  const waited = `${count(waits.length, "wait")} of ${LONG} steps or more`;
  return (
    `${count(deliveries.length, "delivery", "deliveries")}, ${count(faults.length, "fault")} and ${waited}` +
    (waits.length === 0 ? "" : `, the longest one of ${longest} steps`)
  );
}

/** What two episodes should share to be compared, and do not. */
export function differences(one: Replay, other: Replay): string[] {
  const unlike = (what: (replay: Replay) => unknown): boolean =>
    JSON.stringify(what(one)) !== JSON.stringify(what(other));
  const checks: readonly (readonly [string, boolean])[] = [
    ["map", unlike(({ floor }) => floor.rows)],
    ["rules", unlike(({ recipe }) => recipe.rules)],
    ["starting places", unlike(({ recipe }) => [recipe.seed, recipe.env, recipe.episode])],
    ["orders", unlike(({ recipe }) => [recipe.demand_seed, recipe.env, recipe.episode])],
  ];
  return checks.filter(([, differs]) => differs).map(([what]) => what);
}

/** The other robots inside the window of one. */
export function neighbours(episode: Episode, robot: number, step: number): number[] {
  const reach = episode.replay.recipe.rules.sensor_range;
  const at = (one: number): [number, number] => {
    const cell = episode.columns.cell.at(one, step);
    return [Math.floor(cell / episode.width), cell % episode.width];
  };
  const [row, column] = at(robot);
  return Array.from({ length: episode.robots }, (_, other) => other).filter((other) => {
    const [otherRow, otherColumn] = at(other);
    return other !== robot && Math.abs(otherRow - row) <= reach && Math.abs(otherColumn - column) <= reach;
  });
}
