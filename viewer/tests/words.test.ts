import assert from "node:assert/strict";
import { test } from "node:test";
import { Episode } from "../src/episode.ts";
import { Event } from "../src/grid.ts";
import type { Replay } from "../src/replay.ts";
import { differences, listed, names, neighbours, news, outcome, player, purpose, summary } from "../src/words.ts";
import { build, type Robot } from "./build.ts";

/** A plan with something of everything: shelves 0 and 1 in the first row, a station and a charger in the second. */
const PLAN = ["XX.", "GC."];

function shown(robot: Robot, actions?: string): Episode {
  const replay = build(PLAN, [robot]);
  return new Episode("", actions ? { ...replay, recipe: { ...replay.recipe, actions: [actions] } } : replay);
}

for (const [goal, load, words] of [
  [-1, -1, "has nothing to do"],
  [0, -1, "goes for shelf 0, in row 0, column 0"],
  [1, 0, "takes shelf 0 back to storage, to row 0, column 1"],
  [3, 0, "takes shelf 0 to the station in row 1, column 0"],
  [4, -1, "goes to the charger in row 1, column 1"],
  [2, -1, "goes to row 0, column 2"],
] as const) {
  test(`a robot with goal ${goal} and load ${load} ${words}`, () => {
    assert.equal(purpose(shown({ cell: [2, 2], goal: [goal, goal], load: [load, load] }), 0, 0), words);
  });
}

test("a robot may go for a shelf that has left", () => {
  const replay = build(PLAN, [
    { cell: [2, 2], goal: [0, 0] },
    { cell: [5, 5], load: [0, 0] },
  ]);
  assert.equal(purpose(new Episode("", replay), 0, 0), "goes for a shelf, in row 0, column 0, that is not there");
});

test("before the first step nothing has happened", () => {
  assert.equal(outcome(shown({ cell: [2, 2] }), 0, 0), "has not started");
});

const { MOVED, TURNED, LIFTED, STOWED, DELIVERED, BUSY, FAULT } = Event;
for (const [events, load, words] of [
  [MOVED, [-1, -1], "moved"],
  [TURNED, [-1, -1], "turned"],
  [LIFTED, [-1, 1], "lifted shelf 1"],
  [STOWED, [1, -1], "put shelf 1 down"],
  [MOVED | DELIVERED, [1, 1], "moved and delivered shelf 1"],
  [FAULT | BUSY, [-1, -1], "broke down"],
  [Event.CHARGING, [-1, -1], "charged"],
  [Event.HIT_WALL, [-1, -1], "waited: there is a wall ahead"],
  [Event.HIT_SHELF, [1, 1], "waited: there is a shelf ahead, and it carries another one"],
  [Event.LOST_RACE, [-1, -1], "waited: another robot took the cell ahead first"],
  [Event.SWAP, [-1, -1], "waited: it is face to face with a robot that wants its cell"],
  [Event.QUEUED, [-1, -1], "waited: the robot ahead stays where it is"],
  [Event.DRAGGED, [-1, -1], "waited: the robot ahead could not leave, because of another one"],
  [Event.DEPLETED, [-1, -1], "waited: it has not enough energy left"],
  [Event.INVALID, [-1, -1], "waited: it was told to do something that does not exist"],
] as const) {
  test(`a robot that ${words}`, () => {
    const energy = [100, 100];
    assert.equal(outcome(shown({ cell: [2, 2], goal: [0, 0], load, events: [events], energy }), 0, 1), words);
  });
}

test("when no event explains why nothing came of the step, the action does", () => {
  const told = (action: string, load = -1, goal = 0): string =>
    outcome(shown({ cell: [2, 2], goal: [goal, goal], load: [load, load], events: [0] }, action), 0, 1);
  assert.equal(told("0"), "waited: it was told to");
  assert.equal(told("4"), "waited: there was no shelf to lift");
  assert.equal(told("4", 1), "waited: it cannot leave the shelf there");
  assert.equal(told("0", -1, -1), "waited: it has nothing to do");
});

test("a robot that does not obey is told why, by what it was doing before", () => {
  const after = (first: number, load = -1): string[] => {
    const robot = {
      cell: Array(4).fill(2),
      load: Array(4).fill(load),
      goal: Array(4).fill(0),
      events: [first, BUSY, BUSY],
    };
    const episode = shown(robot);
    return [2, 3].map((step) => outcome(episode, 0, step));
  };
  assert.deepEqual(after(FAULT | BUSY), Array(2).fill("was broken down"));
  assert.deepEqual(after(LIFTED, 1), Array(2).fill("was still lifting the shelf"));
  assert.deepEqual(after(STOWED), Array(2).fill("was still putting the shelf down"));
  assert.deepEqual(after(MOVED | DELIVERED, 1), Array(2).fill("was still at the station"));
  // A fault that comes when the previous one is over is another one.
  const twice = shown({ cell: Array(4).fill(2), events: [LIFTED, FAULT | BUSY, BUSY] });
  assert.equal(outcome(twice, 0, 3), "was broken down");
});

test("with rules that do not let robots follow each other, the reason of a queue is another one", () => {
  const replay = build(PLAN, [{ cell: [2, 2], goal: [0, 0], events: [Event.QUEUED] }]);
  const rules = { ...replay.recipe.rules, following: false };
  const strict = new Episode("", { ...replay, recipe: { ...replay.recipe, rules } });
  assert.equal(outcome(strict, 0, 1), "waited: there was a robot in the cell ahead");
});

test("a player is named as on the command line", () => {
  assert.equal(player({ name: "nearest", options: {} }), "nearest");
  assert.equal(
    player({ name: "policy", options: { rule: "greedy", seed: 3, deep: null } }),
    "policy:rule=greedy,seed=3,deep=null",
  );
});

test("the rules are told in a sentence, and not as they are in the file", () => {
  const { rules } = build(PLAN, [{ cell: [2, 2] }]).recipe;
  const { energy } = rules;
  assert.equal(
    listed({ open_orders: 2, arrivals_per_step: null, following: true, energy: { ...energy, move_loaded: 3 } }),
    `open orders 2, arrivals per step none, following true, energy (capacity ${energy.capacity}, wait ${energy.wait}, ` +
      `move ${energy.move}, move loaded 3, turn ${energy.turn}, toggle ${energy.toggle}, charge ${energy.charge})`,
  );
});

test("the summary counts what there is, and does not talk about what there is not", () => {
  const quiet = new Episode("", build(["X.G"], [{ cell: [1, 2], events: [MOVED | DELIVERED] }]));
  assert.equal(summary(quiet), "1 delivery, 0 faults and 0 waits of 10 steps or more");
  const goal = Array(13).fill(2);
  const events = [...Array(11).fill(0), FAULT | BUSY];
  const stuck = new Episode("", build(["X.G"], [{ cell: Array(13).fill(1), goal, events }]));
  assert.equal(summary(stuck), "0 deliveries, 1 fault and 1 wait of 10 steps or more, the longest one of 11 steps");
});

test("two episodes that do not play the same scenario say in what they differ", () => {
  const one = build(PLAN, [{ cell: [2, 2] }]);
  const recipe = (change: Partial<Replay["recipe"]>): Replay => ({ ...one, recipe: { ...one.recipe, ...change } });
  assert.deepEqual(differences(one, { ...one, author: { ...one.author, level: 2 } }), []);
  assert.deepEqual(differences(one, recipe({ actions: ["1"] })), []); // that is what is compared
  assert.deepEqual(differences(one, recipe({ demand_seed: 99 })), ["orders"]);
  assert.deepEqual(differences(one, recipe({ seed: 99 })), ["starting places"]);
  assert.deepEqual(differences(one, recipe({ env: 7 })), ["starting places", "orders"]);
  assert.deepEqual(differences(one, recipe({ rules: { ...one.recipe.rules, lift_steps: 2 } })), ["rules"]);
  assert.deepEqual(differences(one, build(["XXG", "GC."], [{ cell: [2, 2] }])), ["map"]);
});

test("an episode is called after its controller, and after all that tells it from the other one", () => {
  const { recipe, author, ...rest } = build(PLAN, [{ cell: [2, 2] }]);
  const weights = { sha256: "", run: "", training_seed: 3, decisions: 0, commit: "" };
  const by = (changes: Partial<Replay["author"]["players"]>, trained: typeof weights | null = null): Replay => ({
    ...rest,
    recipe,
    author: { ...author, weights: trained, players: { ...author.players, ...changes } },
  });
  const mine = by({ controller: { name: "whca", options: {} } });
  assert.deepEqual(names([mine]), ["Controller whca"]);
  assert.deepEqual(names([mine, by({ controller: { name: "policy", options: {} } }, weights)]), [
    "Controller whca",
    "Controller policy, training seed 3",
  ]);
  const ghost = by({ controller: mine.author.players.controller, simulator: { name: "ghost", options: {} } });
  assert.deepEqual(names([mine, ghost]), [
    `Controller whca, simulator ${player(author.players.simulator)}`,
    "Controller whca, simulator ghost",
  ]);
});

test("the neighbours of a robot are those in its window, which is square and stops at no wall", () => {
  const cells = [6, 0, 2, 12, 13, 8]; // three corners of its window, and two cells just out of it
  const replay = build(
    [".#..X", "..#.G", "....."],
    cells.map((cell) => ({ cell: [cell, cell] })),
  );
  assert.deepEqual(neighbours(new Episode("", replay), 0, 1), [1, 2, 3]);
});

test("the news of a step are what the followed robot did, and who else delivered or broke down", () => {
  const robot = (events: number, load = -1): Robot => ({ cell: [2, 2], load: [load, load], events: [events] });
  const replay = build(PLAN, [robot(MOVED), robot(MOVED | DELIVERED, 0), robot(DELIVERED, 1), robot(FAULT | BUSY)]);
  const episode = new Episode("", replay);
  assert.equal(news(episode, 0, -1), "");
  assert.equal(news(episode, 1, -1), "Robots 1, 2 delivered. Robot 3 broke down.");
  assert.equal(news(episode, 1, 0), "Robot 0 moved. Robots 1, 2 delivered. Robot 3 broke down.");
  assert.equal(news(episode, 1, 2), "Robot 2 delivered shelf 1. Robot 1 delivered. Robot 3 broke down.");
  assert.equal(news(episode, 1, 9), "Robots 1, 2 delivered. Robot 3 broke down."); // the other episode has more
});

test("the longest wait is found among hundreds of thousands", () => {
  const quiet = new Episode("", build(["X.G"], [{ cell: [1, 2], events: [MOVED] }]));
  const waits = Array.from({ length: 300_000 }, (_, k) => ({ robot: 0, from: 0, to: k === 7 ? 99 : 10 }));
  const summed = summary(Object.assign(Object.create(quiet) as Episode, { waits }));
  assert.match(summed, /300000 waits of 10 steps or more, the longest one of 99 steps/);
});
