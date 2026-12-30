import assert from "node:assert/strict";
import { test } from "node:test";
import { Episode } from "../src/episode.ts";
import { read } from "../src/file.ts";
import { Event } from "../src/grid.ts";
import { episode } from "./broken.ts";
import { build } from "./build.ts";

const { MOVED, TURNED, LIFTED, STOWED, DELIVERED, SWAP, QUEUED, BUSY, FAULT, CHARGING, DEPLETED } = Event;

test("every column is what it was in each step", () => {
  const { columns } = new Episode("", build(["X.G"], [{ cell: [1, 2, 1], heading: [1, 1, 3], goal: [2, 0, 0] }]));
  assert.deepEqual(
    [0, 1, 2].map((step) => columns.cell.at(0, step)),
    [1, 2, 1],
  );
  assert.deepEqual(
    [0, 1, 2].map((step) => columns.heading.at(0, step)),
    [1, 1, 3],
  );
  assert.deepEqual(
    [0, 1, 2].map((step) => columns.goal.at(0, step)),
    [2, 0, 0],
  );
});

test("a shelf starts in its place, goes with its robot and stays where it is put down", () => {
  // Shelves 0 and 1 start in cells 0 and 3. Robot 0 takes shelf 1 to cell 0, once robot 1 has taken shelf 0 away.
  const plan = ["X.", ".X", "G."];
  const robots = [
    { cell: [3, 3, 1, 0, 0], load: [-1, 1, 1, 1, -1], events: [LIFTED, MOVED, MOVED, STOWED] },
    { cell: [0, 0, 2, 4, 4], load: [-1, 0, 0, 0, 0], events: [LIFTED, MOVED, MOVED, 0] },
  ];
  const shown = new Episode("", build(plan, robots));
  assert.deepEqual(
    [0, 1, 2, 3, 4].map((step) => shown.shelfAt(3, step)),
    [1, -1, -1, -1, -1],
  );
  assert.deepEqual(
    [0, 1, 2, 3, 4].map((step) => shown.shelfAt(0, step)),
    [0, -1, -1, -1, 1],
  );
  assert.deepEqual(
    shown.shelves.map(({ rest }) => rest.at(4)),
    [-1, 0],
  ); // shelf 0 is still in the air
});

test("a shelf is requested from the step of its order until the one in which it is delivered", () => {
  const robot = { cell: [1, 1, 1, 1, 1, 1] };
  const orders = [
    [1, 0, 2, 0],
    [0, 1, 4, 0],
    [1, 2, -1, -1],
    [0, 3, -1, -1],
  ] as const;
  const { shelves } = new Episode("", build(["X.XG"], [robot], orders));
  const pending = (shelf: number): (number | undefined)[] =>
    [0, 1, 2, 3, 4, 5].map((step) => shelves[shelf]?.orders.at(step));
  assert.deepEqual(pending(0), [0, 1, 1, 2, 1, 1]); // two orders for the same shelf in step 3
  assert.deepEqual(pending(1), [1, 1, 1, 1, 1, 1]); // asked for again in the step in which it is delivered
});

test("a robot waits when it has somewhere to go and nothing comes of the step", () => {
  const events = [MOVED, SWAP, QUEUED, 0, TURNED, DEPLETED, BUSY, FAULT | BUSY, CHARGING, 0];
  const goal = [2, 2, 2, 2, 2, 2, 2, 2, 2, -1, -1]; // in the last step it had nowhere to go
  const shown = new Episode("", build(["X.G"], [{ cell: Array(11).fill(1), goal, events }]));
  assert.deepEqual(
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((step) => shown.waiting.at(0, step)),
    [0, 0, 1, 2, 3, 0, 1, 0, 0, 0, 0],
  );
  assert.deepEqual([...shown.heat], [0, 4, 0]);
  assert.deepEqual(
    [1, 4, 5, 6, 10].map((step) => shown.waited(0, step)),
    [0, 3, 3, 4, 4],
  );
});

test("only a wait of ten steps or more is marked, from the last step in which the robot did something", () => {
  const goal = Array(26).fill(2);
  const nine = [MOVED, ...Array(9).fill(QUEUED), MOVED, ...Array(14).fill(0)];
  const ten = [...Array(10).fill(SWAP), MOVED, ...Array(14).fill(SWAP)];
  const cell = Array(26).fill(1);
  const { waits } = new Episode(
    "",
    build(
      ["X.G"],
      [
        { cell, goal, events: nine },
        { cell, goal, events: ten },
      ],
    ),
  );
  assert.deepEqual(waits, [
    { robot: 1, from: 0, to: 10 },
    { robot: 0, from: 11, to: 25 },
    { robot: 1, from: 11, to: 25 },
  ]);
});

test("deliveries and faults are marked in the state where they are seen, and counted up to it", () => {
  const cell = [1, 2, 2, 2, 2];
  const shown = new Episode(
    "",
    build(
      ["X.G"],
      [
        { cell, events: [MOVED | DELIVERED, BUSY, FAULT | BUSY, BUSY] },
        { cell, events: [0, 0, MOVED | DELIVERED, FAULT | BUSY] },
      ],
    ),
  );
  assert.deepEqual(shown.deliveries, [
    { step: 1, robot: 0 },
    { step: 3, robot: 1 },
  ]);
  assert.deepEqual(shown.faults, [
    { step: 3, robot: 0 },
    { step: 4, robot: 1 },
  ]);
  assert.deepEqual(
    [0, 1, 2, 3, 4].map((step) => shown.delivered(0, step)),
    [0, 1, 1, 1, 1],
  );
  assert.deepEqual(
    [0, 1, 2, 3, 4].map((step) => shown.delivered(1, step)),
    [0, 0, 0, 1, 1],
  );
});

test("real episodes are told as they were", async () => {
  // The numbers were counted with NumPy over the same columns, not with this program.
  const jam = new Episode("", await read(episode("uncoordinated")));
  assert.equal(jam.delivered(0, 500) + jam.delivered(1, 500), 16);
  assert.equal(jam.replay.orders.filter(([, , done]) => done !== -1).length, 16);
  assert.deepEqual(jam.waits, [
    { robot: 1, from: 180, to: 500 }, // it loses a race, queues, and then both want the cell of the other
    { robot: 0, from: 182, to: 500 },
  ]);
  const full = new Episode("", await read(episode("eventful")));
  assert.deepEqual(
    full.waits.map(({ robot, from, to }) => [from, robot, to]),
    [
      [21, 1, 42],
      [21, 2, 64],
      [30, 0, 105],
      [47, 1, 68],
      [66, 2, 150],
      [73, 1, 150],
      [89, 3, 150],
      [110, 0, 150],
    ],
  );
  assert.deepEqual(
    full.deliveries.map(({ step, robot }) => [step, robot]),
    [
      [18, 1],
      [25, 3],
      [27, 3],
      [54, 3],
      [78, 3],
      [80, 3],
    ],
  );
  assert.deepEqual(
    full.faults.map(({ step }) => step),
    [20, 25, 43, 45, 69, 73, 106],
  );
  assert.deepEqual(
    [0, 1, 2, 3].map((robot) => full.waited(robot, 150)),
    [119, 119, 127, 61],
  );
  assert.equal(
    full.heat.reduce((sum, steps) => sum + steps, 0),
    119 + 119 + 127 + 61,
  );
});

test("in a real episode every shelf at rest is in a place of its own", async () => {
  const shown = new Episode("", await read(episode("ghost")));
  assert.equal(shown.shelves.length, 8);
  for (let step = 0; step <= 500; step += 25) {
    const places = shown.shelves.map(({ rest }) => rest.at(step)).filter((cell) => cell !== -1);
    assert.equal(new Set(places).size, places.length);
    for (const cell of places) assert.equal(shown.cells[cell], "X");
  }
});
