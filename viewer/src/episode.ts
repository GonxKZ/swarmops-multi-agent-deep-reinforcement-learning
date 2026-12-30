// What an episode was in each step, worked out once from its columns. State 0 is the beginning, and what the robots do
// in step t is seen in state t + 1.

import { Event, Mark } from "./grid.ts";
import type { Columns, Replay } from "./replay.ts";

export const LONG = 10; // steps in a row that make a wait worth a mark

/** Something came of the step, or the robot could not obey. */
const NOT_WAITING =
  Event.MOVED |
  Event.TURNED |
  Event.LIFTED |
  Event.STOWED |
  Event.DELIVERED |
  Event.CHARGING |
  Event.BUSY |
  Event.FAULT;

/** A number per robot and step. */
export class Column {
  readonly #values: Int32Array;
  readonly #count: number;

  constructor(robots: number, count: number) {
    this.#values = new Int32Array(robots * count);
    this.#count = count;
  }

  static of(series: Columns[keyof Columns]): Column {
    const column = new Column(series.length, series[0]?.length ?? 0);
    for (const [robot, row] of series.entries()) {
      let value = 0;
      for (const [step, more] of row.entries()) {
        value += more;
        column.set(robot, step, value);
      }
    }
    return column;
  }

  at(robot: number, step: number): number {
    return this.#values[robot * this.#count + step] ?? 0;
  }

  set(robot: number, step: number, value: number): void {
    this.#values[robot * this.#count + step] = value;
  }
}

/** A number that changes now and then: when it does, and what it is from then on. */
export class Changes {
  readonly #steps: number[] = [0];
  readonly #values: number[];

  constructor(first: number) {
    this.#values = [first];
  }

  /** They are told in order. The last thing said about a step is the one that counts. */
  add(step: number, value: number): void {
    if (this.#steps.at(-1) === step) {
      this.#values[this.#values.length - 1] = value;
    } else {
      this.#steps.push(step);
      this.#values.push(value);
    }
  }

  at(step: number): number {
    return this.#values[upTo(this.#steps, step) - 1] ?? 0;
  }
}

/** How many of these steps, which are in order, are not after that one. */
function upTo(steps: readonly number[], step: number): number {
  let low = 0;
  let high = steps.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if ((steps[middle] ?? 0) <= step) low = middle + 1;
    else high = middle;
  }
  return low;
}

export interface Shelf {
  readonly rest: Changes; // the cell where it stands, or -1 while a robot carries it
  readonly orders: Changes; // how many are waiting for it
}

/** Something that a robot did, and the first state in which it is seen. */
export interface Moment {
  readonly step: number;
  readonly robot: number;
}

/** It did nothing between two states. */
export interface Wait {
  readonly robot: number;
  readonly from: number;
  readonly to: number;
}

/** The largest one, or 0. They may be too many to be the arguments of a function. */
export function most(values: Iterable<number>): number {
  let found = 0;
  for (const value of values) if (value > found) found = value;
  return found;
}

export class Episode {
  readonly name: string;
  readonly replay: Replay;
  readonly cells: string; // the marks of the plan, in reading order
  readonly width: number;
  readonly height: number;
  readonly robots: number;
  readonly steps: number;
  readonly columns: Readonly<Record<keyof Columns, Column>>;
  readonly shelves: readonly Shelf[];
  readonly waiting: Column; // steps that the robot has been waiting without a break, in each state
  readonly deliveries: readonly Moment[];
  readonly faults: readonly Moment[];
  readonly waits: readonly Wait[]; // the long ones, by when they begin
  readonly heat: Uint32Array; // steps waited in each cell, by all the robots in the whole episode
  readonly #waited: Column; // steps that each robot has waited up to each state
  readonly #delivered: Column; // orders that each robot has delivered up to each state

  /** `replay` has gone through `read`, so its numbers are where they should be. */
  constructor(name: string, replay: Replay) {
    const { robots, steps, columns, floor } = replay;
    this.name = name;
    this.replay = replay;
    this.cells = floor.rows.join("");
    this.width = floor.rows[0]?.length ?? 0;
    this.height = floor.rows.length;
    this.robots = robots;
    this.steps = steps;
    this.columns = {
      cell: Column.of(columns.cell),
      heading: Column.of(columns.heading),
      load: Column.of(columns.load),
      goal: Column.of(columns.goal),
      events: Column.of(columns.events),
      energy: Column.of(columns.energy),
    };
    this.shelves = this.#follow();
    this.waiting = new Column(robots, steps + 1);
    this.#waited = new Column(robots, steps + 1);
    this.#delivered = new Column(robots, steps + 1);
    this.heat = new Uint32Array(this.cells.length);
    const deliveries: Moment[] = [];
    const faults: Moment[] = [];
    const waits: Wait[] = [];
    for (let step = 1; step <= steps; step++) {
      for (let robot = 0; robot < robots; robot++) {
        const happened = this.happened(robot, step);
        const delivers = (happened & Event.DELIVERED) !== 0;
        if (delivers) deliveries.push({ step, robot });
        if (happened & Event.FAULT) faults.push({ step, robot });
        this.#delivered.set(robot, step, this.#delivered.at(robot, step - 1) + (delivers ? 1 : 0));

        const before = this.waiting.at(robot, step - 1);
        const waiting = this.columns.goal.at(robot, step - 1) !== -1 && (happened & NOT_WAITING) === 0;
        this.waiting.set(robot, step, waiting ? before + 1 : 0);
        this.#waited.set(robot, step, this.#waited.at(robot, step - 1) + (waiting ? 1 : 0));
        if (waiting) {
          const cell = this.columns.cell.at(robot, step);
          this.heat[cell] = (this.heat[cell] ?? 0) + 1;
        } else if (before >= LONG) {
          waits.push({ robot, from: step - 1 - before, to: step - 1 });
        }
      }
    }
    for (let robot = 0; robot < robots; robot++) {
      const last = this.waiting.at(robot, steps);
      if (last >= LONG) waits.push({ robot, from: steps - last, to: steps });
    }
    this.deliveries = deliveries;
    this.faults = faults;
    this.waits = waits.sort((one, other) => one.from - other.from || one.robot - other.robot);
  }

  /** The events that led to a state: none to the first one. */
  happened(robot: number, step: number): number {
    return step === 0 ? 0 : this.columns.events.at(robot, step - 1);
  }

  /** The event that keeps a robot from obeying in the last step: what it did right before, or a fault. */
  busyWith(robot: number, step: number): number {
    let begin = step;
    while (begin > 0 && (this.happened(robot, begin) & (Event.BUSY | Event.FAULT)) === Event.BUSY) begin--;
    const first = this.happened(robot, begin);
    if ((this.happened(robot, step) & Event.BUSY) === 0) return 0;
    return [Event.FAULT, Event.LIFTED, Event.STOWED, Event.DELIVERED].find((event) => first & event) ?? 0;
  }

  /** Orders that a robot has delivered up to a state. */
  delivered(robot: number, step: number): number {
    return this.#delivered.at(robot, step);
  }

  /** Steps that a robot has waited up to a state. */
  waited(robot: number, step: number): number {
    return this.#waited.at(robot, step);
  }

  /** The shelf that stands on a cell, or -1. */
  shelfAt(cell: number, step: number): number {
    return this.shelves.findIndex(({ rest }) => rest.at(step) === cell);
  }

  /** Where each shelf is left, and when each one is asked for. */
  #follow(): readonly Shelf[] {
    const rests: Changes[] = [];
    for (let cell = 0; cell < this.cells.length; cell++) {
      if (this.cells[cell] === Mark.STORAGE) rests.push(new Changes(cell));
    }
    for (let step = 1; step <= this.steps; step++) {
      for (let robot = 0; robot < this.robots; robot++) {
        const before = this.columns.load.at(robot, step - 1);
        const now = this.columns.load.at(robot, step);
        if (before === now) continue;
        if (before !== -1) rests[before]?.add(step, this.columns.cell.at(robot, step));
        if (now !== -1) rests[now]?.add(step, -1);
      }
    }
    for (let robot = 0; robot < this.robots; robot++) rests[this.columns.load.at(robot, 0)]?.add(0, -1);
    const asked = rests.map((): [step: number, more: number][] => []);
    for (const [shelf, born, done] of this.replay.orders) {
      asked[shelf]?.push([born, 1]);
      if (done !== -1) asked[shelf]?.push([done, -1]);
    }
    return rests.map((rest, shelf) => {
      const orders = new Changes(0);
      let pending = 0;
      for (const [step, more] of (asked[shelf] ?? []).sort(([one], [other]) => one - other)) {
        pending += more;
        orders.add(step, pending);
      }
      return { rest, orders };
    });
  }
}
