// Draws the plan. A canvas is only for the eyes: the page says the same with words beside it.
//
// Blue, orange and raspberry can be told apart by people who do not see some colours, in any pair. There is no room for
// a fourth one, so the rest is told apart by its shape: a robot is a disc when it is empty and a box when it carries a
// shelf, a fault is a cross, and stations and chargers are marks on the floor.

import { type Episode, LONG } from "./episode.ts";
import { Event, Mark } from "./grid.ts";

export const INK = "#17212b";
export const ORDER = "#e8590c";
export const WAIT = "#a3195b";
const SHELF = "#2370cd";
const PAPER = "#ffffff";
const FLOOR = "#f4f6f6";
const LINE = "#d5dcdf";
const WALL = "#52606b";
const RACK = "#93a1ab";
const TAPE = "#f2c200";
/** From one step to the most, one hue. */
export const HEAT = ["#efc3d2", "#e09ab3", "#cd6f94", "#b94476", "#a3195b", "#7a1044", "#520a2e"];
export const FONT = 'Bahnschrift, "DIN Alternate", "Roboto Condensed", "Arial Narrow", system-ui, sans-serif';

/** What part of the plan is on the canvas, in cells. It may begin inside one. */
export interface View {
  readonly row: number;
  readonly column: number;
  readonly rows: number;
  readonly columns: number;
}

export interface Look {
  readonly time: number; // a step, or somewhere between two of them
  readonly follow: number; // a robot, or -1
  readonly heat: number; // steps waited that make a cell as dark as it gets, or 0 to show the shelves
}

export interface Body {
  readonly turn: number; // quarters of a turn, clockwise from the north
  readonly load: string | null; // the colour of the shelf that it carries
  readonly name: string;
  readonly broken?: boolean;
  readonly waiting?: boolean;
  readonly followed?: boolean;
}

type Context = CanvasRenderingContext2D;

/** Everything that does not move. `size` is the side of a cell, in pixels of the canvas. */
export function paintFloor(context: Context, episode: Episode, view: View, size: number, heat: number): void {
  const { width, height, cells } = episode;
  context.fillStyle = WALL; // outside there is nothing
  context.fillRect(0, 0, view.columns * size, view.rows * size);
  for (let row = Math.max(0, Math.floor(view.row)); row < Math.min(height, view.row + view.rows); row++) {
    for (
      let column = Math.max(0, Math.floor(view.column));
      column < Math.min(width, view.column + view.columns);
      column++
    ) {
      const cell = row * width + column;
      const mark = cells[cell];
      if (mark === Mark.WALL) continue;
      const x = (column - view.column) * size;
      const y = (row - view.row) * size;
      context.fillStyle = FLOOR;
      context.fillRect(x, y, size, size);
      context.strokeStyle = LINE;
      context.lineWidth = Math.max(1, size / 40);
      context.strokeRect(x, y, size, size);
      if (mark === Mark.STORAGE) paintRack(context, x, y, size);
      if (mark === Mark.STATION) paintStation(context, x, y, size);
      if (mark === Mark.CHARGER) paintCharger(context, x, y, size);
      const waited = episode.heat[cell] ?? 0;
      if (heat > 0 && waited > 0) paintHeat(context, x, y, size, waited, heat);
    }
  }
}

/** Shelves, robots, and where the followed one goes. */
export function paintScene(context: Context, episode: Episode, view: View, size: number, look: Look): void {
  const step = Math.min(Math.floor(look.time), episode.steps);
  const part = look.time - step;
  const place = (cell: number): [x: number, y: number] => [
    ((cell % episode.width) - view.column + 0.5) * size,
    (Math.floor(cell / episode.width) - view.row + 0.5) * size,
  ];
  if (look.heat === 0) {
    for (const { rest, orders } of episode.shelves) {
      const cell = rest.at(step);
      if (cell !== -1) paintShelf(context, ...place(cell), size, orders.at(step) > 0);
    }
  }
  const { cell, heading, load, goal } = episode.columns;
  const next = Math.min(step + 1, episode.steps);
  const places = Array.from({ length: episode.robots }, (_, robot): [x: number, y: number] => {
    const [x, y] = place(cell.at(robot, step));
    const [toX, toY] = place(cell.at(robot, next));
    return [x + (toX - x) * part, y + (toY - y) * part];
  });
  const { follow } = look;
  const mine = places[follow];
  const there = goal.at(follow, step);
  if (mine && there !== -1) {
    if (look.heat === 0) paintWay(context, mine, place(there), size); // it would cross out the numbers of the waits
    paintGoal(context, place(there), size);
  }

  // Over a map of waits robots are small and in a corner, and leave its colours and its numbers in sight. Otherwise,
  // as large as they can be without any of their marks going out of the cell, because the plan ends there.
  const scale = size * (look.heat > 0 ? 0.5 : 0.9);
  const aside = look.heat > 0 ? size / 4 : 0;
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.font = `700 ${scale * 0.38}px ${FONT}`;
  // The followed one goes last, over the others: robots that go through each other may share a cell.
  const order = [...places.entries()].sort(([one], [other]) => Number(one === follow) - Number(other === follow));
  for (const [robot, [x, y]] of order) {
    const from = heading.at(robot, step);
    const turn = ((heading.at(robot, next) - from + 5) % 4) - 1; // the short way round: from west to north is one more
    const shelf = load.at(robot, step);
    paintRobot(context, x - aside, y + aside, scale, {
      turn: from + turn * part,
      load: shelf === -1 ? null : (episode.shelves[shelf]?.orders.at(step) ?? 0) > 0 ? ORDER : SHELF,
      name: scale >= 16 ? `${robot}` : "",
      broken: episode.busyWith(robot, step) === Event.FAULT,
      waiting: episode.waiting.at(robot, step) >= LONG,
      followed: robot === follow,
    });
  }
}

/** The place of a shelf. */
function paintRack(context: Context, x: number, y: number, size: number): void {
  context.strokeStyle = RACK;
  context.lineWidth = Math.max(1, size / 24);
  context.strokeRect(x + size * 0.12, y + size * 0.12, size * 0.76, size * 0.76);
}

export function paintStation(context: Context, x: number, y: number, size: number): void {
  context.save();
  context.beginPath();
  context.rect(x, y, size, size);
  context.clip();
  context.fillStyle = TAPE;
  context.fillRect(x, y, size, size);
  context.strokeStyle = INK;
  context.lineWidth = size * 0.11;
  context.beginPath();
  for (let k = -1; k < 2; k += 0.32) {
    context.moveTo(x + k * size, y + size);
    context.lineTo(x + (k + 1) * size, y);
  }
  context.stroke();
  context.fillStyle = FLOOR; // the tape goes round it, and a robot has to be seen on it
  context.fillRect(x + size * 0.16, y + size * 0.16, size * 0.68, size * 0.68);
  context.restore();
}

export function paintCharger(context: Context, x: number, y: number, size: number): void {
  context.strokeStyle = INK;
  context.lineWidth = Math.max(1, size * 0.05);
  context.strokeRect(x + size * 0.1, y + size * 0.1, size * 0.8, size * 0.8);
  context.fillStyle = INK;
  context.beginPath();
  for (const [across, down] of [
    [0.56, 0.18],
    [0.3, 0.55],
    [0.47, 0.55],
    [0.42, 0.82],
    [0.7, 0.42],
    [0.52, 0.42],
  ] as const) {
    context.lineTo(x + across * size, y + down * size);
  }
  context.fill();
}

function paintHeat(context: Context, x: number, y: number, size: number, waited: number, most: number): void {
  const level = Math.min(HEAT.length - 1, Math.floor((waited / most) * HEAT.length));
  context.fillStyle = HEAT[level] ?? WAIT;
  context.fillRect(x + 1, y + 1, size - 2, size - 2);
  if (size < 30) return;
  context.fillStyle = level < 3 ? INK : PAPER;
  context.textAlign = "right";
  context.textBaseline = "top";
  context.font = `600 ${size * 0.24}px ${FONT}`;
  context.fillText(`${waited}`, x + size * 0.84, y + size * 0.17); // inside the marks of a goal, and over the robots
}

/** Orange and with a hole when somebody has asked for it. */
export function paintShelf(context: Context, x: number, y: number, size: number, asked: boolean): void {
  const side = size * 0.72;
  context.fillStyle = asked ? ORDER : SHELF;
  context.fillRect(x - side / 2, y - side / 2, side, side);
  context.lineWidth = size * 0.06;
  context.strokeStyle = PAPER;
  context.beginPath();
  if (asked) {
    context.arc(x, y, size * 0.13, 0, 2 * Math.PI);
  } else {
    context.moveTo(x - side / 2, y);
    context.lineTo(x + side / 2, y);
  }
  context.stroke();
}

export function paintRobot(context: Context, x: number, y: number, size: number, body: Body): void {
  const reach = size * (body.load === null ? 0.34 : 0.4);
  const outline = (more: number): void => {
    context.beginPath();
    if (body.load === null) context.arc(x, y, reach + more, 0, 2 * Math.PI);
    else context.rect(x - reach - more, y - reach - more, 2 * (reach + more), 2 * (reach + more));
  };
  if (body.followed) {
    outline(size * 0.16);
    context.fillStyle = INK;
    context.fill();
  }
  outline(size * 0.09); // a gap, so that it is seen over a shelf and beside another robot
  context.fillStyle = PAPER;
  context.fill();
  if (body.waiting) {
    outline(size * 0.09);
    context.setLineDash([size * 0.14, size * 0.08]);
    context.strokeStyle = WAIT;
    context.lineWidth = size * 0.08;
    context.stroke();
    context.setLineDash([]);
  }
  outline(0);
  context.fillStyle = body.load ?? INK;
  context.fill();
  if (body.load !== null) {
    context.fillStyle = INK;
    context.fillRect(x - size * 0.29, y - size * 0.29, size * 0.58, size * 0.58);
  }
  if (body.broken) {
    context.strokeStyle = PAPER;
    context.lineWidth = size * 0.11;
    const arm = size * 0.19;
    context.beginPath();
    context.moveTo(x - arm, y - arm);
    context.lineTo(x + arm, y + arm);
    context.moveTo(x + arm, y - arm);
    context.lineTo(x - arm, y + arm);
    context.stroke();
    return;
  }
  const angle = (body.turn * Math.PI) / 2;
  const [ahead, down] = [Math.sin(angle), -Math.cos(angle)];
  const point = (forward: number, aside: number): void =>
    context.lineTo(x + (ahead * forward - down * aside) * size, y + (down * forward + ahead * aside) * size);
  context.fillStyle = TAPE;
  context.beginPath();
  point(0.31, 0);
  point(0.14, 0.17);
  point(0.14, -0.17);
  context.fill();
  if (body.name !== "") {
    context.fillStyle = PAPER;
    context.fillText(body.name, x - ahead * size * 0.09, y - down * size * 0.09 + size * 0.02);
  }
}

/** From a robot to where it goes. Under the robots, so that it crosses nobody out. */
function paintWay(context: Context, from: [number, number], to: [number, number], size: number): void {
  context.lineWidth = size * 0.07;
  context.strokeStyle = INK;
  context.setLineDash([size * 0.18, size * 0.12]);
  context.beginPath();
  context.moveTo(...from);
  context.lineTo(...to);
  context.stroke();
  context.setLineDash([]);
}

function paintGoal(context: Context, [x, y]: [number, number], size: number): void {
  for (const [colour, width] of [
    [PAPER, 0.16],
    [INK, 0.07],
  ] as const) {
    context.strokeStyle = colour;
    context.lineWidth = size * width;
    context.beginPath();
    for (const [right, bottom] of [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1],
    ] as const) {
      context.moveTo(x + right * size * 0.2, y + bottom * size * 0.44);
      context.lineTo(x + right * size * 0.44, y + bottom * size * 0.44);
      context.lineTo(x + right * size * 0.44, y + bottom * size * 0.2);
    }
    context.stroke();
  }
}

/** The plan of an episode on its canvas. */
export class Plan {
  readonly #canvas: HTMLCanvasElement;
  readonly #context: Context;
  readonly #episode: Episode;
  readonly #floor = document.createElement("canvas"); // drawn once, and copied in every frame
  #painted = "";
  #size = 0;

  constructor(canvas: HTMLCanvasElement, episode: Episode) {
    this.#canvas = canvas;
    this.#context = context(canvas);
    this.#episode = episode;
  }

  get #view(): View {
    return { row: 0, column: 0, rows: this.#episode.height, columns: this.#episode.width };
  }

  /** Takes all the room there is, in whole pixels per cell. */
  fit(width: number, height: number): void {
    const sharp = devicePixelRatio;
    const { width: columns, height: rows } = this.#episode;
    const size = Math.max(1, Math.floor(Math.min((width * sharp) / columns, (height * sharp) / rows)));
    this.#size = size;
    resize(this.#canvas, columns * size, rows * size, sharp);
  }

  draw(look: Look): void {
    const wanted = `${this.#size} ${look.heat}`;
    if (this.#painted !== wanted) {
      this.#painted = wanted;
      this.#floor.width = this.#canvas.width;
      this.#floor.height = this.#canvas.height;
      paintFloor(context(this.#floor), this.#episode, this.#view, this.#size, look.heat);
    }
    this.#context.drawImage(this.#floor, 0, 0);
    paintScene(this.#context, this.#episode, this.#view, this.#size, look);
  }

  /** The robot under a point of the page, or -1. */
  robotAt(x: number, y: number, step: number): number {
    const { left, top, width, height } = this.#canvas.getBoundingClientRect();
    const column = Math.floor(((x - left) / width) * this.#episode.width);
    const row = Math.floor(((y - top) / height) * this.#episode.height);
    const { cell } = this.#episode.columns;
    for (let robot = 0; robot < this.#episode.robots; robot++) {
      if (cell.at(robot, step) === row * this.#episode.width + column) return robot;
    }
    return -1;
  }
}

/** What the sensors of a robot reach: `reach` cells to each side, with the north up. */
export function drawWindow(canvas: HTMLCanvasElement, episode: Episode, look: Look, side: number): void {
  const step = Math.floor(look.time);
  const cells = 2 * episode.replay.recipe.rules.sensor_range + 1;
  const size = Math.max(1, Math.floor((side * devicePixelRatio) / cells));
  resize(canvas, cells * size, cells * size, devicePixelRatio);
  const at = (state: number): [row: number, column: number] => {
    const cell = episode.columns.cell.at(look.follow, Math.min(state, episode.steps));
    return [Math.floor(cell / episode.width), cell % episode.width];
  };
  const [row, column] = at(step);
  const [nextRow, nextColumn] = at(step + 1);
  const part = look.time - step;
  const view = {
    row: row + (nextRow - row) * part - (cells - 1) / 2,
    column: column + (nextColumn - column) * part - (cells - 1) / 2,
    rows: cells,
    columns: cells,
  };
  paintFloor(context(canvas), episode, view, size, 0);
  paintScene(context(canvas), episode, view, size, { ...look, heat: 0 });
}

export function context(canvas: HTMLCanvasElement): Context {
  const found = canvas.getContext("2d");
  if (found === null) throw new Error("this browser cannot draw");
  return found;
}

export function resize(canvas: HTMLCanvasElement, width: number, height: number, sharp: number): void {
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width; // it clears the canvas, too
    canvas.height = height;
  }
  canvas.style.width = `${width / sharp}px`;
  canvas.style.height = `${height / sharp}px`;
}
