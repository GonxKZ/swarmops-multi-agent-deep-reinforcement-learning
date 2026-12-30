// The timeline over the slider: what happens in an episode, seen at a glance.

import { context, INK, ORDER, resize, WAIT } from "./draw.ts";
import type { Episode } from "./episode.ts";

const THUMB = 16; // px, the width of the thumb of the slider in style.css: its middle is over the step
const TICK = 8; // px, height of the row of deliveries, and of that of faults
const AREA = 18; // px, height of the row of waits
const GAP = 3;

/** Where a step is, in pixels from the left. */
export function across(step: number, last: number, width: number): number {
  return THUMB / 2 + (step / last) * (width - THUMB);
}

/** The step under a point. */
export function stepAt(x: number, last: number, width: number): number {
  return Math.round(((x - THUMB / 2) / (width - THUMB)) * last);
}

/** Deliveries are ticks, faults are crosses, and the area is how many robots are in a long wait. */
export function drawLane(canvas: HTMLCanvasElement, episode: Episode, last: number, width: number): void {
  const faults = episode.faults.length > 0 ? TICK + GAP : 0;
  const height = TICK + GAP + faults + AREA;
  resize(canvas, Math.round(width * devicePixelRatio), Math.round(height * devicePixelRatio), devicePixelRatio);
  const paper = context(canvas);
  paper.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
  paper.clearRect(0, 0, width, height);

  paper.fillStyle = ORDER;
  for (const { step } of episode.deliveries) paper.fillRect(across(step, last, width) - 1, 0, 2, TICK);

  paper.strokeStyle = INK;
  paper.lineWidth = 1.75;
  paper.beginPath();
  for (const { step } of episode.faults) {
    const x = across(step, last, width);
    const y = TICK + GAP + TICK / 2;
    for (const slope of [-1, 1]) {
      paper.moveTo(x - 3.5, y - 3.5 * slope);
      paper.lineTo(x + 3.5, y + 3.5 * slope);
    }
  }
  paper.stroke();

  const stuck = new Int32Array(episode.steps + 2); // how many more there are than in the step before
  for (const { from, to } of episode.waits) {
    stuck[from] = (stuck[from] ?? 0) + 1;
    stuck[to] = (stuck[to] ?? 0) - 1;
  }
  paper.fillStyle = WAIT;
  paper.beginPath(); // in one piece, or there would be a line between each step and the next one
  paper.moveTo(across(0, last, width), height);
  let now = 0;
  for (let step = 0; step < episode.steps; step++) {
    now += stuck[step] ?? 0;
    const top = height - (now / episode.robots) * AREA;
    paper.lineTo(across(step, last, width), top);
    paper.lineTo(across(step + 1, last, width), top);
  }
  paper.lineTo(across(episode.steps, last, width), height);
  paper.fill();
  paper.fillStyle = INK;
  paper.fillRect(across(0, last, width), height - 1, across(episode.steps, last, width) - THUMB / 2, 1);
}
