// The key: every sign, painted by the same functions as the plan.

import { element } from "./dom.ts";
import {
  type Body,
  context,
  HEAT,
  INK,
  ORDER,
  paintCharger,
  paintRobot,
  paintShelf,
  paintStation,
  resize,
  WAIT,
} from "./draw.ts";
import { LONG } from "./episode.ts";

const SIDE = 30; // px
const SHARP = 3; // pixels of the canvas for each one of the page: they are painted once, whatever the zoom
type Paint = (paper: CanvasRenderingContext2D, size: number) => void;

function robot(body: Partial<Body>): Paint {
  return (paper, size) => paintRobot(paper, size / 2, size / 2, size * 0.9, { turn: 1, load: null, name: "", ...body });
}

const SIGNS: readonly (readonly [text: string, paint: Paint])[] = [
  ["robot without a shelf, facing east", robot({})],
  ["robot that carries a shelf", robot({ load: ORDER })],
  [`robot that has waited ${LONG} steps or more`, robot({ waiting: true })],
  ["robot that is broken down", robot({ broken: true })],
  ["robot that you follow", robot({ followed: true })],
  ["shelf", (paper, size) => paintShelf(paper, size / 2, size / 2, size, false)],
  ["shelf with an order", (paper, size) => paintShelf(paper, size / 2, size / 2, size, true)],
  ["station, where orders are delivered", (paper, size) => paintStation(paper, 0, 0, size)],
  ["charger", (paper, size) => paintCharger(paper, 0, 0, size)],
  [
    "on the timeline, an order delivered",
    (paper, size) => {
      paper.fillStyle = ORDER;
      paper.fillRect(size * 0.46, size * 0.36, size * 0.08, size * 0.3);
    },
  ],
  [
    "on the timeline, a robot that breaks down",
    (paper, size) => {
      paper.strokeStyle = INK;
      paper.lineWidth = size * 0.06;
      paper.beginPath();
      for (const slope of [-1, 1]) {
        paper.moveTo(size * 0.38, size * (0.5 - 0.12 * slope));
        paper.lineTo(size * 0.62, size * (0.5 + 0.12 * slope));
      }
      paper.stroke();
    },
  ],
  [
    `on the timeline, how many robots wait ${LONG} steps or more`,
    (paper, size) => {
      paper.fillStyle = WAIT;
      paper.fillRect(size * 0.15, size * 0.5, size * 0.35, size * 0.25);
      paper.fillRect(size * 0.5, size * 0.25, size * 0.35, size * 0.5);
    },
  ],
];

/** The colours of the map of waits, from the lightest to the darkest. */
export function showScale(canvas: HTMLCanvasElement): void {
  resize(canvas, HEAT.length * SIDE, SIDE / 2, 1);
  for (const [k, colour] of HEAT.entries()) {
    context(canvas).fillStyle = colour;
    context(canvas).fillRect(k * SIDE, 0, SIDE, SIDE / 2);
  }
}

export function showSigns(list: HTMLElement): void {
  list.replaceChildren(
    ...SIGNS.map(([text, paint]) => {
      const canvas = element("canvas");
      canvas.ariaHidden = "true"; // the text says it
      resize(canvas, SIDE * SHARP, SIDE * SHARP, SHARP);
      paint(context(canvas), SIDE * SHARP);
      const item = element("li");
      item.append(canvas, text);
      return item;
    }),
  );
}
