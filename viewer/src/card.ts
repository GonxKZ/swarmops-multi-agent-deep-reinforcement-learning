// An episode in the page: its plan, and the same with words.

import { element, find, write } from "./dom.ts";
import { drawWindow, type Look, Plan } from "./draw.ts";
import { type Episode, LONG } from "./episode.ts";
import { HEADINGS } from "./grid.ts";
import type { Replay } from "./replay.ts";
import { count, LEVELS, neighbours, outcome, player, purpose, summary } from "./words.ts";

const COLUMNS = ["Robot", "Place", "Shelf", "Last step", "Orders", "Waits"];
const WINDOW = 132; // px

export class Card {
  readonly episode: Episode;
  readonly root: HTMLElement;
  readonly #plan: Plan;
  readonly #floor: HTMLElement;
  readonly #cells: Text[][] = []; // of the table, by robot
  readonly #rows: HTMLTableRowElement[] = [];
  readonly #totals: Text[] = [];
  readonly #open: Uint32Array; // orders that nobody has delivered yet, in each state

  constructor(
    template: HTMLTemplateElement,
    episode: Episode,
    title: string,
    letter: string, // to tell it from another one, or nothing
    follow: (robot: number) => void,
  ) {
    this.episode = episode;
    const copy = document.importNode(template.content, true);
    this.root = find(copy, ".card", HTMLElement);
    const canvas = find(copy, ".plan", HTMLCanvasElement);
    this.#plan = new Plan(canvas, episode);
    this.#floor = find(copy, ".floor", HTMLElement);
    this.#open = pending(episode);

    const { author, floor } = episode.replay;
    for (const badge of copy.querySelectorAll(".letter")) write(badge, letter);
    write(find(copy, ".player", HTMLElement), title);
    write(
      find(copy, ".whole", HTMLElement),
      `In the whole episode: ${summary(episode)}. Each robot ${LEVELS[author.level - 1]}.`,
    );
    const name = letter === "" ? "" : ` of ${letter}`;
    canvas.ariaLabel = `Plan of ${floor.name}, ${episode.height} rows by ${episode.width} columns. The table${name} says what is in it.`;
    canvas.addEventListener("click", ({ clientX, clientY }) =>
      follow(this.#plan.robotAt(clientX, clientY, this.#step)),
    );
    find(copy, ".window", HTMLCanvasElement).ariaLabel = `What the followed robot${name} has around it`;
    const scroll = find(copy, ".scroll", HTMLElement);
    scroll.ariaLabel = `Table of the robots${name}`;
    scroll.tabIndex = 0; // what does not fit is reached with the arrows
    this.#fillTable(find(copy, "table", HTMLTableElement), name);
    find(copy, "dl", HTMLElement).append(...about(episode.name, episode.replay));
  }

  #step = 0;

  /** Whoever watches the size of the page has to watch this. */
  get floor(): HTMLElement {
    return this.#floor;
  }

  fit(height: number): void {
    this.#plan.fit(this.#floor.clientWidth, height);
  }

  draw(look: Look): void {
    this.#step = Math.min(Math.floor(look.time), this.episode.steps);
    this.#plan.draw(look);
    if (look.follow >= 0 && look.follow < this.episode.robots) {
      drawWindow(find(this.root, ".window", HTMLCanvasElement), this.episode, look, WINDOW);
    }
  }

  /** The same with words. It changes the page, so not in every frame. */
  tell(at: number, follow: number): void {
    const { episode } = this;
    const step = Math.min(at, episode.steps);
    let delivered = 0;
    let waited = 0;
    let stuck = 0;
    for (let robot = 0; robot < episode.robots; robot++) {
      const load = episode.columns.load.at(robot, step);
      const mine = [episode.delivered(robot, step), episode.waited(robot, step)] as const;
      delivered += mine[0];
      waited += mine[1];
      if (episode.waiting.at(robot, step) >= LONG) stuck++;
      const cell = episode.columns.cell.at(robot, step);
      const [row, column] = [Math.floor(cell / episode.width), cell % episode.width];
      const said = [
        `${row}, ${column} ${HEADINGS[episode.columns.heading.at(robot, step)]}`,
        load === -1 ? "none" : load,
        outcome(episode, robot, step),
        ...mine,
        episode.columns.energy.at(robot, step),
      ];
      for (const [k, text] of (this.#cells[robot] ?? []).entries()) write(text, `${said[k]}`);
      this.#rows[robot]?.classList.toggle("chosen", robot === follow);
    }
    for (const [k, cell] of this.#totals.entries()) write(cell, `${[delivered, waited][k]}`);
    const waiting = `${stuck} of ${count(episode.robots, "robot")} ${stuck === 1 ? "has" : "have"} been waiting for ${LONG} steps or more`;
    write(
      find(this.root, ".score", HTMLElement),
      `${count(delivered, "order")} delivered and ${this.#open[step]} open. ${waiting}.`,
    );
    this.#tellFollowed(step, follow);
  }

  #tellFollowed(step: number, robot: number): void {
    const { episode } = this;
    const panel = find(this.root, ".followed", HTMLElement);
    panel.hidden = robot < 0 || robot >= episode.robots;
    if (panel.hidden) return;
    const { rules } = episode.replay.recipe;
    const waiting = episode.waiting.at(robot, step);
    const energy =
      rules.energy.capacity > 0
        ? ` It has ${episode.columns.energy.at(robot, step)} of ${rules.energy.capacity} units of energy left.`
        : "";
    const near = neighbours(episode, robot, step);
    const names = near.length === 1 ? `robot ${near[0]}` : `robots ${near.join(", ")}`;
    // A sensor that fails leaves no trace in the file.
    const failures =
      rules.sensor_dropout > 0 ? " Its sensors failed now and then, and the file does not say when." : "";
    write(find(panel, "h3", HTMLElement), `Robot ${robot}`);
    write(find(panel, ".going", HTMLElement), `It ${purpose(episode, robot, step)}.${energy}`);
    write(
      find(panel, ".did", HTMLElement),
      `In the last step it ${outcome(episode, robot, step)}.${waiting > 1 ? ` It has been waiting for ${waiting} steps.` : ""}`,
    );
    write(
      find(panel, ".sight", HTMLElement),
      `${near.length === 0 ? "No other robot is" : `It has ${names}`} within its ${rules.sensor_range === 1 ? "sensors" : `sensors, which reach ${rules.sensor_range} cells`}.${failures}`,
    );
  }

  #fillTable(table: HTMLTableElement, name: string): void {
    const names = this.episode.replay.recipe.rules.energy.capacity > 0 ? [...COLUMNS, "Energy"] : COLUMNS;
    const head = element("tr");
    for (const title of names) {
      const cell = element("th", title);
      cell.scope = "col";
      head.append(cell);
    }
    find(table, "thead", HTMLElement).append(head);
    write(
      find(table, "caption", HTMLElement),
      `Robots${name} in this step. Place is row, column and heading; orders are those delivered, and waits, the steps lost, until now.`,
    );
    const body = find(table, "tbody", HTMLElement);
    for (let robot = 0; robot < this.episode.robots; robot++) {
      const row = element("tr");
      const title = element("th", `${robot}`);
      title.scope = "row";
      row.append(title);
      const texts = names.slice(1).map((column) => {
        const text = document.createTextNode("");
        const cell = element("td", "", column === "Last step" ? "words" : "");
        cell.append(text);
        row.append(cell);
        return text;
      });
      body.append(row);
      this.#cells.push(texts);
      this.#rows.push(row);
    }
    const foot = element("tr");
    const title = element("th", "All of them");
    title.scope = "row";
    title.colSpan = 4;
    foot.append(title);
    for (const _ of ["Orders", "Waits"]) {
      const text = document.createTextNode("");
      const cell = element("td");
      cell.append(text);
      foot.append(cell);
      this.#totals.push(text);
    }
    if (names.length > COLUMNS.length) foot.append(element("td"));
    find(table, "tfoot", HTMLElement).append(foot);
  }
}

function pending(episode: Episode): Uint32Array {
  const more = new Int32Array(episode.steps + 1);
  for (const [, born, done] of episode.replay.orders) {
    more[born] = (more[born] ?? 0) + 1;
    if (done !== -1) more[done] = (more[done] ?? 0) - 1;
  }
  let open = 0;
  return Uint32Array.from(more, (change) => {
    open += change;
    return open;
  });
}

function about(file: string, { author, floor, recipe, robots, steps }: Replay): HTMLElement[] {
  const { players, weights } = author;
  const rules = Object.entries(recipe.rules).map(
    ([name, value]) => `${name} ${typeof value === "object" ? JSON.stringify(value) : value}`,
  );
  const facts: readonly (readonly [string, string])[] = [
    ["File", file],
    ["Moves the robots", player(players.controller)],
    ...(weights === null
      ? []
      : ([
          [
            "Trained in",
            `run ${weights.run}, seed ${weights.training_seed}, ${weights.decisions} decisions, weights ${weights.sha256}`,
          ],
        ] as const)),
    ["Hands out orders", player(players.dispatcher)],
    ["Simulator", `${player(players.simulator)}, version ${recipe.rules_version} of the rules`],
    [
      "Map",
      `${floor.name}, ${floor.rows.length} rows by ${floor.rows[0]?.length} columns, ${floor.seconds_per_step} s per step`,
    ],
    ["Length", `${robots} robots and ${steps} steps`],
    ["Rules", rules.join("; ")],
    [
      "Scenario",
      `warehouse ${recipe.env}, episode ${recipe.episode}, seed ${recipe.seed}, seed of the orders ${recipe.demand_seed}`,
    ],
    ["Recorded with", `swarmops ${recipe.package}, commit ${recipe.commit}`],
  ];
  return facts.flatMap(([name, value]) => [element("dt", name), element("dd", value)]);
}
