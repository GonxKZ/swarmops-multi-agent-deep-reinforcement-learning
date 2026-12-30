// The page: opens episodes, keeps the time, and tells every part of the page what to show.

import { Card } from "./card.ts";
import { Clock } from "./clock.ts";
import { element, find, write } from "./dom.ts";
import { Episode, most } from "./episode.ts";
import { LARGEST, read } from "./file.ts";
import { across, drawLane, stepAt } from "./lanes.ts";
import { Refused } from "./refused.ts";
import { showScale, showSigns } from "./signs.ts";
import { count, differences, names, news } from "./words.ts";

const SPEEDS = [1, 2, 4, 8, 16, 32, 64]; // steps per second
const TOLD_EVERY = 250; // ms. Nobody reads a table that changes sixty times per second
const SMALLEST = 180; // px that a plan takes even if it does not fit over the controls
const LETTERS = ["A", "B"];

const get = <T extends Element>(id: string, type: abstract new () => T): T => find(document, `#${id}`, type);
const page = {
  title: get("title", HTMLElement),
  open: get("open", HTMLInputElement),
  second: get("second", HTMLElement),
  beside: get("beside", HTMLInputElement),
  alone: get("alone", HTMLButtonElement),
  problem: get("problem", HTMLElement),
  intro: get("intro", HTMLElement),
  shown: get("shown", HTMLElement),
  warning: get("warning", HTMLElement),
  follow: get("follow", HTMLSelectElement),
  speed: get("speed", HTMLSelectElement),
  heat: get("heat", HTMLInputElement),
  scale: get("scale", HTMLElement),
  waited: get("waited", HTMLElement),
  ramp: get("ramp", HTMLElement),
  colours: get("colours", HTMLCanvasElement),
  most: get("most", HTMLElement),
  cards: get("cards", HTMLElement),
  signs: get("signs", HTMLElement),
  transport: get("transport", HTMLElement),
  lanes: get("lanes", HTMLElement),
  step: get("step", HTMLInputElement),
  back: get("back", HTMLButtonElement),
  play: get("play", HTMLButtonElement),
  on: get("on", HTMLButtonElement),
  marks: get("marks", HTMLSelectElement),
  previous: get("previous", HTMLButtonElement),
  next: get("next", HTMLButtonElement),
  status: get("status", HTMLElement),
  card: get("card", HTMLTemplateElement),
};
const still = matchMedia("(prefers-reduced-motion: reduce)");
const clock = new Clock(0);
let cards: Card[] = [];
let hands: HTMLElement[] = []; // on the timeline, where the time is
let marks: Readonly<Record<string, readonly number[]>> = {};
let hottest = 0; // steps waited in the worst cell: two episodes share it, so that a colour is the same in both

// --- frames ----------------------------------------------------------------------------------------------------------

let waiting = false; // for the next frame
let before = 0;
let told = Number.NEGATIVE_INFINITY;
let stale = true; // the size of the page has changed

function ask(): void {
  if (waiting) return;
  waiting = true;
  requestAnimationFrame(frame);
}

function frame(now: number): void {
  waiting = false;
  if (cards.length === 0) return;
  const played = clock.playing;
  clock.advance(now - before);
  before = now;
  if (stale) fit();
  const follow = Number(page.follow.value);
  const time = still.matches ? clock.step : clock.position;
  const heat = page.heat.checked ? hottest : 0;
  for (const card of cards) card.draw({ time: Math.min(time, card.episode.steps), follow, heat });
  for (const hand of hands) hand.style.left = `${across(time, clock.last, page.lanes.clientWidth)}px`;
  page.step.value = `${clock.step}`;
  if (!clock.playing || now - told > TOLD_EVERY) tell(now, follow);
  if (played && !clock.playing) say("That is the end.");
  if (clock.playing) ask();
}

function tell(now: number, follow: number): void {
  told = now;
  for (const card of cards) card.tell(clock.step, follow);
  write(page.play, clock.playing ? "Pause" : "Play");
  page.step.ariaValueText = `${clock.step} of ${clock.last}`;
  if (clock.playing) write(page.status, where());
}

function fit(): void {
  stale = false;
  const [first] = cards;
  if (first === undefined) return;
  // Between the plan and the controls, which are always in sight. On a phone it is the width that decides.
  const top = first.floor.getBoundingClientRect().top + scrollY;
  const room = Math.max(SMALLEST, innerHeight - page.transport.offsetHeight - top - 12);
  for (const card of cards) card.fit(room);
  for (const [k, canvas] of [...page.lanes.querySelectorAll("canvas")].entries()) {
    const card = cards[k];
    if (card) drawLane(canvas, card.episode, clock.last, page.lanes.clientWidth);
  }
}

// --- what somebody does ----------------------------------------------------------------------------------------------

function where(): string {
  return `Step ${clock.step} of ${clock.last}.`;
}

function go(step: number, first = ""): void {
  clock.go(step);
  say(first);
  ask();
}

/** What has just happened, for whoever does not see the plan. While it plays nobody is told, or it would never end. */
function say(first = ""): void {
  const follow = Number(page.follow.value);
  const told = cards.map(({ episode }, k) => {
    const line = news(episode, Math.min(clock.step, episode.steps), follow);
    return cards.length > 1 && line !== "" ? `${LETTERS[k]}: ${line}` : line;
  });
  page.status.ariaLive = "polite";
  write(page.status, [first, where(), ...told].filter((part) => part !== "").join(" "));
}

function toggle(): void {
  if (clock.playing) {
    clock.pause();
    say();
  } else {
    clock.play();
    before = performance.now();
    page.status.ariaLive = "off";
  }
  told = Number.NEGATIVE_INFINITY;
  ask();
}

function jump(direction: 1 | -1): void {
  const steps = marks[page.marks.value] ?? [];
  const found = direction === 1 ? steps.find((step) => step > clock.step) : steps.findLast((step) => step < clock.step);
  if (found !== undefined) go(found);
  else go(clock.step, `There is no ${mark()} ${direction === 1 ? "after" : "before"} this step.`);
}

/** What is chosen to jump to. */
function mark(): string {
  return page.marks.selectedOptions[0]?.text ?? "";
}

function label(): void {
  page.previous.ariaLabel = `Previous ${mark()}`;
  page.next.ariaLabel = `Next ${mark()}`;
}

// --- episodes --------------------------------------------------------------------------------------------------------

function show(episodes: readonly Episode[]): void {
  const both = episodes.length > 1;
  const titles = names(episodes.map(({ replay }) => replay));
  cards = episodes.map((episode, k) => {
    return new Card(page.card, episode, titles[k] ?? "", both ? (LETTERS[k] ?? "") : "", follow);
  });
  clock.last = most(episodes.map(({ steps }) => steps));
  page.step.max = `${clock.last}`;
  marks = Object.fromEntries(
    (["deliveries", "faults", "waits"] as const).map((kind) => {
      const steps = episodes.flatMap((episode) =>
        episode[kind].map((mark) => ("step" in mark ? mark.step : mark.from)),
      );
      return [kind, [...new Set(steps)].sort((one, other) => one - other)];
    }),
  );

  const title = [
    ...new Set(
      episodes.map(
        ({ replay, robots, steps }) => `${replay.floor.name}: ${count(robots, "robot")}, ${count(steps, "step")}`,
      ),
    ),
  ].join(" and ");
  write(page.title, title);
  document.title = `${title} - SwarmOps`;
  const [one, other] = episodes;
  const unlike = one && other ? differences(one.replay, other.replay) : [];
  page.warning.hidden = unlike.length === 0;
  write(page.warning, `These two episodes are not the same scenario: they differ in the ${unlike.join(", the ")}.`);

  hottest = most(episodes.map(({ heat }) => most(heat)));
  write(page.waited, hottest === 0 ? "Nobody has waited." : "Steps waited in each cell, in the whole episode:");
  page.ramp.hidden = hottest === 0;
  write(page.most, `${hottest}`);

  const chosen = page.follow.value;
  const robots = most(episodes.map((episode) => episode.robots));
  page.follow.replaceChildren(
    new Option("nobody", "-1"),
    ...Array.from({ length: robots }, (_, robot) => new Option(`robot ${robot}`, `${robot}`)),
  );
  page.follow.value = Number(chosen || -1) < robots ? chosen || "-1" : "-1";

  page.shown.classList.toggle("two", both);
  page.cards.replaceChildren(...cards.map(({ root }) => root));
  hands = [];
  page.lanes.replaceChildren(
    ...cards.map((_, k) => {
      const lane = element("div", "", "lane");
      const hand = element("div", "", "hand");
      hands.push(hand);
      lane.append(element("span", both ? (LETTERS[k] ?? "") : "", "letter"), element("canvas"), hand);
      return lane;
    }),
  );
  sizes.disconnect();
  sizes.observe(page.transport);
  for (const { floor } of cards) sizes.observe(floor);
  page.intro.hidden = true;
  page.shown.hidden = false;
  page.second.hidden = false;
  page.alone.hidden = !both;
  if (!clock.playing) say();
  changed();
}

function follow(robot: number): void {
  page.follow.value = `${robot}`;
  if (!clock.playing) say();
  ask();
}

function changed(): void {
  stale = true;
  document.documentElement.style.setProperty("--controls", `${page.transport.offsetHeight}px`);
  ask();
}

const sizes = new ResizeObserver(changed);

/** Whatever happens, the page says it. */
function refuse(name: string, error: unknown): void {
  const reason = error instanceof Refused ? error.message : `there is a mistake in this page, ${error}`;
  const news = `${name} cannot be shown: ${reason}.`;
  const said = page.problem.textContent ?? "";
  if (!said.includes(news)) write(page.problem, `${said} ${news}`.trim()); // one of each: there may be two episodes
}

async function pick(input: HTMLInputElement, k: 0 | 1): Promise<void> {
  const file = input.files?.[0];
  input.value = ""; // so that the same file can be opened again
  if (file === undefined) return;
  write(page.problem, "");
  try {
    if (file.size > LARGEST) throw new Refused("it is larger than 32 MB");
    const episode = new Episode(file.name, await read(new Uint8Array(await file.arrayBuffer())));
    const episodes = cards.map((card) => card.episode).slice(0, k);
    if (k === 0) clock.go(0);
    show([...episodes, episode]);
    if (k === 0) begin();
  } catch (error) {
    refuse(file.name, error);
  }
}

/** The episodes that `swarmops replay bundle` has put in the page. */
async function start(): Promise<void> {
  const episodes: Episode[] = [];
  for (const block of document.querySelectorAll<HTMLElement>("script[data-episode]")) {
    const name = block.dataset.episode ?? "";
    try {
      const data = Uint8Array.from(atob(block.textContent ?? ""), (letter) => letter.charCodeAt(0));
      episodes.push(new Episode(name, await read(data)));
    } catch (error) {
      refuse(name, error instanceof DOMException ? new Refused("the page has been cut short or is damaged") : error);
    }
  }
  if (episodes.length > 0) {
    show(episodes.slice(0, LETTERS.length));
    begin();
  }
}

/** Nothing moves by itself for whoever has asked the system for that. */
function begin(): void {
  if (!still.matches) toggle();
}

for (const speed of SPEEDS) page.speed.add(new Option(`${count(speed, "step")}/s`, `${speed}`));
page.speed.value = `${clock.speed}`;
showScale(page.colours);
showSigns(page.signs);
label();
page.open.addEventListener("change", () => void pick(page.open, 0));
page.beside.addEventListener("change", () => void pick(page.beside, 1));
page.alone.addEventListener("click", () => {
  show(cards.slice(0, 1).map(({ episode }) => episode));
  page.open.focus(); // the button that had it is not there any more
});
page.step.addEventListener("input", () => go(page.step.valueAsNumber));
page.back.addEventListener("click", () => go(clock.step - 1));
page.on.addEventListener("click", () => go(clock.step + 1));
page.play.addEventListener("click", toggle);
page.previous.addEventListener("click", () => jump(-1));
page.next.addEventListener("click", () => jump(1));
page.speed.addEventListener("change", () => {
  clock.speed = Number(page.speed.value);
});
page.follow.addEventListener("change", () => follow(Number(page.follow.value)));
page.marks.addEventListener("change", label);
page.heat.addEventListener("change", () => {
  page.scale.hidden = !page.heat.checked;
  changed();
});
page.lanes.addEventListener("click", ({ clientX }) => {
  const { left, width } = page.lanes.getBoundingClientRect();
  go(stepAt(clientX - left, clock.last, width));
});
still.addEventListener("change", ask);
addEventListener("resize", changed);
addEventListener("error", ({ message }) => refuse("The episode", message));
addEventListener("unhandledrejection", ({ reason }) => refuse("The episode", reason));
void start();
