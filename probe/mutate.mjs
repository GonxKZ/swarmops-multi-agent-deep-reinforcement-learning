import { spawnSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";

const run = (...args) => spawnSync("node", args, { encoding: "utf8" });
const failed = ({ stdout }) => [...new Set([...stdout.matchAll(/^✖ (.*?) \(/gm)].map(([, name]) => name))];
const spoil = [
  ["lanes.ts", "return Math.round(((x - THUMB / 2) / (width - THUMB)) * last);", "return 0;"],
  ["lanes.ts", "for (const { step } of episode.deliveries) paper.fillRect(across(step, last, width) - 1, 0, 2, TICK);", ""],
  ["draw.ts", "if (cell.at(robot, step) === row * this.#episode.width + column) return robot;", ""],
  ["draw.ts", "  paintScene(context(canvas), episode, view, size, { ...look, heat: 0 });", ""],
  ["draw.ts", "    paintGoal(context, place(there), size);", ""],
  ["draw.ts", "waiting: episode.waiting.at(robot, step) >= LONG,", "waiting: false,"],
  ["draw.ts", "broken: episode.busyWith(robot, step) === Event.FAULT,", "broken: false,"],
  ["episode.ts", "for (let robot = 0; robot < this.robots; robot++) rests[this.columns.load.at(robot, 0)]?.add(0, -1);", ""],
  ["card.ts", "[episode.delivered(robot, step), episode.waited(robot, step)] as const", "[episode.waited(robot, step), episode.delivered(robot, step)] as const"],
];
for (const [file, from, to] of spoil) {
  const path = `src/${file}`;
  const whole = readFileSync(path, "utf8");
  if (whole.split(from).length !== 2) throw new Error(`${file}: ${from}`);
  writeFileSync(path, whole.replace(from, () => to));
  let who = failed(run("--test", "tests/*.test.ts"));
  let where = "node";
  if (who.length === 0) {
    const built = run("scripts/build.ts");
    if (built.status !== 0) console.log(built.stderr.slice(0, 500));
    where = "Chrome";
    who = failed(run("--test", "tests/browser/page.test.ts"));
  }
  console.log(`${who.length === 0 ? "NOBODY NOTICES" : `noticed in ${where}`}: ${file}: ${from.trim().slice(0, 90)}\n    ${who.slice(0, 3).join(" | ")}`);
  writeFileSync(path, whole);
}
