import { readFileSync, writeFileSync } from "node:fs";

const edits = [
  ["viewer/src/file.ts", "  check(replay);\n  return replay;\n}\n", `  check(replay);
  if ((await fingerprint(replay.floor.rows)) !== replay.floor.sha256) {
    throw new Refused("the plan is not the one whose fingerprint it carries");
  }
  return replay;
}

/** As \`WarehouseMap.fingerprint\` has it. */
async function fingerprint(rows: readonly string[]): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(rows.join("\\n")));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, "0")).join("");
}
`],
  ["viewer/tests/broken.json", "\n]\n", `,
  {
    "name": "a plan without one of its walls",
    "message": "the plan is not the one whose fingerprint it carries",
    "set": { "floor.rows.3": ".........." }
  }
]
`],
  ["viewer/src/words.ts", "    weights === null ? \"\" : `training seed ${weights.training_seed}`,\n", `    weights === null ? "" : \`training seed \${weights.training_seed}\`,
    weights === null ? "" : \`configuration \${weights.run.slice(0, 8)}\`,
    weights === null ? "" : \`\${weights.decisions} decisions\`,
`],
  ["viewer/src/words.ts", "[\"rules\", unlike(({ recipe }) => recipe.rules)]", "[\"rules\", unlike(({ recipe }) => [recipe.rules_version, recipe.rules])]"],
  ["viewer/tests/words.test.ts", "  const ghost = by({", `  const policy = { controller: { name: "policy", options: {} } };
  assert.deepEqual(names([by(policy, weights), by(policy, { ...weights, run: "0123456789", decisions: 7 })]), [
    "Controller policy, configuration , 0 decisions",
    "Controller policy, configuration 01234567, 7 decisions",
  ]);
  const ghost = by({`],
  ["viewer/tests/words.test.ts", "  assert.deepEqual(differences(one, recipe({ env: 7 }))", `  assert.deepEqual(differences(one, recipe({ rules_version: 2 })), ["rules"]);
  assert.deepEqual(differences(one, recipe({ env: 7 }))`],
  ["viewer/src/episode.ts", "    for (let robot = 0; robot < this.robots; robot++) rests[this.columns.load.at(robot, 0)]?.add(0, -1);\n", ""],
  ["viewer/src/episode.ts", "      if (this.cells[cell] === Mark.STORAGE) rests.push(new Changes(cell));\n    }\n", `      if (this.cells[cell] === Mark.STORAGE) rests.push(new Changes(cell));
    }
    for (let robot = 0; robot < this.robots; robot++) rests[this.columns.load.at(robot, 0)]?.add(0, -1);
`],
  ["viewer/tests/episode.test.ts", "test(\"a shelf is requested from the step", `test("a shelf that is carried from the beginning is not in its place until it is put down", () => {
  const robot = { cell: [0, 0, 0], load: [0, 0, -1], events: [0, STOWED] };
  const shown = new Episode("", build(["X.G"], [robot]));
  assert.deepEqual(
    [0, 1, 2].map((step) => shown.shelfAt(0, step)),
    [-1, -1, 0],
  );
});

test("a shelf is requested from the step`],
  ["viewer/src/main.ts", "async function pick(input", "let chosen = 0; // files, up to now: only the last one is shown\n\nasync function pick(input"],
  ["viewer/src/main.ts", "  if (file === undefined) return;\n", "  if (file === undefined) return;\n  const mine = ++chosen;\n"],
  ["viewer/src/main.ts", "await read(new Uint8Array(await file.arrayBuffer())));\n", "await read(new Uint8Array(await file.arrayBuffer())));\n    if (mine !== chosen) return; // somebody has chosen another one meanwhile\n"],
  ["viewer/src/main.ts", "    refuse(file.name, error);\n", "    if (mine === chosen) refuse(file.name, error);\n"],
  ["src/swarmops/replay/pick.py", "    rows = list(_rows(path))\n    if not rows:\n", "    delivered = sorted(row.metrics[\"deliveries\"] for row in _rows(path))\n    if not delivered:\n"],
  ["src/swarmops/replay/pick.py", "    delivered = sorted(row.metrics[\"deliveries\"] for row in rows)\n", ""],
  ["src/swarmops/replay/pick.py", "(len(rows) - 1) // 2", "(len(delivered) - 1) // 2"],
  ["src/swarmops/replay/pick.py", "for row in rows if", "for row in _rows(path) if"],
];
for (const [path, from, to] of edits) {
  const whole = readFileSync(path, "utf8");
  if (whole.split(from).length !== 2) throw new Error(`${path}: ${whole.split(from).length - 1} times: ${from}`);
  writeFileSync(path, whole.replace(from, () => to));
}
