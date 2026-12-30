// Writes src/replay.ts, the types of an episode, out of the schema that Python makes of its contract. With --check it
// only says whether that file is the one of today.

import { readFileSync, writeFileSync } from "node:fs";
import schema from "../schema/replay.schema.json" with { type: "json" };
import type { Node } from "../src/schema.ts";

const FILE = new URL("../src/replay.ts", import.meta.url);
const definitions = schema.$defs as Record<string, Node>;

function type(node: Node): string {
  if (node.$ref !== undefined) {
    const name = node.$ref.replace("#/$defs/", "");
    const inner = definitions[name];
    if (inner === undefined) throw new Error(`the schema does not define ${name}`);
    return inner.properties === undefined ? type(inner) : name;
  }
  if (node.anyOf !== undefined) return node.anyOf.map(type).join(" | ");
  if (node.const !== undefined) return JSON.stringify(node.const);
  if (node.enum !== undefined) return node.enum.map((value) => JSON.stringify(value)).join(" | ");
  if (node.prefixItems !== undefined) return `readonly [${node.prefixItems.map(type).join(", ")}]`;
  if (node.items !== undefined) {
    const inner = type(node.items);
    return inner.includes(" ") ? `readonly (${inner})[]` : `readonly ${inner}[]`;
  }
  if (typeof node.additionalProperties === "object") {
    return `{ readonly [name: string]: ${type(node.additionalProperties)} }`;
  }
  return (
    { integer: "number", number: "number", string: "string", boolean: "boolean", null: "null" }[node.type ?? ""] ??
    "unknown"
  );
}

function describe(name: string, node: Node): string {
  const fields = Object.entries(node.properties ?? {}).map(
    ([field, inner]) => `  readonly ${field}: ${type(inner)};\n`,
  );
  return `export interface ${name} {\n${fields.join("")}}\n`;
}

const objects = Object.entries({ ...definitions, Replay: schema as Node }).filter(([, node]) => node.properties);
const text = [
  "// Written by scripts/types.ts out of schema/replay.schema.json. Nobody edits it.\n",
  ...objects.map(([name, node]) => describe(name, node)),
].join("\n");

if (!process.argv.includes("--check")) {
  writeFileSync(FILE, text);
} else if (readFileSync(FILE, "utf8") !== text) {
  console.error("src/replay.ts is not that of the schema: run `npm run types`");
  process.exitCode = 1;
}
