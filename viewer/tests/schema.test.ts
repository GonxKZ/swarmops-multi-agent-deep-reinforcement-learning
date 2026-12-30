import assert from "node:assert/strict";
import { test } from "node:test";
import { compile } from "../src/schema.ts";

const check = compile({
  $defs: { Row: { type: "array", items: { type: "integer" } } },
  type: "object",
  additionalProperties: false,
  required: ["name", "rows"],
  properties: {
    name: { type: "string" },
    rows: { type: "array", items: { $ref: "#/$defs/Row" } },
    share: { type: "number", minimum: 0, maximum: 1 },
    seed: { type: "integer", minimum: 0, exclusiveMaximum: 9 },
    tie: { type: "string", enum: ["random", "index"] },
    version: { type: "integer", const: 1 },
    pair: { type: "array", minItems: 2, maxItems: 2, prefixItems: [{ type: "integer" }, { type: "string" }] },
    weights: { anyOf: [{ $ref: "#/$defs/Row" }, { type: "null" }] },
    options: { type: "object", additionalProperties: { $ref: "#/$defs/Row" } },
  },
});
const good = { name: "a", rows: [[1, 2], []] };

test("what the schema describes is accepted", () => {
  assert.equal(check(good), null);
  const more = { share: 0.5, seed: 8, tie: "index", version: 1, pair: [1, "x"], weights: null, options: { a: [1] } };
  assert.equal(check({ ...good, ...more }), null);
});

for (const [field, value, message] of [
  ["name", 3, "name: it should be a string"],
  ["rows", [[1], [2, "3"]], "rows.1.1: it should be a whole number"],
  ["rows", [[1.5]], "rows.0.0: it should be a whole number"],
  ["rows", [[2 ** 60]], "rows.0.0: it should be a whole number"], // that is not the number of the file any more
  ["rows", { 0: [1] }, "rows: it should be a list"],
  ["rows", null, "rows: it should be a list"],
  ["share", 1.01, "share: it should be 1 or less"],
  ["share", -1, "share: it should be 0 or more"],
  ["share", null, "share: it should be a number"],
  ["seed", 9, "seed: it should be less than 9"],
  ["tie", "coin", "tie: it should be one of random, index"],
  ["version", 2, "version: it should be 1"],
  ["pair", [1], "pair: it should have 2 values"],
  ["pair", [1, "x", "y"], "pair: it should have 2 values"],
  ["pair", ["x", 1], "pair.0: it should be a whole number"],
  ["weights", 3, "weights: it should be a list or null"],
  ["weights", [true], "weights.0: it should be a whole number"],
  ["options", { "<b>": 1 }, "options.<b>: it should be a list"],
  ["colour", "red", "colour: nobody knows what it is"],
  ["__proto__", {}, "__proto__: nobody knows what it is"],
] as const) {
  test(`${field}: ${JSON.stringify(value)} is refused with its place`, () => {
    const text = JSON.stringify(good).replace("}", `,${JSON.stringify(field)}:${JSON.stringify(value)}}`);
    assert.equal(check(JSON.parse(field in good ? JSON.stringify({ ...good, [field]: value }) : text)), message);
  });
}

test("what is missing is named", () => {
  assert.equal(check({ name: "a" }), "rows: it is missing");
  assert.equal(check([]), "it should be an object");
});

test("a word that nobody checks is an error, so that the schema never says more than what is looked at", () => {
  assert.throws(() => compile({ type: "string", pattern: "^a" } as object), /pattern/);
});
