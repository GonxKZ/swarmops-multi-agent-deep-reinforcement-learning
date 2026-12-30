// Checks a value against a JSON schema. It knows the words that `swarmops.replay.schema` writes, and no others.

export interface Node {
  readonly $defs?: Readonly<Record<string, Node>>;
  readonly $ref?: string;
  readonly type?: string;
  readonly properties?: Readonly<Record<string, Node>>;
  readonly required?: readonly string[];
  readonly additionalProperties?: Node | boolean;
  readonly items?: Node;
  readonly prefixItems?: readonly Node[];
  readonly minItems?: number;
  readonly maxItems?: number;
  readonly anyOf?: readonly Node[];
  readonly const?: unknown;
  readonly enum?: readonly unknown[];
  readonly minimum?: number;
  readonly maximum?: number;
  readonly exclusiveMaximum?: number;
}

/** The first mistake: where it is, from the inside out, and what is wrong. */
interface Mistake {
  readonly place: string[];
  readonly text: string;
}
type Check = (value: unknown) => Mistake | null;
type Fields = Readonly<Record<string, unknown>>;

// A whole number that a double cannot tell from the next one is not the number of the file any more.
const TYPES: Readonly<Record<string, readonly [name: string, is: (value: unknown) => boolean]>> = {
  object: ["an object", (value) => typeof value === "object" && value !== null && !Array.isArray(value)],
  array: ["a list", Array.isArray],
  string: ["a string", (value) => typeof value === "string"],
  integer: ["a whole number", Number.isSafeInteger],
  number: ["a number", (value) => typeof value === "number"],
  boolean: ["true or false", (value) => typeof value === "boolean"],
  null: ["null", (value) => value === null],
};

/** Says what is wrong with a value, or null. */
export function compile(schema: Node): (value: unknown) => string | null {
  const known = new Map<string, Check>();

  function reference(name: string): Check {
    // Looked up when it is used: a definition may name one that comes later.
    return (value) => {
      let check = known.get(name);
      if (check === undefined) {
        const node = schema.$defs?.[name.replace("#/$defs/", "")];
        if (node === undefined) throw new Error(`the schema does not define ${name}`);
        check = build(node);
        known.set(name, check);
      }
      return check(value);
    };
  }

  function build(node: Node): Check {
    const { $defs, $ref, type, properties, required, additionalProperties, items, prefixItems, ...rest } = node;
    const { minItems, maxItems, anyOf, const: only, enum: some, minimum, maximum, exclusiveMaximum, ...unknown } = rest;
    for (const word of Object.keys(unknown)) throw new Error(`nobody checks ${word}`);
    const checks: Check[] = [];
    // The type goes first: the others take it for granted.
    if (type !== undefined) checks.push(ofType(type));
    if ($ref !== undefined) checks.push(reference($ref));
    if (properties !== undefined || typeof additionalProperties === "object") {
      const others = typeof additionalProperties === "object" ? build(additionalProperties) : additionalProperties;
      checks.push(ofFields(mapped(properties ?? {}), required ?? [], others));
    }
    if (minItems !== undefined || maxItems !== undefined) checks.push(ofLength(minItems ?? 0, maxItems ?? Infinity));
    if (prefixItems !== undefined) {
      const each = prefixItems.map(build);
      checks.push((value) => inside(value as unknown[], (index) => each[index]));
    }
    if (items !== undefined) {
      const each = build(items);
      checks.push((value) => inside(value as unknown[], () => each));
    }
    if (anyOf !== undefined) checks.push(ofAny(anyOf, anyOf.map(build)));
    if (only !== undefined) checks.push(when((value) => value === only, `${only}`));
    if (some !== undefined) checks.push(when((value) => some.includes(value), `one of ${some.join(", ")}`));
    if (minimum !== undefined) checks.push(when((value) => (value as number) >= minimum, `${minimum} or more`));
    if (maximum !== undefined) checks.push(when((value) => (value as number) <= maximum, `${maximum} or less`));
    if (exclusiveMaximum !== undefined) {
      checks.push(when((value) => (value as number) < exclusiveMaximum, `less than ${exclusiveMaximum}`));
    }
    return (value) => {
      for (const check of checks) {
        const mistake = check(value);
        if (mistake !== null) return mistake;
      }
      return null;
    };
  }

  function mapped(nodes: Readonly<Record<string, Node>>): ReadonlyMap<string, Check> {
    return new Map(Object.entries(nodes).map(([name, node]) => [name, build(node)]));
  }

  function ofAny(nodes: readonly Node[], checks: readonly Check[]): Check {
    const names = nodes.map((node) => TYPES[resolved(node).type ?? ""]?.[0] ?? "something else");
    return (value) => {
      const mistakes = checks.map((check) => check(value));
      if (mistakes.includes(null)) return null;
      // One that is right on the outside is the one that somebody meant.
      const close = mistakes.find((mistake) => mistake !== null && mistake.place.length > 0);
      return close ?? { place: [], text: `it should be ${names.join(" or ")}` };
    };
  }

  function resolved(node: Node): Node {
    return node.$ref === undefined ? node : (schema.$defs?.[node.$ref.replace("#/$defs/", "")] ?? {});
  }

  const check = build(schema);
  return (value) => {
    const mistake = check(value);
    if (mistake === null) return null;
    return mistake.place.length === 0 ? mistake.text : `${mistake.place.join(".")}: ${mistake.text}`;
  };
}

function when(holds: (value: unknown) => boolean, name: string): Check {
  const mistake = { place: [], text: `it should be ${name}` };
  return (value) => (holds(value) ? null : mistake);
}

function ofType(type: string): Check {
  const found = TYPES[type];
  if (found === undefined) throw new Error(`nobody checks the type ${type}`);
  return when(found[1], found[0]);
}

function ofLength(least: number, most: number): Check {
  const mistake = { place: [], text: `it should have ${least === most ? least : `from ${least} to ${most}`} values` };
  return (value) => {
    const { length } = value as unknown[];
    return length >= least && length <= most ? null : mistake;
  };
}

function ofFields(known: ReadonlyMap<string, Check>, required: readonly string[], others?: Check | boolean): Check {
  return (value) => {
    const fields = value as Fields;
    for (const name of required) if (!Object.hasOwn(fields, name)) return { place: [name], text: "it is missing" };
    for (const [name, inner] of Object.entries(fields)) {
      const check = known.get(name) ?? others;
      if (check === false) return { place: [name], text: "nobody knows what it is" };
      const mistake = typeof check === "function" ? check(inner) : null;
      if (mistake !== null) return { place: [name, ...mistake.place], text: mistake.text };
    }
    return null;
  };
}

function inside(values: readonly unknown[], checkOf: (index: number) => Check | undefined): Mistake | null {
  for (let index = 0; index < values.length; index++) {
    const mistake = checkOf(index)?.(values[index]) ?? null;
    if (mistake !== null) return { place: [`${index}`, ...mistake.place], text: mistake.text };
  }
  return null;
}
