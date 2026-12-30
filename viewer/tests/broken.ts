// What the tests of the viewer open. `tests/replay/test_viewer_files.py` spoils the same episode in the same way.

import { readFileSync } from "node:fs";
import { constants, createGzip, gunzipSync } from "node:zlib";

export interface Case {
  readonly name: string;
  readonly message: string;
  readonly set?: Readonly<Record<string, unknown>>;
  readonly remove?: string;
  readonly text?: string;
  readonly times?: number;
  readonly encoding?: "latin-1";
}

export const cases: readonly Case[] = JSON.parse(readFileSync(new URL("broken.json", import.meta.url), "utf8"));

export function episode(name: string): Uint8Array<ArrayBuffer> {
  return new Uint8Array(readFileSync(new URL(`episodes/${name}.swarm.json.gz`, import.meta.url)));
}

/** The episode as JSON, to change something in it. */
export function said(name: string): Record<string, unknown> {
  return JSON.parse(gunzipSync(episode(name)).toString("utf8"));
}

export function bytes(value: unknown): Uint8Array<ArrayBuffer> {
  return new TextEncoder().encode(JSON.stringify(value));
}

/** Changes what is in some places, such as `columns.cell.0.5`. */
export function edit(whole: Record<string, unknown>, change: Pick<Case, "set" | "remove">): Record<string, unknown> {
  // biome-ignore lint/suspicious/noExplicitAny: it goes through whatever the file has
  const inside = (path: string): [any, string] => {
    const names = path.split(".");
    const last = names.pop() as string;
    // biome-ignore lint/suspicious/noExplicitAny: the same
    return [names.reduce((node: any, name) => node[name], whole), last];
  };
  for (const [path, value] of Object.entries(change.set ?? {})) {
    const [node, name] = inside(path);
    node[name] = value;
  }
  if (change.remove !== undefined) {
    const [node, name] = inside(change.remove);
    if (Array.isArray(node)) node.splice(Number(name), 1);
    else delete node[name];
  }
  return whole;
}

export function spoil(change: Case): Uint8Array<ArrayBuffer> {
  if (change.text === undefined) return bytes(edit(said("eventful"), change));
  return new Uint8Array(Buffer.from(change.text.repeat(change.times ?? 1), change.encoding ? "latin1" : "utf8"));
}

/** A file of some ten kilobytes for every ten megabytes of blanks: a block that leans on nothing before it, repeated. */
export async function bomb(megabytes: number): Promise<Uint8Array<ArrayBuffer>> {
  const squeeze = createGzip({ level: 9 });
  const chunks: Buffer[] = [];
  squeeze.on("data", (chunk: Buffer) => chunks.push(chunk));
  const megabyte = async (): Promise<Buffer> => {
    chunks.length = 0;
    squeeze.write(Buffer.alloc(2 ** 20, " "));
    await new Promise<void>((done) => squeeze.flush(constants.Z_FULL_FLUSH, () => done()));
    return Buffer.concat(chunks);
  };
  const first = await megabyte(); // with the header
  const another = await megabyte();
  return new Uint8Array(Buffer.concat([first, ...Array(megabytes - 1).fill(another)]));
}
