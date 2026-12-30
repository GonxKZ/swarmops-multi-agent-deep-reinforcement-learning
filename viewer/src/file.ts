// Reads an episode. The file may come from anywhere: whatever is wrong with it ends in a sentence for people.

import schema from "../schema/replay.schema.json" with { type: "json" };
import { check } from "./check.ts";
import { Refused } from "./refused.ts";
import type { Replay } from "./replay.ts";
import { compile } from "./schema.ts";

export { Refused };

export const LARGEST = 32 * 2 ** 20; // bytes once inflated, as in `swarmops.replay.files`
const TOO_LARGE = "the episode takes more than 32 MB once inflated";
const mistake = compile(schema);

export async function read(data: Uint8Array<ArrayBuffer>): Promise<Replay> {
  const inflated = data[0] === 0x1f && data[1] === 0x8b ? await inflate(data) : data;
  if (inflated.length > LARGEST) throw new Refused(TOO_LARGE);
  if (inflated.length === 0) throw new Refused("the file is empty");
  const said = parse(inflated);
  const { format, version } = said;
  if (typeof format !== "string" || typeof version !== "number") {
    throw new Refused("this is not an episode: it does not say its format and its version");
  }
  if (format !== "swarmops-replay") throw new Refused(`this is not an episode: its format is '${format}'`);
  if (version !== 1) throw new Refused(`the episode is of version ${version}, and this program only knows version 1`);
  const wrong = mistake(said);
  if (wrong !== null) throw new Refused(wrong);
  const replay = said as unknown as Replay; // that is what the schema says
  check(replay);
  return replay;
}

function parse(data: Uint8Array): Record<string, unknown> {
  let said: unknown;
  try {
    said = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(data));
  } catch {
    throw new Refused("this is not an episode: it is not JSON");
  }
  if (typeof said !== "object" || said === null) throw new Refused("this is not an episode: it is not a JSON object");
  return said as Record<string, unknown>;
}

async function inflate(data: Uint8Array<ArrayBuffer>): Promise<Uint8Array> {
  const reader = new Blob([data]).stream().pipeThrough(new DecompressionStream("gzip")).getReader();
  const chunks: Uint8Array[] = [];
  let size = 0;
  try {
    for (let next = await reader.read(); !next.done; next = await reader.read()) {
      size += next.value.length;
      if (size > LARGEST) break;
      chunks.push(next.value);
    }
  } catch {
    throw new Refused("the file has been cut short or is damaged"); // a browser does not say which
  }
  if (size > LARGEST) {
    await reader.cancel().catch(() => undefined); // what was still to come does not matter
    throw new Refused(TOO_LARGE);
  }
  const whole = new Uint8Array(size);
  let end = 0;
  for (const chunk of chunks) {
    whole.set(chunk, end);
    end += chunk.length;
  }
  return whole;
}
