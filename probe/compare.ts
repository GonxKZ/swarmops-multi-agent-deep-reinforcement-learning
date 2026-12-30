import { createReadStream } from "node:fs";
import { createInterface } from "node:readline";
import { Episode } from "../viewer/src/episode.ts";
import { Refused, read } from "../viewer/src/file.ts";
import { listed, names, summary } from "../viewer/src/words.ts";

const groups = new Map<string, string[]>();
const add = (group: string, line: string) => groups.set(group, [...(groups.get(group) ?? []), line]);
for await (const line of createInterface({ input: createReadStream("corpus.jsonl") })) {
  const { what, data, python } = JSON.parse(line) as { what: string; data: string; python: string | null };
  let viewer: string | null = null;
  try {
    const replay = await read(new Uint8Array(Buffer.from(data, "base64")));
    const episode = new Episode("", replay);
    names([replay, replay]);
    summary(episode);
    listed(replay.recipe.rules);
  } catch (error) {
    viewer = error instanceof Refused ? error.message : `CRASH ${error}`;
  }
  const both = `${what}\n      python: ${python?.slice(0, 160)}\n      viewer: ${viewer?.slice(0, 160)}`;
  if (viewer?.startsWith("CRASH")) add("0 the viewer crashes", both);
  else if (python === null && viewer === null) add("1 both open it", what);
  else if (python !== null && viewer === null) add("2 only Python refuses it", both);
  else if (python === null) add("3 only the viewer refuses it", both);
  else if (python === viewer) add("4 both refuse it, same words", what);
  else add("5 both refuse it, other words", both);
}
for (const [group, lines] of [...groups].sort()) {
  console.log(`\n## ${group}: ${lines.length}`);
  if (/^[0235]/.test(group)) {
    const seen = new Set<string>();
    for (const line of lines) {
      const kind = line.split("\n")[0]?.replace(/\.\d+/g, ".N") ?? "";
      const short = group.startsWith("5") ? (line.split("python: ")[1] ?? "").replace(/^[^:]*:/, "").replace(/\d+/g, "N") : kind;
      if (seen.has(short) || seen.size >= (group.startsWith("5") ? 12 : 60)) continue;
      seen.add(short);
      console.log(`  ${line}`);
    }
  }
}
