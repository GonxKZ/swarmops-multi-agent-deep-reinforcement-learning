import assert from "node:assert/strict";
import { test } from "node:test";
import { gzipSync } from "node:zlib";
import { LARGEST, Refused, read } from "../src/file.ts";
import { bomb, bytes, cases, episode, said, spoil } from "./broken.ts";

const eventful = episode("eventful");

test("an episode is read whole, compressed or not", async () => {
  assert.deepEqual(await read(eventful), said("eventful"));
  assert.deepEqual(await read(bytes(said("eventful"))), said("eventful"));
});

for (const change of cases) {
  test(`${change.name} is refused with the words of Python`, async () => {
    await assert.rejects(read(spoil(change)), (error) => {
      assert.ok(error instanceof Refused, `${error}`);
      assert.ok(error.message.includes(change.message), error.message);
      return true;
    });
  });
}

test("a file cut short, damaged or with something after the end is refused, wherever it is", async () => {
  const cuts = [10, 11, 100, eventful.length - 9, eventful.length - 1].map((length) => eventful.slice(0, length));
  const flipped = eventful.slice();
  flipped[300] = (flipped[300] as number) ^ 0xff;
  for (const data of [...cuts, flipped, Buffer.concat([eventful, Buffer.from("more")])]) {
    await assert.rejects(read(new Uint8Array(data)), /^Refused: the file has been cut short or is damaged$/);
  }
});

test("a file that would fill the memory is refused as soon as it passes the limit", async () => {
  const tenGigabytes = await bomb(10_000);
  assert.ok(tenGigabytes.length < 2 ** 24);
  await assert.rejects(read(tenGigabytes), /32 MB/);
  await assert.rejects(read(new Uint8Array(LARGEST + 1).fill(32)), /32 MB/);
  // One that just fits is told what is wrong with it.
  await assert.rejects(read(new Uint8Array(gzipSync(Buffer.alloc(LARGEST, " ")))), /not an episode/);
});

test("a plan with more cells than numbers is refused", async () => {
  const whole = said("eventful") as { floor: { rows: string[] } };
  whole.floor.rows = Array(300).fill(".".repeat(300));
  await assert.rejects(read(bytes(whole)), /more than the 65535 cells/);
});
