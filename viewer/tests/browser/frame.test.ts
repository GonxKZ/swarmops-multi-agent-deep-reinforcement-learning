import assert from "node:assert/strict";
import { test } from "node:test";
import { episode } from "../broken.ts";
import { bundle, open } from "./open.ts";

test("a frame with 64 robots that never stop takes less than 16 ms, half of the times", async (context) => {
  const { page } = await open(bundle({}), {
    reducedMotion: "no-preference",
    viewport: { width: 1280, height: 720 },
  });
  // The page is not told that it is being measured. Reading a pixel makes the browser finish what it has been told to
  // draw, which otherwise would be left for later and for nobody to count.
  await page.addInitScript(() => {
    const later = requestAnimationFrame.bind(window);
    const spent: number[] = [];
    Object.assign(window, { spent });
    window.requestAnimationFrame = (draw) =>
      later((now) => {
        const start = performance.now();
        draw(now);
        const canvas = document.querySelector<HTMLCanvasElement>(".plan");
        canvas?.getContext("2d")?.getImageData(0, 0, 1, 1);
        if (canvas) spent.push(performance.now() - start);
      });
  });
  const loaded = page.waitForFunction(() => document.querySelectorAll(".card").length === 1);
  await page.reload();
  await page.locator("#open").setInputFiles({
    name: "crowded.swarm.json.gz",
    mimeType: "application/gzip",
    buffer: Buffer.from(episode("crowded")),
  });
  await loaded;
  await page.locator("#follow").selectOption("7");
  const read = (): Promise<number[]> => page.evaluate(() => (window as unknown as { spent: number[] }).spent);
  await page.waitForFunction(() => (window as unknown as { spent: number[] }).spent.length > 200, null, {
    timeout: 60_000,
  });
  const spent = (await read()).slice(20).sort((one, other) => one - other); // the first ones also prepare the page
  const median = spent[Math.floor(spent.length / 2)] ?? Number.POSITIVE_INFINITY;
  const slow = spent[Math.floor(spent.length * 0.95)];
  context.diagnostic(`${spent.length} frames: median ${median.toFixed(1)} ms, 95 % under ${slow?.toFixed(1)} ms`);
  assert.ok(median < 16, `${median} ms`);
});
