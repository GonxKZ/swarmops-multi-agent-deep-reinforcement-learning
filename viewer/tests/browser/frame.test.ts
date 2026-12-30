import assert from "node:assert/strict";
import { test } from "node:test";
import { episode } from "../broken.ts";
import { bundle, open, stepOf } from "./open.ts";

test("a frame with 64 robots that never stop takes less than 16 ms, half of the times", async (context) => {
  const { page } = await open(bundle({ "crowded.swarm.json.gz": episode("crowded") }), {
    viewport: { width: 1280, height: 720 },
  });
  await page.locator("#follow").selectOption("7");
  // The page is not told that it is being measured. Reading a pixel makes the browser finish what it has been told to
  // draw, which otherwise would be left for later and for nobody to count.
  await page.evaluate(() => {
    const spent: number[] = [];
    Object.assign(window, { spent });
    const copy = CanvasRenderingContext2D.prototype.drawImage;
    const drawn: CanvasRenderingContext2D[] = [];
    CanvasRenderingContext2D.prototype.drawImage = function (this: CanvasRenderingContext2D, ...what: unknown[]) {
      drawn.push(this); // every frame of the plan begins like this
      Reflect.apply(copy, this, what);
    };
    const later = requestAnimationFrame.bind(window);
    window.requestAnimationFrame = (draw) =>
      later((now) => {
        drawn.length = 0;
        const start = performance.now();
        draw(now);
        if (drawn.length === 0) return; // somebody else's: Playwright asks for frames too
        for (const plan of drawn) plan.getImageData(0, 0, 1, 1);
        spent.push(performance.now() - start);
      });
  });
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.locator("#play").click();
  await page.waitForTimeout(6000);
  const spent = await page.evaluate(() => (window as unknown as { spent: number[] }).spent);
  assert.ok((await stepOf(page)) > 20);
  assert.ok(spent.length > 30, `${spent.length} frames`);
  spent.sort((one, other) => one - other);
  const [half, most] = [0.5, 0.95].map((part) => spent[Math.floor(spent.length * part)] ?? Number.POSITIVE_INFINITY);
  context.diagnostic(`${spent.length} frames: median ${half?.toFixed(1)} ms, 95 % under ${most?.toFixed(1)} ms`);
  assert.ok((half ?? Number.POSITIVE_INFINITY) < 16, `${half} ms`);
});
