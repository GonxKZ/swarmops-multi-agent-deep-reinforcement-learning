import { test } from "node:test";
import { gzipSync } from "node:zlib";
import { bytes, edit, episode, said } from "../broken.ts";
import { bundle, open, save } from "./open.ts";

test("crypto.subtle from the disk", async (t) => {
  const { page } = await open(bundle({}));
  t.diagnostic(await page.evaluate(() => `${isSecureContext} ${typeof crypto.subtle?.digest}`));
});

test("A. a plan without its wall", async (t) => {
  const { page } = await open(bundle({ "a.swarm.json": bytes(edit(said("eventful"), { set: { "floor.rows.3": ".........." } })) }));
  await page.waitForTimeout(500);
  t.diagnostic(JSON.stringify([await page.locator("#title").innerText(), await page.locator("#problem").innerText()]));
});

test("L. a large file and then a small one", async (t) => {
  const { page } = await open(bundle({}));
  const slow = save("first.swarm.json", JSON.stringify(said("crowded")) + " ".repeat(30_000_000));
  const quick = save("last.swarm.json.gz", episode("uncoordinated"));
  await page.locator("#open").setInputFiles(slow);
  await page.locator("#open").setInputFiles(quick);
  await page.waitForTimeout(6000);
  t.diagnostic(`shown: ${await page.locator("#title").innerText()} / ${await page.locator("dd").first().textContent()}`);
});

for (const [what, field] of [["name of the map", "floor.name"], ["format", "format"], ["package", "recipe.package"]] as const) {
  test(`K. 30 MB in the ${what}`, async (t) => {
    const { page } = await open(bundle({}));
    const data = gzipSync(JSON.stringify(edit(said("eventful"), { set: { [field]: "x".repeat(30_000_000) } })));
    const file = save("long.swarm.json.gz", data);
    const begin = Date.now();
    const done = (async () => {
      await page.locator("#open").setInputFiles(file);
      await page.waitForFunction(() => document.querySelector("#title")?.textContent !== "SwarmOps viewer" || document.querySelector("#problem")?.textContent !== "", null, { timeout: 90_000 });
      await page.evaluate(() => new Promise((end) => requestAnimationFrame(() => requestAnimationFrame(end))));
      return "answers again";
    })().catch((error) => `${error}`.slice(0, 200));
    const late = new Promise<string>((end) => setTimeout(end, 90_000, "still busy after 90 s"));
    t.diagnostic(`${data.length} bytes: ${await Promise.race([done, late])}, ${Date.now() - begin} ms`);
  });
}
