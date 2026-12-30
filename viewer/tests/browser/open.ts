// Opens in Chrome the page that goes inside the Python package, from the disk and without network.

import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after } from "node:test";
import { pathToFileURL } from "node:url";
import { type Browser, type BrowserContextOptions, chromium, type Page } from "playwright-core";

const built = readFileSync(new URL("../../../src/swarmops/replay/viewer.html", import.meta.url), "utf8");
const folder = mkdtempSync(join(tmpdir(), "viewer-"));
let browser: Browser | undefined;

after(async () => {
  await browser?.close();
  rmSync(folder, { recursive: true });
});

export type Files = Readonly<Record<string, Uint8Array>>;

/** Leaves a file on the disk, and says where. */
export function save(name: string, data: Uint8Array | string): string {
  const path = join(folder, name);
  writeFileSync(path, data);
  return path;
}

/** The page with these episodes inside, as `swarmops replay bundle` puts them. */
export function bundle(episodes: Files): string {
  const blocks = Object.entries(episodes).map(([name, data]) => {
    const safe = name
      .replaceAll("&", "&amp;")
      .replaceAll('"', "&quot;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;");
    return `<script type="application/gzip" data-episode="${safe}">${Buffer.from(data).toString("base64")}</script>`;
  });
  return built.replace("<!-- episodes -->", () => blocks.join(""));
}

export interface Opened {
  readonly page: Page;
  /** What went wrong without anybody seeing it, and what the page asked the network for. Nothing, in both cases. */
  readonly noise: readonly string[];
}

export async function open(html: string, options: BrowserContextOptions = {}): Promise<Opened> {
  browser ??= await chromium.launch({ channel: "chrome" });
  const context = await browser.newContext({ offline: true, reducedMotion: "reduce", ...options });
  const page = await context.newPage();
  const noise: string[] = [];
  page.on("pageerror", (error) => noise.push(`${error}`));
  page.on("console", (message) => noise.push(message.text()));
  page.on("request", (request) => {
    if (!request.url().startsWith("file:")) noise.push(request.url());
  });
  await page.goto(pathToFileURL(save("page.html", html)).href);
  return { page, noise };
}

/** Leaves a picture where SCREENSHOTS says, for somebody to look at. If `whole`, of a window as tall as the page. */
export async function picture(page: Page, name: string, whole = false): Promise<void> {
  const pictures = process.env.SCREENSHOTS;
  if (!pictures) return;
  mkdirSync(pictures, { recursive: true });
  for (let k = 0; whole && k < 2; k++) {
    // Twice, because with more room the plans grow.
    const [width, height] = await page.evaluate(() => [innerWidth, document.documentElement.scrollHeight] as const);
    await page.setViewportSize({ width, height });
    await settle(page);
  }
  await page.screenshot({ path: join(pictures, `${name}.png`) });
}

/** The page writes once per frame: this waits until it has said all that it had to say. */
export async function settle(page: Page): Promise<void> {
  await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
}

/** What is read in each place that the selector finds. */
export async function texts(page: Page, selector: string): Promise<string[]> {
  await settle(page);
  return page.locator(selector).allInnerTexts();
}

export async function text(page: Page, selector: string): Promise<string> {
  await settle(page);
  return page.locator(selector).innerText();
}

export async function stepOf(page: Page): Promise<number> {
  return Number((await text(page, "#status")).match(/Step (\d+) of/)?.[1]);
}

/** Goes from control to control, as somebody without a mouse does. */
export async function tabTo(page: Page, id: string): Promise<void> {
  for (let tabs = 0; tabs < 60; tabs++) {
    if ((await page.evaluate(() => document.activeElement?.id)) === id) return;
    await page.keyboard.press("Tab");
  }
  throw new Error(`nobody gets to #${id} with the keyboard`);
}
