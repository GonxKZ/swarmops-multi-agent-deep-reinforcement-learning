import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { test } from "node:test";
import type { AxeResults } from "axe-core";
import type { Page } from "playwright-core";
import { Episode } from "../../src/episode.ts";
import { read } from "../../src/file.ts";
import { bomb, bytes, edit, episode, said } from "../broken.ts";
import { bundle, open, picture, save, settle, stepOf, tabTo, text, texts } from "./open.ts";

const jam = { "jam.swarm.json.gz": episode("uncoordinated") };
const both = { ...jam, "ghost.swarm.json.gz": episode("ghost") };
const eventful = { "eventful.swarm.json.gz": episode("eventful") };

// --- the keyboard ----------------------------------------------------------------------------------------------------

test("it opens from the disk, starts by itself, and is played with the keyboard alone", async () => {
  const { page, noise } = await open(bundle(jam), { reducedMotion: "no-preference" });
  await page.waitForFunction(() => Number(document.querySelector<HTMLInputElement>("#step")?.value) > 2);
  assert.equal(await text(page, "#play"), "Pause");
  await tabTo(page, "play");
  await page.keyboard.press("Space");
  assert.equal(await text(page, "#play"), "Play");
  const here = await stepOf(page);
  await page.waitForTimeout(400);
  assert.equal(await stepOf(page), here);

  await tabTo(page, "on");
  await page.keyboard.press("Enter");
  assert.equal(await stepOf(page), here + 1);
  await tabTo(page, "step");
  await page.keyboard.press("Home");
  assert.equal(await stepOf(page), 0);
  await page.keyboard.press("ArrowRight");
  await page.keyboard.press("ArrowRight");
  assert.equal(await stepOf(page), 2);
  await page.keyboard.press("End");
  assert.equal(await stepOf(page), 500);
  await tabTo(page, "back");
  await page.keyboard.press("Enter");
  assert.equal(await stepOf(page), 499);

  await tabTo(page, "speed");
  await page.keyboard.press("6"); // the option that begins like that: 64 steps per second
  await tabTo(page, "step");
  await page.keyboard.press("Home");
  await tabTo(page, "play");
  await page.keyboard.press("Enter");
  assert.equal(await text(page, "#play"), "Pause");
  await page.locator("#play").filter({ hasText: "Play" }).waitFor({ timeout: 60_000 });
  assert.equal(await stepOf(page), 500);
  assert.match(await text(page, "#status"), /That is the end/);
  assert.deepEqual(noise, []);
});

test("the marks are visited with the keyboard, and the page says so when there are no more", async () => {
  const { page } = await open(bundle(eventful));
  const visit = async (id: string): Promise<number> => {
    await tabTo(page, id);
    await page.keyboard.press("Enter");
    return stepOf(page);
  };
  assert.deepEqual([await visit("next"), await visit("next"), await visit("previous")], [18, 25, 18]);
  assert.match(await text(page, "#status"), /Step 18 of 150\. Robot 1 delivered\.$/);
  await tabTo(page, "marks");
  await page.keyboard.press("f");
  assert.deepEqual([await visit("next"), await visit("next")], [20, 25]);
  assert.match(await text(page, "#status"), /Step 25 of 150\. Robot 3 delivered\. Robot 0 broke down\.$/);
  await tabTo(page, "marks");
  await page.keyboard.press("l");
  assert.equal(await page.getByRole("button", { name: "Next long wait" }).count(), 1);
  assert.deepEqual([await visit("next"), await visit("previous"), await visit("previous")], [30, 21, 21]);
  assert.match(await text(page, "#status"), /There is no long wait before this step/);
});

test("a robot is chosen with the keyboard, and the page tells where it goes and why it does not advance", async () => {
  const { page } = await open(bundle(jam));
  assert.equal(await page.locator(".followed").isVisible(), false);
  await tabTo(page, "follow");
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("ArrowDown");
  await tabTo(page, "step");
  await page.keyboard.press("End");
  assert.equal(await text(page, ".followed h3"), "Robot 1");
  assert.equal(await text(page, ".going"), "It takes shelf 7 to the station in row 4, column 4.");
  assert.equal(
    await text(page, ".did"),
    "In the last step it waited: it is face to face with a robot that wants its cell. It has been waiting for 320 steps.",
  );
  assert.equal(await text(page, ".sight"), "It has robot 0 within its sensors.");
  assert.equal(await text(page, "tr.chosen th"), "1");
  await tabTo(page, "follow");
  await page.keyboard.press("Home");
  await settle(page);
  assert.equal(await page.locator(".followed").isVisible(), false);
});

test("what is used with the keyboard is in sight, and does not take the plan away", async () => {
  const { page } = await open(bundle(eventful), { viewport: { width: 1280, height: 720 } });
  for (const id of ["step", "back", "play", "next"]) {
    await page.locator(`#${id}`).focus();
    assert.equal(await page.evaluate(() => scrollY), 0, id);
  }
});

test("the map of waits says what its colours are, and is the same for both episodes", async () => {
  const { page } = await open(bundle(both));
  const middle = (cell: number, k: number): Promise<number[]> =>
    page
      .locator(".plan")
      .nth(k)
      .evaluate(
        (node, [column, row, columns]) => {
          const canvas = node as HTMLCanvasElement;
          const size = canvas.width / columns;
          const paper = canvas.getContext("2d") as CanvasRenderingContext2D;
          return [...paper.getImageData((column + 0.75) * size, (row + 0.75) * size, 1, 1).data.slice(0, 3)];
        },
        [cell % 10, Math.floor(cell / 10), 10] as const,
      );
  const jammed = new Episode("", await read(episode("uncoordinated")));
  const worst = jammed.heat.indexOf(Math.max(...jammed.heat));
  assert.equal(await page.locator("#scale").isVisible(), false);
  await page.locator("#heat").focus();
  await page.keyboard.press("Space");
  assert.match(await text(page, "#scale"), new RegExp(`^Steps waited in each cell.*:\\s+1\\s+${jammed.heat[worst]}$`));
  await settle(page);
  await picture(page, "waits");
  assert.deepEqual(await middle(worst, 0), [0x52, 0x0a, 0x2e]); // the darkest one
  assert.notDeepEqual(await middle(worst, 1), [0x52, 0x0a, 0x2e]); // robots that go through each other never wait
});

test("a second episode is opened with the keyboard, and both go together", async () => {
  const { page, noise } = await open(bundle(jam));
  await tabTo(page, "beside");
  const chooser = page.waitForEvent("filechooser");
  await settle(page); // Chrome is told in the meantime to give us the dialog, and a key may overtake that
  await page.keyboard.press("Enter");
  await (await chooser).setFiles(save("ghost.swarm.json.gz", episode("ghost")));
  await page.locator(".card").nth(1).waitFor();
  assert.deepEqual(await texts(page, "h2 .player"), [
    "Controller uncoordinated, simulator reference",
    "Controller uncoordinated, simulator ghost",
  ]);
  assert.equal(await page.locator("#warning").isVisible(), false); // the same orders, from the same places
  await tabTo(page, "step");
  await page.keyboard.press("End");
  const scores = await texts(page, ".score");
  assert.deepEqual(
    scores.map((score) => Number.parseInt(score, 10)),
    [16, 45],
  );
  await tabTo(page, "back");
  await page.keyboard.press("Enter");
  await page.keyboard.press("Enter");
  assert.equal(await text(page, "#status"), "Step 498 of 500. B: Robot 0 delivered.");
  await tabTo(page, "alone");
  await page.keyboard.press("Enter");
  assert.equal(await page.locator(".card").count(), 1);
  assert.equal(await text(page, "#status"), "Step 498 of 500."); // and nothing about the one that is not there
  assert.deepEqual(noise, []);
});

test("two episodes of different scenarios are shown with a warning, each until its own end", async () => {
  const { page } = await open(bundle({ ...jam, ...eventful }));
  assert.match(await text(page, "#warning"), /differ in the map, the rules, the starting places, the orders\./);
  await page.locator("#step").press("End");
  assert.equal(await stepOf(page), 500);
  const scores = await texts(page, ".score");
  assert.match(scores[1] ?? "", /^6 orders delivered/);
});

// --- files -----------------------------------------------------------------------------------------------------------

test("a file that is no good ends in a sentence, and the page goes on", async () => {
  const whole = episode("eventful");
  const change = (path: string, value: unknown): Uint8Array =>
    bytes(edit(said("eventful"), { set: { [path]: value } }));
  const { page, noise } = await open(bundle(jam));
  for (const [data, message] of [
    [whole.slice(0, whole.length - 20), "the file has been cut short"],
    [await bomb(1000), "the episode takes more than 32 MB once inflated"],
    [change("version", 2), "the episode is of version 2"],
    [change("columns.cell.0.0", 50), "robot 0, step 0: cell is 50, and it goes from 0 to 49"],
    [new Uint8Array(33 * 2 ** 20).fill(32), "larger than 32 MB"],
    [Buffer.from("<h1>hello</h1>"), "this is not an episode"],
    [new Uint8Array(0), "the file is empty"],
  ] as const) {
    await page.locator("#open").setInputFiles(save("bad.swarm.json.gz", data));
    const problem = page.locator("#problem");
    await problem.filter({ hasText: message }).waitFor();
    assert.match(await problem.innerText(), /^bad\.swarm\.json\.gz cannot be shown: /);
    assert.equal(await page.locator(".card").count(), 1); // the one that was there
  }
  await page.locator("#open").setInputFiles(save("good.swarm.json.gz", whole));
  await page.locator("#title").filter({ hasText: "bay" }).waitFor();
  assert.equal(await text(page, "#problem"), "");
  assert.deepEqual(noise, []);
});

test("a page whose episode has been damaged is not a blank page", async () => {
  const cut = bundle(eventful).replace(/(data-episode="[^"]*">.{200})[^<]*/, "$1");
  const odd = bundle(eventful).replace(/(data-episode="[^"]*">.{200})/, "$1*");
  const half = bundle({ "half.swarm.json.gz": episode("eventful").slice(0, 300) });
  for (const [html, message] of [
    [cut, /the file has been cut short or is damaged/],
    [odd, /the page has been cut short or is damaged/],
    [half, /half\.swarm\.json\.gz cannot be shown/],
  ] as const) {
    const { page, noise } = await open(html);
    await page.locator("#problem").filter({ hasText: message }).waitFor();
    assert.equal(await page.locator("#open").isEnabled(), true);
    assert.equal(await page.locator("#shown").isVisible(), false);
    assert.deepEqual(noise, []);
  }
});

test("whatever a file says is text", async () => {
  const hostile = '<img src=x onerror="document.title=1"><b>&amp;</b>';
  const whole = edit(said("eventful"), {
    set: {
      "floor.name": hostile,
      "author.players.controller": { name: hostile, options: { [hostile]: hostile } },
      "recipe.commit": hostile,
      "author.weights": { sha256: hostile, run: hostile, training_seed: 1, decisions: 2, commit: hostile },
    },
  });
  const { page, noise } = await open(bundle({ [`${hostile}.json`]: bytes(whole) }));
  await page.locator(".card").waitFor();
  assert.equal(await page.locator("img, b").count(), 0);
  assert.equal(await text(page, "#title"), `${hostile}: 4 robots, 150 steps`);
  assert.equal(await page.title(), `${hostile}: 4 robots, 150 steps - SwarmOps`);
  assert.equal(await text(page, ".player"), `Controller ${hostile}:${hostile}=${hostile}`);
  await page.locator("summary").click();
  for (const place of ["dl", "dd:first-of-type"]) assert.ok((await text(page, place)).includes(hostile), place);
  assert.deepEqual(noise, []);
});

test("without an episode the page says what to do", async () => {
  const { page, noise } = await open(bundle({}));
  assert.match(await text(page, "#intro"), /swarmops replay record/);
  assert.equal(await page.locator("#shown").isVisible(), false);
  assert.deepEqual(noise, []);
});

// --- what is seen ----------------------------------------------------------------------------------------------------

test("every robot is drawn in its cell, and nobody in the others", async () => {
  const shown = new Episode("", await read(episode("uncoordinated")));
  const { page } = await open(bundle(jam), { viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 });
  for (const step of [0, 57, 182]) {
    await page.locator("#step").fill(`${step}`);
    assert.equal(await stepOf(page), step);
    // How much ink there is in each cell. Racks, floor and shelves have none.
    const ink = await page.locator(".plan").evaluate(
      (node, [columns, rows]) => {
        const canvas = node as HTMLCanvasElement;
        const paper = canvas.getContext("2d") as CanvasRenderingContext2D;
        const size = canvas.width / columns;
        return Array.from({ length: columns * rows }, (_, cell) => {
          const { data } = paper.getImageData((cell % columns) * size, Math.floor(cell / columns) * size, size, size);
          let dark = 0;
          for (let k = 0; k < data.length; k += 4) {
            if (data[k] === 0x17 && data[k + 1] === 0x21 && data[k + 2] === 0x2b) dark++;
          }
          return dark / (size * size);
        });
      },
      [shown.width, shown.height] as const,
    );
    const robots = [0, 1].map((robot) => shown.columns.cell.at(robot, step));
    for (const [cell, dark] of ink.entries()) {
      if (shown.cells[cell] === "G") continue; // its tape has ink
      assert.equal(dark > 0.1, robots.includes(cell), `step ${step}, cell ${cell}: ${dark}`);
      if (!robots.includes(cell)) assert.equal(dark, 0, `step ${step}, cell ${cell}`);
    }
  }
});

test("the numbers of the map of waits can be read, whoever is followed and wherever it goes", async () => {
  const { page } = await open(bundle(eventful), { viewport: { width: 1280, height: 720 } });
  await page.locator("#heat").check();
  await page.locator("#step").fill("120");
  /** What there is in the upper right part of each cell, where its number goes. */
  const numbers = async (): Promise<number[]> => {
    await settle(page);
    return page.locator(".plan").evaluate((node) => {
      const canvas = node as HTMLCanvasElement;
      const paper = canvas.getContext("2d") as CanvasRenderingContext2D;
      const size = canvas.width / 10;
      return Array.from({ length: 50 }, (_, cell) => {
        const [x, y] = [((cell % 10) + 0.4) * size, (Math.floor(cell / 10) + 0.15) * size];
        const { data } = paper.getImageData(x, y, size * 0.45, size * 0.25);
        return data.reduce((sum, value) => (sum * 31 + value) % 1_000_003, 1);
      });
    });
  };
  const alone = await numbers();
  assert.ok(new Set(alone).size >= 5); // as many as numbers there are
  for (const robot of ["0", "1", "2", "3"]) {
    await page.locator("#follow").selectOption(robot);
    assert.deepEqual(await numbers(), alone, `robot ${robot}`);
  }
});

test("robots glide between two steps, unless the system asks for no motion", async () => {
  for (const [reducedMotion, least, most] of [
    ["no-preference", 5, 100],
    ["reduce", 1, 3],
  ] as const) {
    const { page } = await open(bundle(both), { reducedMotion });
    assert.equal(await text(page, "#play"), reducedMotion === "reduce" ? "Play" : "Pause");
    if (reducedMotion === "reduce") {
      await page.waitForTimeout(400);
      assert.equal(await stepOf(page), 0); // it does not start by itself
      await page.locator("#play").click();
    }
    await page.locator("#speed").selectOption("1");
    const images = await page
      .locator(".plan")
      .nth(1)
      .evaluate(async (node) => {
        const seen = new Set<string>();
        for (let k = 0; k < 30; k++) {
          await new Promise((done) => setTimeout(done, 40));
          seen.add((node as HTMLCanvasElement).toDataURL());
        }
        return seen.size;
      });
    assert.ok(images >= least && images <= most, `${reducedMotion}: ${images}`);
  }
});

test("wherever a long table is scrolled to, it says what it is and what it adds up to", async () => {
  const crowded = bundle({ "crowded.swarm.json.gz": episode("crowded") });
  const { page } = await open(crowded, { viewport: { width: 360, height: 640 } });
  const cut = await page.locator(".scroll").evaluate((region) => {
    region.scrollTo(1000, 1000);
    if (region.scrollLeft === 0 || region.scrollTop === 0) return ["nothing, because it does not move"];
    const { left, right, top, bottom } = region.getBoundingClientRect();
    const place = (part: string): DOMRect => region.querySelector(part)?.getBoundingClientRect() ?? new DOMRect();
    return [
      ["what it is", place("caption").left > left - 1 && place("caption").right < right + 1],
      ["the columns", place("thead th").top > top - 1],
      ["the totals", place("tfoot th").bottom < bottom + 1],
    ].flatMap(([what, seen]) => (seen ? [] : [what]));
  });
  assert.deepEqual(cut, []);
  assert.equal(await text(page, "tfoot th"), "Total of 64 robots"); // even if only some are in sight
  // And none of that comes out over the controls.
  const over = await page.locator("thead").evaluate((head) => {
    const bar = document.querySelector("#transport") as HTMLElement;
    scrollBy(0, head.getBoundingClientRect().top - bar.getBoundingClientRect().top - 5);
    return bar.contains(document.elementFromPoint(innerWidth / 2, head.getBoundingClientRect().top + 10));
  });
  assert.ok(over);
});

test("in a window with little height the controls do not cover the plan", async () => {
  // A phone that lies down, and what is left of 1280x1024 when the page is seen four times as large.
  for (const [width, height] of [
    [640, 360],
    [320, 256],
  ] as const) {
    const { page } = await open(bundle(both), { viewport: { width, height } });
    const seen = await page.locator(".plan").evaluateAll((plans) =>
      plans.map((plan) => {
        plan.scrollIntoView();
        const box = plan.getBoundingClientRect();
        const at = (part: number): Element | null =>
          document.elementFromPoint(box.left + box.width / 2, box.top + box.height * part);
        return at(0.01) === plan && at(0.99) === plan;
      }),
    );
    assert.deepEqual(seen, [true, true], `${width}x${height}`);
  }
});

const SIZES = [
  { width: 360, height: 640 },
  { width: 1280, height: 720 },
  { width: 1920, height: 1080 },
];

for (const viewport of SIZES) {
  const name = `${viewport.width}x${viewport.height}`;

  test(`at ${name} nothing is left out, and every control can be used`, async () => {
    for (const [what, html, step, follow, controlled] of [
      ["one", bundle(eventful), 78, "3", 13], // a delivery
      ["two", bundle(both), 300, "0", 15], // a jam that the other episode does not have
    ] as const) {
      const { page } = await open(html, { viewport });
      await page.locator("#follow").selectOption(follow);
      await page.locator("#step").fill(`${step}`);
      assert.equal(await stepOf(page), step);
      await picture(page, `${what}-${name}`);
      const plan = await page.locator(".plan").first().boundingBox();
      const bar = await page.locator("#transport").boundingBox();
      assert.ok(plan && bar && plan.height > 150 && plan.y + plan.height <= bar.y, JSON.stringify([plan, bar]));
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      const table = page.locator(".scroll").first();
      const [wide, tall] = await table.evaluate(({ scrollWidth, clientWidth, scrollHeight, clientHeight }) => {
        return [scrollWidth - clientWidth, scrollHeight - clientHeight] as const;
      });
      assert.equal(tall, 0); // so few robots are all in sight
      if (viewport.width >= 1280) assert.equal(wide, 0);
      const controls = page.locator("button:visible, select:visible, input:visible, summary:visible");
      const count = await controls.count();
      assert.equal(count, controlled); // none is hidden
      for (let k = 0; k < count; k++) {
        const control = controls.nth(k);
        await control.focus();
        const found = await control.evaluate((node) => {
          const { left, top, width, height } = node.getBoundingClientRect();
          const above = document.elementFromPoint(left + width / 2, top + height / 2);
          const inside = left >= 0 && top >= 0 && left + width <= innerWidth && top + height <= innerHeight;
          // What a finger can hit is the label too. The least that WCAG 2.2 asks for is a square of 24 pixels.
          const { labels } = node as HTMLInputElement;
          const target = (labels?.[0] ?? node).getBoundingClientRect();
          const large = target.width >= 24 && target.height >= 24;
          return { id: node.id || node.tagName, inside, free: node.contains(above), large };
        });
        assert.deepEqual(found, { id: found.id, inside: true, free: true, large: true });
      }
    }
  });

  test(`at ${name} axe finds nothing wrong`, async () => {
    const source = readFileSync(createRequire(import.meta.url).resolve("axe-core/axe.min.js"), "utf8");
    const look = async (page: Page, state: string): Promise<void> => {
      await page.evaluate(source); // as a debugger does it: the page itself lets nobody in
      const { violations } = await page.evaluate<AxeResults>("axe.run()");
      const found = violations.map(({ id, nodes }) => `${id}: ${nodes.map(({ html }) => html).join(" ")}`);
      assert.deepEqual(found, [], state);
    };
    const empty = await open(bundle({}), { viewport });
    await look(empty.page, "without episodes");
    await empty.page.locator("#open").setInputFiles(save("bad.json", "bad"));
    await empty.page.locator("#problem").filter({ hasText: "bad.json" }).waitFor();
    await look(empty.page, "with a problem");
    for (const [what, html] of [
      ["one", bundle(eventful)],
      ["two", bundle(both)],
      ["unlike", bundle({ ...jam, ...eventful })],
    ] as const) {
      const { page } = await open(html, { viewport });
      await page.locator("#step").fill("120");
      await look(page, "just opened");
      await page.locator("#follow").selectOption("1");
      await page.locator("#heat").check();
      for (const summary of await page.locator("summary").all()) await summary.click();
      await look(page, "with everything open");
      await picture(page, `${what}-${name}-whole`, true);
    }
  });
}
