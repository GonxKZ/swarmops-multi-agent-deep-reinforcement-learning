// Puts the viewer in one HTML file, which goes inside the Python package: whoever installs it does not need Node. With
// --check it only says whether that file is the one that comes out of this folder.

import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { build, transform } from "esbuild";

const OUTPUT = new URL("../../src/swarmops/replay/viewer.html", import.meta.url);
const LARGEST = 1_000_000; // bytes

export async function page(): Promise<string> {
  const bundled = await build({
    entryPoints: [fileURLToPath(new URL("../src/main.ts", import.meta.url))],
    bundle: true,
    minify: true,
    format: "iife",
    target: "es2022",
    write: false,
  });
  const script = bundled.outputFiles[0]?.text.trimEnd() ?? "";
  const sheet = readFileSync(new URL("../style.css", import.meta.url), "utf8");
  const style = (await transform(sheet, { loader: "css", minify: true })).code.trimEnd();
  // Only this script and this style: whatever an episode says, nothing else runs and nothing comes from elsewhere.
  const policy = `default-src 'none'; script-src ${hash(script)}; style-src ${hash(style)}; base-uri 'none'; form-action 'none'`;
  const parts: Readonly<Record<string, string>> = { POLICY: policy, "/* STYLE */": style, "/* SCRIPT */": script };
  const template = readFileSync(new URL("../index.html", import.meta.url), "utf8");
  return template.replace(/POLICY|\/\* (STYLE|SCRIPT) \*\//g, (name) => parts[name] ?? "");
}

function hash(text: string): string {
  return `'sha256-${createHash("sha256").update(text).digest("base64")}'`;
}

if (import.meta.main) {
  const text = await page();
  const size = Buffer.byteLength(text);
  if (size >= LARGEST) throw new Error(`the page takes ${size} bytes, and it should take less than ${LARGEST}`);
  if (!process.argv.includes("--check")) {
    writeFileSync(OUTPUT, text);
    console.log(`${fileURLToPath(OUTPUT)}: ${size} bytes`);
  } else if (readFileSync(OUTPUT, "utf8") !== text) {
    console.error("src/swarmops/replay/viewer.html is not what comes out of viewer/: run `npm run build`");
    process.exitCode = 1;
  }
}
