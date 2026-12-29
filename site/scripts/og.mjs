// Render the 1200x630 Open Graph card to public/og.png with the Playwright browser.
// Run with `npm run og`; the PNG is committed as a designed asset. The tokens and
// bubbles come from the recorded run, at the moment the question has been read.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "@playwright/test";

const here = dirname(fileURLToPath(import.meta.url));
const font = (p) => readFileSync(join(here, "..", "node_modules", p)).toString("base64");
const serif = font("@fontsource/newsreader/files/newsreader-latin-600-normal.woff2");
const mono = font("@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-400-normal.woff2");
const demo = JSON.parse(readFileSync(join(here, "..", "public", "data", "merge-demo.json"), "utf8"));

const slotOf = new Map();
for (const frame of demo.frames) {
  if (frame.phase !== "context" && frame.phase !== "question") break;
  for (const [token, slot] of frame.layers[0].changes) slotOf.set(token, slot);
}
const groups = new Map();
for (const [token, slot] of [...slotOf].sort((a, b) => a[0] - b[0])) {
  if (slot < 0) continue;
  groups.set(slot, [...(groups.get(slot) ?? []), token]);
}
const escapeHtml = (text) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;");
const marks = [...groups.values()]
  .slice(0, 110)
  .map((held) => {
    if (held.length === 1)
      return `<span class="${demo.tags[held[0]] ? "k" : ""}">${escapeHtml(demo.tokens[held[0]])}</span>`;
    const size = Math.round(Math.min(92, 26 + 5 * Math.sqrt(held.length)));
    return `<i style="width:${size}px;height:${size}px">${held.length}</i>`;
  })
  .join(" ");

const html = `<!doctype html><html><head><style>
@font-face{font-family:S;src:url(data:font/woff2;base64,${serif})}
@font-face{font-family:M;src:url(data:font/woff2;base64,${mono})}
body{margin:0;width:1200px;height:630px;background:#FBFAF6;color:#1F2328;font-family:M;overflow:hidden}
.c{padding:56px 72px 0}
.t{color:#7A4FD0;letter-spacing:.12em;text-transform:uppercase;font-size:22px}
h1{font-family:S;font-weight:600;font-size:80px;line-height:1;margin:16px 0}
p{font-size:26px;color:#545B64;margin:0;line-height:1.4}
.s{margin:36px 72px 0;height:234px;overflow:hidden;font-size:22px;line-height:46px;color:#545B64}
.k{color:#7A4FD0}
i{display:inline-flex;align-items:center;justify-content:center;vertical-align:middle;border-radius:50%;background:#7A4FD0;color:#fff;font:16px M}
</style></head><body>
<div class="c"><div class="t">Meaning Budget Lab</div><h1>ChronosContext</h1>
<p>Merge what's redundant, keep what matters, undo when needed.</p></div>
<div class="s">${marks}</div></body></html>`;

const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
await page.setContent(html);
await page.evaluate(() => document.fonts.ready);
writeFileSync(join(here, "..", "public", "og.png"), await page.screenshot({ type: "png" }));
await browser.close();
console.log("wrote public/og.png");
