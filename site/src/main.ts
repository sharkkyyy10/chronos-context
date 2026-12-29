import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "./style.css";
import { lineChart, table } from "./chart";
import { getJson, type Mbb } from "./data";
import { watchMotion } from "./motion";

const COLOURS = ["#7a4fd0", "#d9622b", "#0891b2"];

function need<T extends Element>(selector: string): T {
  const node = document.querySelector<T>(selector);
  if (!node) throw new Error(`missing element ${selector}`);
  return node;
}

watchMotion();
const mbb = await getJson<Mbb>("/data/mbb.json");
const name = (method: string) => method.replace("baseline:", "").replaceAll("_", " ");
lineChart(need("#pareto"), {
  title: "Surviving fraction of a fact against cache size",
  xLabel: "Cache size (% of all tokens)",
  yLabel: "Surviving fraction",
  xTicks: [0, 25, 50, 75, 100],
  xFormat: String,
  log: false,
  series: mbb.runs.map((run, i) => ({
    name: name(run.method),
    color: COLOURS[i % COLOURS.length] as string,
    points: run.points.map((p) => ({
      x: p.budget,
      y: p.quality,
      lo: p.ci_low,
      hi: p.ci_high,
      what: `${p.budget}% of the cache`,
    })),
  })),
  note: `Source: results/mbb.json (${mbb.generated_by}). Bands are bootstrap 95% intervals.`,
});
table(
  need("#numbers"),
  "Every point of the chart",
  ["Method", ...(mbb.runs[0]?.points.map((p) => `${p.budget}%`) ?? [])],
  mbb.runs.map((run) => [name(run.method), ...run.points.map((p) => p.quality.toFixed(3))]),
);
