import "@fontsource/newsreader/400.css";
import "@fontsource/newsreader/600.css";
import "@fontsource/ibm-plex-mono/400.css";
import "@fontsource/ibm-plex-mono/500.css";
import "./style.css";
import { getJson, type Instructions, type Mbb, type Tasks } from "./data";
import { mergeFigure } from "./figure";
import { watchMotion } from "./motion";
import {
  ABLATIONS,
  accuracyChart,
  accuracyTable,
  amnesiaChart,
  fillNumbers,
  fillObeyed,
  METHODS,
  spreadTable,
  TASKS,
  tally,
  versusTable,
} from "./results";
import type { Demo } from "./strip";

function need<T extends Element>(selector: string): T {
  const node = document.querySelector<T>(selector);
  if (!node) throw new Error(`missing element ${selector}`);
  return node;
}

function choices(select: HTMLSelectElement, options: Record<string, string>): void {
  for (const [value, text] of Object.entries(options)) select.add(new Option(text, value));
}

const mayAnimate = watchMotion();
const [mbb, tasks] = await Promise.all([getJson<Mbb>("/data/mbb.json"), getJson<Tasks>("/data/tasks.json")]);

async function figure(): Promise<void> {
  mergeFigure(await getJson<Demo>("/data/merge-demo.json"), need, mayAnimate);
}

function results(): void {
  const picker = need<HTMLSelectElement>("#task");
  choices(picker, TASKS);
  const draw = () => {
    const task = picker.value;
    accuracyChart(need("#pareto"), mbb, tasks, METHODS, task);
    accuracyTable(need("#numbers"), mbb, tasks, METHODS, task);
    accuracyChart(need("#ablation"), mbb, tasks, ABLATIONS, task);
    accuracyTable(need("#ablation-numbers"), mbb, tasks, ABLATIONS, task);
    versusTable(need("#versus"), tasks, task);
  };
  picker.addEventListener("change", draw);
  draw();
  fillNumbers(document, mbb, tasks);
  for (const node of document.querySelectorAll<HTMLElement>("[data-tally]")) {
    const t = tally(tasks, node.dataset.tally ?? "");
    node.textContent = `${t.ahead} ahead, ${t.tie} ties, ${t.behind} behind`;
  }
  const ours = tasks.rows.filter((r) => r.method === "ours" && r.budget < 100 && r.task in TASKS);
  const share = ours.map((r) => r.side_store_bytes / tasks.full_cache_bytes);
  const percent = (v: number) => `${Math.round(100 * v)}%`;
  need("#store-cost").textContent = `${percent(Math.min(...share))} to ${percent(Math.max(...share))}`;
}

async function amnesia(): Promise<void> {
  const section = need<HTMLElement>("#amnesia-section");
  if (!__MOONSHOT__) {
    section.remove();
    return;
  }
  section.hidden = false;
  const data = await getJson<Instructions>("/data/instructions.json");
  const picker = need<HTMLSelectElement>("#amnesia-method");
  choices(picker, Object.fromEntries(Object.entries(METHODS).map(([k, look]) => [k, look.name])));
  picker.value = "baseline:evict_h2o";
  const draw = () => amnesiaChart(need("#amnesia"), data, picker.value);
  picker.addEventListener("change", draw);
  draw();
  spreadTable(need("#spread"), data);
  fillObeyed(section, data);
}

results();
await Promise.all([figure(), amnesia()]);
