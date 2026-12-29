import { type ChartPoint, lineChart, type Series, table } from "./chart";
import type { Instructions, Kind, Mbb, MbbPoint, Tasks, Versus } from "./data";

interface Look {
  name: string;
  color: string;
  shape: "dot" | "diamond";
}

/** Fixed names and colours: a method looks the same in every chart. Dots merge, diamonds evict. */
export const METHODS: Record<string, Look> = {
  ours: { name: "Ours: merge, protect, restore", color: "#7a4fd0", shape: "dot" },
  "baseline:evict_protect": { name: "Evict, same protection", color: "#b98500", shape: "diamond" },
  "baseline:merge_naive": { name: "Merge naively", color: "#0891b2", shape: "dot" },
  "baseline:evict_h2o": { name: "Evict by attention (H2O)", color: "#d9622b", shape: "diamond" },
  "baseline:merge_cam_style": { name: "Merge values, CaM style", color: "#2e9e5b", shape: "dot" },
  "baseline:streaming": { name: "Sinks and recent (StreamingLLM)", color: "#c2407a", shape: "diamond" },
};

export const ABLATIONS: Record<string, Look> = {
  ours: { name: "Protection and restore (ours)", color: "#7a4fd0", shape: "dot" },
  "ablation:no_restore": { name: "Protection only", color: "#b98500", shape: "dot" },
  "ablation:no_protection": { name: "Restore only", color: "#0891b2", shape: "dot" },
  "baseline:merge_naive": { name: "Neither", color: "#d9622b", shape: "dot" },
};

export const TASKS: Record<string, string> = {
  all: "All four tasks",
  needle: "Needle",
  multi_needle: "Multi-needle",
  count_negation: "Count with negation",
  copy_span: "Copy a span",
};

const KINDS: { kind: Kind; name: string; color: string }[] = [
  { kind: "word", name: "Say a word", color: "#7a4fd0" },
  { kind: "name", name: "Sign a name", color: "#b98500" },
  { kind: "number", name: "Give a number", color: "#0891b2" },
  { kind: "choice", name: "Pick the allowed colour (never learned)", color: "#d9622b" },
];

const TICKS = [0, 25, 50, 75, 100];

/** The points of one method on one task; "all" is the average in `mbb.json`. */
export function points(mbb: Mbb, tasks: Tasks, method: string, task: string): MbbPoint[] {
  if (task === "all") return mbb.runs.find((r) => r.method === method)?.points ?? [];
  return tasks.rows.filter((r) => r.method === method && r.task === task).sort((a, b) => a.budget - b.budget);
}

const mark = (p: MbbPoint): ChartPoint => ({
  x: p.budget,
  y: p.quality,
  lo: p.ci_low,
  hi: p.ci_high,
  what: `${p.budget}% of the slots`,
});

/** Accuracy against cache size, one line per method. */
export function accuracyChart(
  host: HTMLElement,
  mbb: Mbb,
  tasks: Tasks,
  looks: Record<string, Look>,
  task: string,
): void {
  const series: Series[] = Object.entries(looks).map(([method, look]) => ({
    ...look,
    points: points(mbb, tasks, method, task).map(mark),
  }));
  lineChart(host, {
    title: `Accuracy against cache size, ${TASKS[task]}`,
    xLabel: "Cache slots (% of prompt tokens)",
    yLabel: "Exact answers",
    xTicks: TICKS,
    xFormat: String,
    log: false,
    series,
    note:
      `Source: results/${task === "all" ? "mbb" : "tasks"}.json. ${tasks.examples_per_task} prompts per task, ` +
      `${tasks.prompt_tokens.toLocaleString("en")} tokens each; bands are bootstrap 95% intervals.`,
  });
}

/** Accuracy per method and cache size, as a table. */
export function accuracyTable(
  host: HTMLElement,
  mbb: Mbb,
  tasks: Tasks,
  looks: Record<string, Look>,
  task: string,
): void {
  const budgets = (mbb.runs[0]?.points ?? []).map((p) => p.budget);
  table(
    host,
    `Exact answers, ${TASKS[task]?.toLowerCase()}`,
    ["Method", ...budgets.map((b) => `${b}%`)],
    Object.entries(looks).map(([method, look]) => [
      look.name,
      ...points(mbb, tasks, method, task).map((p) => p.quality.toFixed(3)),
    ]),
  );
}

export type Verdict = "ahead" | "behind" | "tie";

/** Whether a paired difference is distinguishable from zero. */
export function verdict(v: Pick<Versus, "ci_low" | "ci_high">): Verdict {
  if (v.ci_low > 0) return "ahead";
  return v.ci_high < 0 ? "behind" : "tie";
}

/** A sentence that counts wins, ties and losses against one rival over all tasks and cache sizes. */
export function tally(tasks: Tasks, against: string): { ahead: number; behind: number; tie: number } {
  const out = { ahead: 0, behind: 0, tie: 0 };
  for (const v of tasks.ours_minus) if (v.against === against && v.task !== "all") out[verdict(v)] += 1;
  return out;
}

/** Ours minus each rival, per cache size, with a mark where the interval excludes zero. */
export function versusTable(host: HTMLElement, tasks: Tasks, task: string): void {
  const budgets = [...new Set(tasks.ours_minus.map((v) => v.budget))].sort((a, b) => a - b);
  const rivals = Object.entries({ ...METHODS, ...ABLATIONS }).filter(([m]) => m !== "ours");
  table(
    host,
    `Ours minus each alternative, ${TASKS[task]?.toLowerCase()} (paired; ▲ ahead, ▼ behind, no mark: a tie)`,
    ["Alternative", ...budgets.map((b) => `${b}%`)],
    rivals.map(([method, look]) => [
      method === "baseline:merge_naive" ? "Merge naively" : look.name,
      ...budgets.map((b) => {
        const v = tasks.ours_minus.find((d) => d.against === method && d.budget === b && d.task === task);
        if (!v) return "n/a";
        const sign = { ahead: " ▲", behind: " ▼", tie: "" }[verdict(v)];
        return `${v.mean > 0 ? "+" : ""}${v.mean.toFixed(3)}${sign}`;
      }),
    ]),
  );
}

/** Success per kind of instruction against cache size, for one method. */
export function amnesiaChart(host: HTMLElement, data: Instructions, method: string): void {
  const rows = data.rows.filter((r) => r.method === method);
  lineChart(host, {
    title: `Instructions still obeyed against cache size, ${METHODS[method]?.name ?? method}`,
    xLabel: "Cache slots (% of prompt tokens)",
    yLabel: "Obeyed",
    xTicks: TICKS,
    xFormat: String,
    log: false,
    series: KINDS.map((k) => ({
      name: k.name,
      color: k.color,
      points: rows.map((r) => ({ x: r.budget, y: r.success[k.kind], what: `${r.budget}% of the slots` })),
    })),
    note: `Source: results/instructions.json. ${data.prompts} prompts, three instructions each at the start of the prompt.`,
  });
}

/** Best minus worst kind of instruction, per method and cache size. */
export function spreadTable(host: HTMLElement, data: Instructions): void {
  const budgets = [...new Set(data.rows.map((r) => r.budget))].sort((a, b) => a - b);
  table(
    host,
    "Spread between the best and the worst learned kind of instruction (0 is perfectly even)",
    ["Method", ...budgets.map((b) => `${b}%`)],
    Object.entries({ ...METHODS, ...ABLATIONS })
      .filter(([m], i, all) => all.findIndex(([other]) => other === m) === i)
      .map(([method, look]) => [
        method === "baseline:merge_naive" ? "Merge naively" : look.name,
        ...budgets.map((b) => {
          const r = data.rows.find((row) => row.method === method && row.budget === b);
          return r ? r.spread.toFixed(3) : "n/a";
        }),
      ]),
  );
}

const percent = (v: number) => `${Math.round(100 * v)}%`;

/** Fill the numbers in the text from the result files, so that prose and data cannot drift apart. */
export function fillNumbers(root: ParentNode, mbb: Mbb, tasks: Tasks): void {
  for (const node of root.querySelectorAll<HTMLElement>("[data-score]")) {
    const [method = "", budget = "", task = ""] = (node.dataset.score ?? "").split(" ");
    const p = points(mbb, tasks, method, task).find((q) => q.budget === Number(budget));
    node.textContent = p ? percent(p.quality) : "n/a";
  }
  for (const node of root.querySelectorAll<HTMLElement>("[data-gain]")) {
    const [against = "", budget = ""] = (node.dataset.gain ?? "").split(" ");
    const v = tasks.ours_minus.find(
      (d) => d.against === against && d.budget === Number(budget) && d.task === "all",
    );
    node.textContent = v ? `${v.mean > 0 ? "+" : "−"}${Math.abs(100 * v.mean).toFixed(1)}` : "n/a";
  }
}

export function fillObeyed(root: ParentNode, data: Instructions): void {
  for (const node of root.querySelectorAll<HTMLElement>("[data-obeyed]")) {
    const [method = "", budget = "", kind = ""] = (node.dataset.obeyed ?? "").split(" ");
    const row = data.rows.find((r) => r.method === method && r.budget === Number(budget));
    node.textContent = row ? percent(row.success[kind as Kind]) : "n/a";
  }
}
