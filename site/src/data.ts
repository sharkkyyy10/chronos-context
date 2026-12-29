export interface MbbPoint {
  budget: number;
  quality: number;
  ci_low: number;
  ci_high: number;
  n: number;
}

export interface Mbb {
  runs: { method: string; points: MbbPoint[] }[];
  generated_by: string;
}

/** One method on one task at one cache size, from `tasks.json`. */
export interface TaskRow extends MbbPoint {
  method: string;
  task: string;
  side_store_bytes: number;
  restored_tokens: number;
}

export interface Versus {
  budget: number;
  against: string;
  task: string;
  mean: number;
  ci_low: number;
  ci_high: number;
}

export interface Tasks {
  generated_by: string;
  examples_per_task: number;
  prompt_tokens: number;
  full_cache_bytes: number;
  rows: TaskRow[];
  ours_minus: Versus[];
}

export type Kind = "word" | "name" | "number" | "choice";

export interface Instructions {
  generated_by: string;
  prompts: number;
  learned: string[];
  rows: {
    method: string;
    budget: number;
    success: Record<Kind, number>;
    mean: number;
    spread: number;
    spread_ci_low: number;
    spread_ci_high: number;
  }[];
}

export async function getJson<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`);
  return (await res.json()) as T;
}
