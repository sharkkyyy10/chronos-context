/** Replays a recorded run: which tokens share a cache slot after each reading step. */

export interface Frame {
  phase: "context" | "question" | "answer";
  read: number;
  restored: number;
  layers: { live: number; changes: [number, number][] }[];
}

export interface Demo {
  task: string;
  example: number;
  budget_percent: number;
  slots: number;
  prompt_tokens: number;
  tokens: string[];
  classes: string[];
  tags: number[];
  expected: string[];
  answer: string[];
  correct: boolean;
  frames: Frame[];
}

/** For every step, the group of every token read so far. A group is named after its first token. */
export function replay(frames: Frame[], layer: number): number[][] {
  let state: number[] = [];
  return frames.map((frame) => {
    state = state.slice();
    for (const [token, group] of frame.layers[layer]?.changes ?? []) state[token] = group;
    return state;
  });
}

/** Members of every slot that holds more than one token, keyed by the group's first token. */
export function bubbles(state: number[]): Map<number, number[]> {
  const all = new Map<number, number[]>();
  state.forEach((group, token) => {
    const members = all.get(group);
    if (members) members.push(token);
    else all.set(group, [token]);
  });
  for (const [group, members] of all) if (members.length < 2) all.delete(group);
  return all;
}

/** Tokens that shared a slot in ``before`` and have one of their own in ``after``. */
export function split(before: number[], after: number[]): Set<number> {
  const old = bubbles(before);
  const now = bubbles(after);
  const out = new Set<number>();
  for (const members of old.values()) {
    for (const t of members) if (!now.has(after[t] as number)) out.add(t);
  }
  return out;
}
