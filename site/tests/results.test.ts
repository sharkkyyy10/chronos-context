import { expect, test } from "vitest";
import mbb from "../public/data/mbb.json";
import tasks from "../public/data/tasks.json";
import { ABLATIONS, METHODS, points, TASKS, tally, verdict } from "../src/results";

test("every method on the page has a point at every cache size and task", () => {
  for (const method of Object.keys({ ...METHODS, ...ABLATIONS })) {
    for (const task of Object.keys(TASKS)) expect(points(mbb, tasks, method, task)).toHaveLength(6);
  }
});

test("a verdict needs an interval that excludes zero", () => {
  expect(verdict({ ci_low: 0.01, ci_high: 0.2 })).toBe("ahead");
  expect(verdict({ ci_low: -0.2, ci_high: -0.01 })).toBe("behind");
  expect(verdict({ ci_low: -0.1, ci_high: 0.1 })).toBe("tie");
});

test("the tally covers four tasks at five cache sizes", () => {
  const t = tally(tasks, "baseline:evict_h2o");
  expect(t.ahead + t.behind + t.tie).toBe(20);
});
