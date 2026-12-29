import { expect, test } from "vitest";
import { bubbles, type Frame, replay, split } from "../src/strip";

const frame = (read: number, changes: [number, number][], restored = 0): Frame => ({
  phase: "context",
  read,
  restored,
  layers: [{ live: 0, changes }],
});

const frames = [
  frame(3, [
    [0, 0],
    [1, 1],
    [2, 2],
  ]),
  frame(4, [
    [2, 0],
    [3, 0],
  ]),
  frame(
    5,
    [
      [2, 2],
      [3, 3],
      [4, 4],
    ],
    2,
  ),
];

test("replay applies the changes of every step without touching earlier ones", () => {
  expect(replay(frames, 0)).toEqual([
    [0, 1, 2],
    [0, 1, 0, 0],
    [0, 1, 2, 3, 4],
  ]);
});

test("bubbles lists only slots that hold several tokens", () => {
  expect(bubbles([0, 1, 0, 0])).toEqual(new Map([[0, [0, 2, 3]]]));
  expect(bubbles([0, 1, 2]).size).toBe(0);
});

test("split finds the tokens that got a slot of their own back", () => {
  const states = replay(frames, 0);
  expect(split(states[1] as number[], states[2] as number[])).toEqual(new Set([0, 2, 3]));
  expect(split(states[0] as number[], states[1] as number[]).size).toBe(0);
});
