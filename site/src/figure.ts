import { bubbles, type Demo, replay, split } from "./strip";

type Need = <T extends Element>(selector: string) => T;

const PHASES = { context: "reading the text", question: "reading the question", answer: "answering" };
const STEP_MS = 700;

/** The token strip: merged groups collapse into bubbles, protected tokens stay, restored tokens return. */
export function mergeFigure(demo: Demo, need: Need, mayAnimate: () => boolean): void {
  const strip = need<HTMLElement>("#strip");
  const slider = need<HTMLInputElement>("#step");
  const layers = need<HTMLSelectElement>("#layer");
  const play = need<HTMLButtonElement>("#play");
  const status = need<HTMLElement>("#step-status");
  const detail = need<HTMLElement>("#bubble-detail");
  const last = demo.frames.length - 1;
  let states = replay(demo.frames, 0);
  let timer = 0;

  const nodes = demo.tokens.map((text, i) => {
    const kind = demo.classes[demo.tags[i] ?? 0] ?? "plain";
    const word = document.createElement("span");
    word.className = "tok";
    word.dataset.kind = kind;
    const label = document.createElement("span");
    label.className = "word";
    label.textContent = text;
    word.append(label);
    if (kind !== "plain") {
      const lock = document.createElement("span");
      lock.className = "lock";
      lock.setAttribute("aria-hidden", "true");
      word.append(lock);
      word.title = `${kind}: never merged`;
    }
    const bubble = document.createElement("button");
    bubble.type = "button";
    bubble.className = "bubble";
    bubble.hidden = true;
    word.append(bubble);
    return { word, bubble };
  });
  strip.replaceChildren(...nodes.map((n) => n.word));

  function show(step: number): void {
    const frame = demo.frames[step];
    const state = states[step];
    if (!frame || !state) return;
    const groups = bubbles(state);
    const back = step > 0 ? split(states[step - 1] as number[], state) : new Set<number>();
    nodes.forEach(({ word, bubble }, i) => {
      const group = state[i];
      const members = group === undefined ? undefined : groups.get(group);
      const host = members !== undefined && group === i;
      word.dataset.state =
        group === undefined ? "unread" : host ? "host" : members ? "away" : back.has(i) ? "back" : "own";
      bubble.hidden = !host;
      if (host && members) {
        bubble.textContent = String(members.length);
        bubble.setAttribute("aria-label", `Slot holding ${members.length} tokens. Show them.`);
        bubble.style.setProperty("--size", `${Math.round(18 + 5 * Math.log2(members.length))}px`);
      }
    });
    const layer = Number(layers.value);
    const live = frame.layers[layer]?.live ?? 0;
    const note = back.size > 0 ? ` ${back.size} tokens restored in this layer.` : "";
    status.textContent =
      `Step ${step + 1} of ${last + 1}, ${PHASES[frame.phase]}: ${frame.read} tokens read, ` +
      `${live} slots in use, ${demo.slots} allowed.${note}`;
    slider.value = String(step);
    slider.setAttribute("aria-valuetext", status.textContent);
    strip.dataset.step = String(step);
  }

  function stop(): void {
    window.clearInterval(timer);
    timer = 0;
    play.textContent = "Play";
  }

  strip.addEventListener("click", (event) => {
    const button = (event.target as Element).closest(".bubble");
    const at = nodes.findIndex((n) => n.bubble === button);
    const members = bubbles(states[Number(slider.value)] ?? []).get(at);
    if (members) {
      detail.textContent = `One slot now stands for: ${members.map((t) => demo.tokens[t]).join(" · ")}`;
    }
  });
  slider.max = String(last);
  slider.addEventListener("input", () => {
    stop();
    show(Number(slider.value));
  });
  for (let i = 0; i < (demo.frames[0]?.layers.length ?? 0); i++) {
    layers.add(new Option(`${i + 1}`, String(i)));
  }
  layers.addEventListener("change", () => {
    states = replay(demo.frames, Number(layers.value));
    show(Number(slider.value));
  });
  play.addEventListener("click", () => {
    if (timer) {
      stop();
      return;
    }
    let step = Number(slider.value) >= last ? 0 : Number(slider.value);
    show(step);
    play.textContent = "Pause";
    timer = window.setInterval(() => {
      step += 1;
      show(step);
      if (step >= last) stop();
    }, STEP_MS);
  });
  need<HTMLElement>("#demo-answer").textContent =
    `Asked to repeat the quoted words, the model answered: ${demo.answer.join(" ")}. ` +
    `${demo.correct ? "That is right." : `Expected: ${demo.expected.join(" ")}.`}`;
  // Open on the step with the most restored tokens, or walk there if motion is welcome.
  const best = demo.frames.reduce((a, f, i) => (f.restored > (demo.frames[a]?.restored ?? 0) ? i : a), 0);
  show(mayAnimate() ? Math.max(0, best - 1) : best);
}
