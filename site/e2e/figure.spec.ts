import { expect, type Page, test } from "@playwright/test";

const strip = (page: Page) => page.getByTestId("strip");
const bubbles = (page: Page) => strip(page).locator(".bubble:visible");

async function open(page: Page): Promise<void> {
  await page.goto("/");
  await expect(strip(page)).toHaveAttribute("data-step", /\d+/);
}

async function goTo(page: Page, step: number): Promise<void> {
  await page.getByTestId("step").fill(String(step));
  await expect(strip(page)).toHaveAttribute("data-step", String(step));
}

test("moving the slider merges tokens into bubbles while locked tokens stay", async ({ page }) => {
  await open(page);
  await goTo(page, 0);
  await expect(bubbles(page)).toHaveCount(0);
  const last = Number(await page.getByTestId("step").getAttribute("max"));
  await goTo(page, Math.floor(last / 2));
  expect(await bubbles(page).count()).toBeGreaterThan(0);
  await expect(page.getByTestId("step-status")).toContainText("slots in use");
  const locks = strip(page).locator(".lock");
  expect(await locks.count()).toBeGreaterThan(5);
  await expect(locks.first()).toBeVisible();
  await expect(strip(page).locator('.tok:not([data-kind="plain"])[data-state="away"]')).toHaveCount(0);
  await expect(strip(page).locator('.tok:not([data-kind="plain"])[data-state="host"]')).toHaveCount(0);
});

test("a bubble lists the tokens it stands for", async ({ page }) => {
  await open(page);
  await goTo(page, 8);
  const bubble = bubbles(page).first();
  const size = Number(await bubble.textContent());
  await bubble.click();
  const text = (await page.getByTestId("bubble-detail").textContent()) ?? "";
  expect(text.split(" · ")).toHaveLength(size);
});

test("restored tokens come back in some layer", async ({ context }) => {
  const walk = async (layer: string): Promise<number> => {
    const page = await context.newPage();
    await open(page);
    await page.getByTestId("layer").selectOption(layer);
    const last = Number(await page.getByTestId("step").getAttribute("max"));
    let seen = 0;
    for (let step = 0; step <= last; step++) {
      await goTo(page, step);
      seen += await strip(page).locator('.tok[data-state="back"]').count();
    }
    return seen;
  };
  const seen = await Promise.all(["0", "1", "2", "3"].map(walk));
  expect(Math.max(...seen)).toBeGreaterThan(0);
});

test("play walks through the steps and pauses", async ({ page }) => {
  await open(page);
  await goTo(page, 0);
  await page.getByTestId("play").click();
  await expect(strip(page)).not.toHaveAttribute("data-step", "0");
  await page.getByTestId("play").click();
  await expect(page.getByTestId("play")).toHaveText("Play");
});

test("the instruction study redraws for another method", async ({ page }) => {
  await page.goto("/");
  const chart = page.getByTestId("amnesia").locator("svg");
  await expect(chart).toHaveAttribute("aria-label", /H2O/);
  await page.getByTestId("amnesia-method").selectOption("ours");
  await expect(chart).toHaveAttribute("aria-label", /Ours/);
});

test("choosing a task redraws the results", async ({ page }) => {
  await page.goto("/");
  const chart = page.getByTestId("pareto").locator("svg");
  await expect(chart).toHaveAttribute("aria-label", /All four tasks/);
  await page.getByTestId("task").selectOption("copy_span");
  await expect(chart).toHaveAttribute("aria-label", /Copy a span/);
});
