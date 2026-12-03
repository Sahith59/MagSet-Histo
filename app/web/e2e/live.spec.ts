import path from "node:path";
import { expect, test, type Page } from "@playwright/test";

// Live check against the real backend: LIVE=1 E2E_PORT=3000 pnpm exec playwright test e2e/live.spec.ts
// Needs app/run_api.sh on :8000 with the model ready and a live-mode frontend on :3000 (the API's CORS origin).
const OUT = path.join(__dirname, "..", "screenshots");
const SAMPLES = path.join(__dirname, "..", "..", "..", ".local", "app-samples");
const PHOTO = process.env.LIVE_PHOTO ?? path.join(SAMPLES, "sample-03.png");
const MODELS = ["uni2h-conch"] as const;

async function useTheme(page: Page, theme: "light" | "dark") {
  await page.addInitScript((value) => {
    try {
      localStorage.setItem("breakhis-workbench:theme", value);
    } catch {}
  }, theme);
}

async function analyzeLive(page: Page, modelId: string) {
  await page.goto("/");
  await expect(page.getByText("Mock data")).toHaveCount(0);
  const radio = page.locator(`input[name="model"][value="${modelId}"]`);
  await expect(radio).toBeEnabled({ timeout: 120_000 });
  if (!(await radio.isChecked())) await radio.locator("xpath=ancestor::label[1]").click();
  await expect(radio).toBeChecked();
  await page.getByTestId("file-input-hero").setInputFiles(PHOTO);
  await page.getByRole("button", { name: "Analyze 1 photo" }).click();
  await expect(page.getByTestId("decision-panel")).toBeVisible({ timeout: 120_000 });
}

for (const theme of ["light", "dark"] as const) {
  for (const modelId of MODELS) {
    test(`live ${modelId} result, ${theme}`, async ({ page }) => {
      await useTheme(page, theme);
      await analyzeLive(page, modelId);
      await expect(page.getByTestId("class-context")).toBeVisible();
      await expect(page.getByTestId("confidence")).toContainText(/\d+%/);
      await expect(page.getByTestId("confidence")).toContainText("answers this confident were right");
      await expect(page.getByTestId("result-viewer").getByText(/central/)).toBeVisible();
      await expect(page.getByText(/central square/)).toHaveCount(0);
      await page.waitForTimeout(1200);
      await page.screenshot({ path: path.join(OUT, `live-${theme}-${modelId}.png`), fullPage: true });
    });
  }
}

test("live printable report, light", async ({ page }) => {
  await useTheme(page, "light");
  await page.addInitScript(() => {
    window.print = () => undefined;
  });
  await analyzeLive(page, "uni2h-conch");
  await page.getByRole("button", { name: "Print report" }).click();
  await expect(page.getByTestId("print-root")).toHaveAttribute("data-ready", "true");
  await expect(page.getByTestId("report-class-context")).toContainText(/of truly/);
  await expect(page.getByTestId("report-confidence")).toContainText(/Confidence \d+%/);
  await page.emulateMedia({ media: "print" });
  await page.setViewportSize({ width: 820, height: 1060 });
  await page.waitForTimeout(400);
  await page.getByTestId("print-root").screenshot({ path: path.join(OUT, "live-light-print-report.png") });
});

test("live models and model card, light", async ({ page }) => {
  await useTheme(page, "light");
  await page.goto("/models");
  await expect(page.getByRole("table")).toBeVisible({ timeout: 30_000 });
  await page.waitForTimeout(900);
  await page.screenshot({ path: path.join(OUT, "live-light-models.png"), fullPage: true });
  await page.goto("/models/uni2h-conch");
  await expect(page.getByRole("heading", { name: "Per-class recall" })).toBeVisible({ timeout: 30_000 });
  await page.waitForTimeout(600);
  await page.screenshot({ path: path.join(OUT, "live-light-model-card.png"), fullPage: true });
});
