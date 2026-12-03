import path from "node:path";
import { expect, test, type Page } from "@playwright/test";

const OUT = path.join(__dirname, "..", "screenshots");
const FIXTURES = path.join(__dirname, "fixtures");
const PHOTOS = ["synthetic-dense.png", "synthetic-glandular.jpg", "synthetic-crowded.png"].map((f) => path.join(FIXTURES, f));

async function useTheme(page: Page, theme: "light" | "dark") {
  await page.addInitScript((value) => {
    try {
      localStorage.setItem("breakhis-workbench:theme", value);
    } catch {}
  }, theme);
}

async function shot(page: Page, theme: string, name: string, fullPage = true) {
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(OUT, `${theme}-${name}.png`), fullPage });
}

async function analyzeFixtures(page: Page) {
  await page.goto("/");
  await page.getByTestId("file-input-hero").setInputFiles(PHOTOS);
  await page.getByRole("button", { name: /Analyze 3 photos/ }).click();
  await expect(page.locator('[data-testid="queue-item"][data-status="done"]')).toHaveCount(3, { timeout: 30_000 });
  await page.getByTestId("queue-item").first().getByRole("button").first().click();
  await expect(page.getByTestId("decision-panel")).toBeVisible();
}

for (const theme of ["light", "dark"] as const) {
  test.describe(`${theme} theme`, () => {
    test.beforeEach(async ({ page }) => {
      await useTheme(page, theme);
    });

    test("analyze, history and model pages", async ({ page }) => {
      await page.goto("/");
      await expect(page.getByText("Drop microscope photos here")).toBeVisible();
      await shot(page, theme, "01-analyze-empty", false);

      await analyzeFixtures(page);
      await shot(page, theme, "02-analyze-result");

      await page.getByText("Side by side").click();
      await page.getByText(/^Step 2:/).click();
      await shot(page, theme, "03-analyze-side-by-side");

      await page.getByRole("link", { name: /^History/ }).click();
      await expect(page.getByTestId("history-row")).toHaveCount(3);
      await shot(page, theme, "04-history");

      await page.getByRole("link", { name: "Models", exact: true }).click();
      await expect(page.getByRole("heading", { name: "Models", level: 1 })).toBeVisible();
      await expect(page.getByRole("table")).toBeVisible();
      await shot(page, theme, "05-models");

      await page.goto("/models/uni2h-conch");
      await expect(page.getByRole("heading", { name: "Per-class recall" })).toBeVisible();
      await shot(page, theme, "06-model-card");

      await page.goto("/method");
      await shot(page, theme, "07-method");
    });

    test("tablet width", async ({ page }) => {
      await page.setViewportSize({ width: 820, height: 1180 });
      await analyzeFixtures(page);
      await shot(page, theme, "08-analyze-tablet");
    });

    test("backend offline", async ({ page }) => {
      await page.addInitScript(() => sessionStorage.setItem("breakhis-workbench:mode", "live"));
      await page.route("http://127.0.0.1:8000/**", (route) => route.abort("connectionrefused"));
      await page.goto("/");
      await expect(page.getByText(/is not responding/)).toBeVisible({ timeout: 15_000 });
      await shot(page, theme, "09-offline", false);
    });
  });
}

test("printable report", async ({ page }) => {
  await useTheme(page, "light");
  await page.addInitScript(() => {
    window.print = () => undefined;
  });
  await page.goto("/");
  await page.getByTestId("file-input-hero").setInputFiles(PHOTOS[2]);
  await page.getByRole("button", { name: "Analyze 1 photo" }).click();
  await expect(page.getByTestId("decision-panel")).toBeVisible({ timeout: 15_000 });
  await page.getByRole("button", { name: "Print report" }).click();
  await expect(page.getByTestId("print-root")).toHaveAttribute("data-ready", "true");
  await page.emulateMedia({ media: "print" });
  await page.setViewportSize({ width: 820, height: 1060 });
  await page.waitForTimeout(400);
  await page.getByTestId("print-root").screenshot({ path: path.join(OUT, "light-10-print-report.png") });
});
