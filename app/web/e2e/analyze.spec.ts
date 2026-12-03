import { readFileSync } from "node:fs";
import path from "node:path";
import { expect, test } from "@playwright/test";

const FIXTURES = path.join(__dirname, "fixtures");
const PHOTOS = ["synthetic-dense.png", "synthetic-glandular.jpg", "synthetic-crowded.png"].map((f) => path.join(FIXTURES, f));

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    (window as unknown as { __printCalls: number }).__printCalls = 0;
    window.print = () => {
      (window as unknown as { __printCalls: number }).__printCalls += 1;
      window.dispatchEvent(new Event("afterprint"));
    };
  });
});

test("upload, analyze one photo at a time, inspect the overlay and export", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("status").filter({ hasText: "Mock data" })).toBeVisible();

  await page.getByTestId("file-input-hero").setInputFiles(PHOTOS);
  const items = page.getByTestId("queue-item");
  await expect(items).toHaveCount(3);
  await expect(items.nth(0)).toHaveAttribute("data-status", "queued");

  await page.getByRole("button", { name: "Analyze 3 photos" }).click();
  await expect(items.nth(0)).toHaveAttribute("data-status", "running");
  await expect(items.nth(1)).toHaveAttribute("data-status", "queued");
  await expect(items.nth(2)).toHaveAttribute("data-status", "queued");
  await expect(page.locator('[data-testid="queue-item"][data-status="running"]')).toHaveCount(1);

  await expect(page.locator('[data-testid="queue-item"][data-status="done"]')).toHaveCount(3, { timeout: 30_000 });

  await items.nth(0).getByRole("button").first().click();
  const decision = page.getByTestId("decision-panel");
  await expect(decision).toBeVisible();
  await expect(decision.getByTestId("final-label")).not.toBeEmpty();
  await expect(decision.getByTestId("confidence")).toContainText(/\d+%/);
  await expect(decision.getByTestId("confidence")).toContainText("answers this confident were right");
  await expect(decision.getByText(/Research use only\. Not for clinical diagnosis\./)).toBeVisible();

  const viewer = page.getByTestId("result-viewer");
  await expect(viewer.getByTestId("heatmap-layer")).toBeVisible();
  await expect(viewer.getByRole("radio", { name: /^Step 1: (benign|malignant)$/ })).toBeChecked();
  await viewer.getByText(/^Step 2:/).click();
  await expect(viewer.getByRole("radio", { name: /^Step 2:/ })).toBeChecked();
  await expect(viewer.getByText(/^Grad-CAM for the/)).toContainText(/for the (ductal|lobular|mucinous|papillary) answer/);

  await viewer.getByText("Side by side").click();
  await expect(viewer.getByText("With heatmap", { exact: true })).toBeVisible();
  await expect(viewer.getByRole("group", { name: /^Photo\./ })).toBeVisible();

  await viewer.getByLabel(/Heatmap opacity/).fill("0.3");
  await expect(viewer.getByText("30%")).toBeVisible();

  await viewer.getByRole("button", { name: "Zoom in" }).click();
  await expect(viewer.getByText("125%")).toBeVisible();

  await decision.getByRole("button", { name: "Print report" }).click();
  await expect.poll(() => page.evaluate(() => (window as unknown as { __printCalls: number }).__printCalls)).toBe(1);

  await page.getByRole("link", { name: /^History/ }).click();
  await expect(page.getByTestId("history-row")).toHaveCount(3);

  const [csv] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "Export CSV" }).click()]);
  expect(csv.suggestedFilename()).toMatch(/^breakhis-results-.*\.csv$/);
  const csvText = readFileSync(await csv.path(), "utf8").trim().split("\r\n");
  expect(csvText[0]).toContain("result_id,filename");
  expect(csvText[0]).toContain("confidence");
  expect(csvText).toHaveLength(4);

  const [json] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "Export JSON" }).click()]);
  const parsed = JSON.parse(readFileSync(await json.path(), "utf8"));
  expect(parsed.results).toHaveLength(3);
  expect(parsed.notice).toBe("Research use only. Not for clinical diagnosis.");
  expect(parsed.results[0].source).toBe("mock");
});

test("rejects unsupported files before upload with the contract message", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("file-input-hero").setInputFiles(path.join(FIXTURES, "notes.txt"));
  const alert = page.getByRole("alert").filter({ hasText: "1 file was not added" });
  await expect(alert).toBeVisible();
  await expect(alert).toContainText("File type not supported");
  await expect(page.getByTestId("queue-item")).toHaveCount(0);
});

test("maps a server-side error to the photo and lets it be queued again", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("file-input-hero").setInputFiles({
    name: "unreadable-sample.png",
    mimeType: "image/png",
    buffer: readFileSync(path.join(FIXTURES, "synthetic-dense.png")),
  });
  await page.getByRole("button", { name: "Analyze 1 photo" }).click();
  const item = page.getByTestId("queue-item").first();
  await expect(item).toHaveAttribute("data-status", "error", { timeout: 15_000 });
  await expect(item).toContainText("Photo could not be read");
  const alert = page.getByRole("alert").filter({ hasText: "Photo could not be read" });
  await expect(alert).toContainText("HTTP 422");
  await alert.getByRole("button", { name: "Queue again" }).click();
  await expect(item).toHaveAttribute("data-status", "queued");
  await expect(page.getByRole("button", { name: "Analyze 1 photo" })).toBeEnabled();
});

test("viewer supports keyboard zoom and fit", async ({ page }) => {
  await page.goto("/");
  await page.getByTestId("file-input-hero").setInputFiles(PHOTOS[0]);
  await page.getByRole("button", { name: "Analyze 1 photo" }).click();
  await expect(page.getByTestId("decision-panel")).toBeVisible({ timeout: 15_000 });
  const stage = page.getByRole("group", { name: /^Photo with heatmap\./ });
  await stage.focus();
  await page.keyboard.press("+");
  await expect(page.getByText("125%")).toBeVisible();
  await page.keyboard.press("0");
  await expect(page.getByText("100%")).toBeVisible();
});
