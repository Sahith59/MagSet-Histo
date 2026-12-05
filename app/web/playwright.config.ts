import { defineConfig, devices } from "@playwright/test";

const PORT = Number(process.env.E2E_PORT ?? 3100);
const includeScreenshots = process.env.SCREENSHOTS === "1";
const includeLive = process.env.LIVE === "1";
const ignored = [...(includeScreenshots ? [] : ["**/screenshots.spec.ts"]), ...(includeLive ? [] : ["**/live.spec.ts"])];

export default defineConfig({
  testDir: "./e2e",
  testIgnore: ignored,
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  reporter: [["list"]],
  timeout: 60_000,
  use: {
    baseURL: `http://localhost:${PORT}`,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } } }],
  webServer: {
    command: `pnpm exec next dev --port ${PORT}`,
    url: `http://localhost:${PORT}`,
    env: { NEXT_PUBLIC_API_MODE: "mock" },
    reuseExistingServer: !process.env.CI,
    timeout: 180_000,
  },
});
