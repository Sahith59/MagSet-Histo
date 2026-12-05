# BreakHis Workbench (frontend)

**Research use only. Not for clinical diagnosis.**

A private Next.js interface for the two-step BreakHis photo classifier. It talks to the FastAPI backend in `app/api` through the interface in [`app/CONTRACT.md`](../CONTRACT.md). The design system is in [`DESIGN.md`](DESIGN.md).

## Prerequisites

- Node 20 or newer (tested on Node 26) and pnpm 10 (`corepack enable` or `brew install pnpm`).
- For live mode: the backend running on `http://127.0.0.1:8000` (`app/run_api.sh`).
- For the end-to-end tests: Playwright's Chromium (`pnpm exec playwright install chromium`).

## Run

From the repository root:

```bash
app/run_web.sh            # live API, http://localhost:3000
app/run_web.sh --mock     # no backend needed: mock responses generated in the browser
app/run_web.sh --prod     # production build + serve (live API)
app/run_web.sh --check    # lint, typecheck, unit tests, production build
app/run_web.sh --e2e      # Playwright end-to-end tests in mock mode
```

Or inside `app/web`: `pnpm install`, then `pnpm dev`, `pnpm dev:mock`, `pnpm build && pnpm start`, `pnpm lint`, `pnpm typecheck`, `pnpm test`, `pnpm e2e`, `pnpm screenshots`.

Open **http://localhost:3000** (or `http://127.0.0.1:3000`). The API's CORS allows only these two origins.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `NEXT_PUBLIC_API_MODE` | `live` | `live` calls the backend. `mock` generates CONTRACT-shaped responses (with heatmaps) in the browser. |
| `NEXT_PUBLIC_API_BASE` | `http://127.0.0.1:8000` | Backend base URL in live mode. |

Both are inlined at build time, so rebuild after changing them. When the live API does not answer, the app shows how to start it and retries with backoff (2 s doubling to 30 s). It also offers **Use mock data for this session**. Mock results are labelled *Mock* everywhere, including exports and printed reports.

## What is where

| Route | Purpose |
| --- | --- |
| `/` | Analyze: queue photos (PNG, JPEG, TIFF; 20 MB each). They are sent **one at a time**, each as its own `POST /api/predict`. Choose the model and Grad-CAM or Grad-CAM++, then inspect the photo, heatmap and two-step decision. |
| `/history` | Every result in this browser: sortable and filterable. Export CSV or JSON, or print a one-page report. |
| `/models`, `/models/[id]` | Model cards from `GET /api/models`, shown exactly as reported (test, mean of N patient splits). |
| `/method` | Dataset, Lang patient split (15% validation, 15% test), the two steps and Grad-CAM in plain language. |

Storage: the numbers and a 72 px thumbnail of each result are kept in `localStorage` (`breakhis-workbench:v1`). Full previews and heatmaps stay in memory for the tab. The API keeps results for 30 minutes; History reopens an older result through `GET /api/results/{id}` while it is still there. Nothing is sent anywhere else.

## Code map

- `src/lib/api/`: zod schemas from the CONTRACT (`schemas.ts`), the live client (`client.ts`), error-code mapping (`errors.ts`) and the mock API (`mock.ts`, `mock-cards.ts`).
- `src/lib/store/`: workspace and API-status stores (zustand), the sequential runner (`runner.ts`), and the print and reopen actions (`actions.ts`).
- `src/components/`: `analyze/` (queue, viewer, zoom and pan, heatmap), `decision/` (step-1 ruler, step-2 bars, answer), `history/`, `models/`, `report/`, `shell/`, `ui/`.
- `tests/`: Vitest and Testing Library tests for the API client's error mapping, the decision panel, the history table, export and formatting.
- `e2e/`: Playwright. `analyze.spec.ts` covers upload, result, overlay toggle and export; `screenshots.spec.ts` refreshes `screenshots/`. `live.spec.ts` is an opt-in check against the real backend (both servers running, frontend on port 3000): `LIVE=1 E2E_PORT=3000 pnpm exec playwright test e2e/live.spec.ts`, which writes `screenshots/live-*.png`. `e2e/fixtures/` holds synthetic, procedurally generated H&E-coloured images (`make_fixtures.py`), not patient data.

## Model card figures

When a card's name or notes mark it as an interim deployment model, or a note says its figures come from another arm ("Closest measured equivalent: …"), the decision panel, printed report, model picker and card page call them reference figures from the closest measured model rather than the model's own. The API's extra error codes `invalid_request` (400) and `not_found` (404) have their own messages; reopening a History row whose result has expired on the server shows the local summary.

## Reading the heatmap

The viewer shows the API's overlay PNG. The server places it over exactly the region the encoders saw. It uses matplotlib's jet scale (blue = weakest, red = strongest evidence), opaque over that region; the opacity slider, 50% by default, blends it with the photo as in standard Grad-CAM figures. The legend uses the same table. If an overlay image is missing, the coarse `raw` grid is drawn in the browser with the same colours, stretched over the whole photo.
