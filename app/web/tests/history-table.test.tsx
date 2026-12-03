import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { HistoryTable } from "@/components/history/history-table";
import { makeEntry } from "./fixtures";

const entries = [
  makeEntry({ id: "a", filename: "alpha.png", pMalignant: 0.8, createdAt: "2026-12-01T10:00:00Z" }),
  makeEntry({
    id: "b",
    filename: "bravo.png",
    pMalignant: 0.1,
    step1Label: "benign",
    step2Applied: false,
    finalLabel: "benign",
    finalDisplay: "Benign",
    createdAt: "2026-12-01T11:00:00Z",
  }),
  makeEntry({
    id: "c",
    filename: "charlie.png",
    pMalignant: 0.95,
    finalLabel: "papillary",
    topSubtype: "papillary",
    modelId: "uni2h",
    modelName: "UNI2-h (Lang preprocessing)",
    createdAt: "2026-12-01T09:00:00Z",
  }),
];

function setup() {
  const handlers = { onOpen: vi.fn(), onReport: vi.fn(), onRemove: vi.fn() };
  render(<HistoryTable entries={entries} {...handlers} />);
  return { user: userEvent.setup(), handlers };
}

function fileOrder(): string[] {
  return screen.getAllByTestId("history-row").map((row) => within(row).getAllByRole("cell")[1].textContent ?? "");
}

describe("HistoryTable", () => {
  it("lists the newest result first by default", () => {
    setup();
    expect(fileOrder().map((t) => t.slice(0, 5))).toEqual(["bravo", "alpha", "charl"]);
  });

  it("sorts by P(malignant) and announces the sort direction", async () => {
    const { user } = setup();
    const header = screen.getByRole("columnheader", { name: /P\(malignant\)/ });
    await user.click(within(header).getByRole("button"));
    expect(header).toHaveAttribute("aria-sort", "descending");
    expect(fileOrder().map((t) => t.slice(0, 5))).toEqual(["charl", "alpha", "bravo"]);

    await user.click(within(header).getByRole("button"));
    expect(header).toHaveAttribute("aria-sort", "ascending");
    expect(fileOrder().map((t) => t.slice(0, 5))).toEqual(["bravo", "alpha", "charl"]);
  });

  it("filters by file name, answer and model", async () => {
    const { user } = setup();
    await user.type(screen.getByLabelText("Search file names"), "ALP");
    expect(screen.getAllByTestId("history-row")).toHaveLength(1);
    expect(screen.getByText("Showing 1 of 3 results")).toBeInTheDocument();

    await user.clear(screen.getByLabelText("Search file names"));
    await user.selectOptions(screen.getByLabelText("Answer"), "benign");
    expect(fileOrder()).toEqual([expect.stringContaining("bravo")]);

    await user.selectOptions(screen.getByLabelText("Answer"), "all");
    await user.selectOptions(screen.getByLabelText("Model"), "uni2h");
    expect(fileOrder()).toEqual([expect.stringContaining("charlie")]);
  });

  it("offers a way out when filters hide every row", async () => {
    const { user } = setup();
    await user.type(screen.getByLabelText("Search file names"), "zzz");
    expect(screen.queryAllByTestId("history-row")).toHaveLength(0);
    await user.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(screen.getAllByTestId("history-row")).toHaveLength(3);
  });

  it("calls open, report and remove for the right row", async () => {
    const { user, handlers } = setup();
    await user.click(screen.getByRole("button", { name: "Open alpha.png" }));
    await user.click(screen.getByRole("button", { name: "Print report for bravo.png" }));
    await user.click(screen.getByRole("button", { name: "Remove charlie.png from history" }));
    expect(handlers.onOpen).toHaveBeenCalledWith(expect.objectContaining({ id: "a" }));
    expect(handlers.onReport).toHaveBeenCalledWith(expect.objectContaining({ id: "b" }));
    expect(handlers.onRemove).toHaveBeenCalledWith(expect.objectContaining({ id: "c" }));
  });

  it("marks step 2 as not applied for benign rows", () => {
    setup();
    const benignRow = screen.getAllByTestId("history-row").find((row) => row.textContent?.includes("bravo"));
    expect(benignRow).toHaveTextContent("not applied");
  });
});
