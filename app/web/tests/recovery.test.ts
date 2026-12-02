import { beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "@/lib/api/errors";
import { makeEntry } from "./fixtures";

const resultMock = vi.fn();

vi.mock("@/lib/api", async (importOriginal) => {
  const original = await importOriginal<typeof import("@/lib/api")>();
  return { ...original, getApi: () => ({ result: resultMock }) };
});

const { openHistoryEntry, recoveryFailure } = await import("@/lib/store/actions");
const { useWorkspace } = await import("@/lib/store/workspace");

describe("reopening a history row", () => {
  beforeEach(() => {
    resultMock.mockReset();
    useWorkspace.setState({ results: {}, recovery: null, selection: null });
  });

  it("treats not_found as a result that expired on the server", async () => {
    resultMock.mockRejectedValue(new ApiError("not_found", { status: 404, serverMessage: "No result with this id" }));
    const entry = makeEntry({ id: "gone" });

    await openHistoryEntry(entry);

    expect(resultMock).toHaveBeenCalledWith("gone");
    expect(useWorkspace.getState().recovery).toEqual({ id: "gone", state: "expired" });
    expect(useWorkspace.getState().selection).toEqual({ kind: "result", id: "gone" });
  });

  it("keeps other failures apart from expiry so they can be retried", () => {
    const recovery = recoveryFailure("r1", new ApiError("network", { serverMessage: "Failed to fetch" }));
    expect(recovery).toEqual({ id: "r1", state: "failed", title: "API not reachable", detail: "Failed to fetch" });
  });

  it("clears the recovery state when the API still has the result", async () => {
    const entry = makeEntry({ id: "kept" });
    resultMock.mockResolvedValue({ id: "kept" });

    await openHistoryEntry(entry);

    expect(useWorkspace.getState().recovery).toBeNull();
  });
});
