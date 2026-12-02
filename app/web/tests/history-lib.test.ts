import { describe, expect, it } from "vitest";
import { sortHistory, summarizeResult, toCsv, toJson } from "@/lib/history";
import { formatF1, formatRate, formatSd } from "@/lib/format";
import { makeBenignResult, makeEntry, makeResult } from "./fixtures";

describe("history export", () => {
  it("summarizes a result with its top subtype even when step 2 was not applied", () => {
    const entry = summarizeResult(makeBenignResult(), { source: "live", modelName: "UNI2-h", thumb: null });
    expect(entry.finalLabel).toBe("benign");
    expect(entry.step2Applied).toBe(false);
    expect(entry.topSubtype).toBe("ductal");
    expect(entry.topSubtypeP).toBe(0.52);
    expect(entry.method).toBe("gradcam");
  });

  it("writes CSV with a header row and escapes commas and quotes", () => {
    const csv = toCsv([makeEntry({ filename: 'odd, "name".png', warnings: ["a", "b"] })]);
    const [header, row] = csv.trim().split("\r\n");
    expect(header.split(",")).toContain("p_ductal_given_malignant");
    expect(row).toContain('"odd, ""name"".png"');
    expect(row).toContain("a | b");
    const columns = header.split(",");
    expect(columns).toContain("confidence");
    expect(csv).toContain(",0.56,");
  });

  it("carries the answer's confidence and sorts results without one last", () => {
    expect(summarizeResult(makeResult(), { source: "live", modelName: "UNI2-h", thumb: null }).confidence).toBe(0.5893);
    const rows = [makeEntry({ id: "x", confidence: null }), makeEntry({ id: "y", confidence: 0.9 }), makeEntry({ id: "z", confidence: 0.4 })];
    expect(sortHistory(rows, "confidence", "descending").map((r) => r.id)).toEqual(["y", "z", "x"]);
    expect(sortHistory(rows, "confidence", "ascending").map((r) => r.id)).toEqual(["z", "y", "x"]);
  });

  it("writes JSON with the research notice and without thumbnails", () => {
    const parsed = JSON.parse(toJson([makeEntry({ thumb: "data:image/jpeg;base64,xx" })], "2026-12-01T00:00:00Z"));
    expect(parsed.notice).toBe("Research use only. Not for clinical diagnosis.");
    expect(parsed.results[0]).not.toHaveProperty("thumb");
    expect(parsed.results[0].finalLabel).toBe("ductal");
    expect(parsed.results[0].confidence).toBe(0.56);
  });

  it("keeps the full result's numbers intact", () => {
    const entry = summarizeResult(makeResult(), { source: "mock", modelName: "UNI2-h", thumb: null });
    expect(entry.pMalignant).toBe(0.83);
    expect(entry.source).toBe("mock");
  });
});

describe("metric formatting", () => {
  it("shows fractions and percentages from the API the same way", () => {
    expect(formatRate(0.7083)).toBe("70.83%");
    expect(formatRate(70.83)).toBe("70.83%");
  });

  it("expresses the split SD in percentage points of the accuracy's unit", () => {
    expect(formatSd(0.0466, 0.7083)).toBe("4.66 pp");
    expect(formatSd(4.66, 70.83)).toBe("4.66 pp");
  });

  it("shows macro F1 on its own scale", () => {
    expect(formatF1(0.5124)).toBe("0.512");
  });
});
