import { describe, expect, it } from "vitest";
import { DEFAULT_SETTINGS, DEFAULT_VIEWER, useWorkspace } from "@/lib/store/workspace";

const migrate = useWorkspace.persist.getOptions().migrate!;

type Saved = { settings: typeof DEFAULT_SETTINGS; viewer: typeof DEFAULT_VIEWER };

describe("saved workspace migration", () => {
  it("moves a saved choice of the retired UNI2-h model to UNI2-h + CONCH and keeps the rest", async () => {
    const saved = { settings: { modelId: "uni2h", method: "gradcam++", explain: false }, viewer: { ...DEFAULT_VIEWER, opacity: 0.8 }, history: [] };

    const state = (await migrate(saved, 1)) as Saved;

    expect(state.settings).toEqual({ modelId: "uni2h-conch", method: "gradcam++", explain: false });
    expect(state.viewer.opacity).toBe(0.8);
  });

  it("still resets an opacity saved before the jet overlay", async () => {
    const saved = { settings: DEFAULT_SETTINGS, viewer: { ...DEFAULT_VIEWER, opacity: 0.9 }, history: [] };

    const state = (await migrate(saved, 0)) as Saved;

    expect(state.viewer.opacity).toBe(DEFAULT_VIEWER.opacity);
    expect(state.settings).toEqual(DEFAULT_SETTINGS);
  });
});
