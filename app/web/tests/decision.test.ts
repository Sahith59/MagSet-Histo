import { describe, expect, it } from "vitest";
import { calibrationSentence, classContext, confidenceBand, cropNote, evaluationQualifier, evaluationSource, seesCentralRegion, splitCropWarning, CENTRAL_REGION_NOTE } from "@/lib/decision";
import { makeCard, makeInterimCard } from "./fixtures";

describe("evaluation source of a model card", () => {
  it("treats a card without interim or reference notes as its own measurement", () => {
    expect(evaluationSource(makeCard())).toEqual({ kind: "own", referenceName: null, noHeldOutEstimate: false });
    expect(evaluationQualifier(makeCard())).toBe("");
  });

  it("names the closest measured model when a note says the figures come from another arm", () => {
    const source = evaluationSource(makeInterimCard());
    expect(source).toEqual({ kind: "reference", referenceName: "UNI2-h two-step SVM", noHeldOutEstimate: true });
    expect(evaluationQualifier(makeInterimCard())).toBe("closest measured model: UNI2-h two-step SVM");
  });

  it("keeps the note's own wording when it does not describe a two-step SVM", () => {
    const card = makeCard({
      evaluation: {
        ...makeCard().evaluation,
        notes: ["Closest measured equivalent: the logistic heads fit on split 0 (arm h1), not this exact refit."],
      },
    });
    expect(evaluationSource(card).referenceName).toBe("logistic heads fit on split 0");
  });

  it("flags an interim model named as such even without a reference note", () => {
    const card = makeCard({ name: "UNI2-h (interim deployment model)" });
    expect(evaluationSource(card).kind).toBe("interim");
  });
});

describe("classContext", () => {
  it("states own test recall plainly for a measured model", () => {
    const context = classContext(makeCard(), "ductal");
    expect(context?.kind).toBe("own");
    expect(context?.sentence).toBe(
      "On held-out test patients, UNI2-h labelled 83.21% of truly ductal photos as ductal. Overall five-category accuracy is 70.83%.",
    );
    expect(context?.caveat).toBeNull();
    expect(context?.cardHref).toBe("/models/uni2h-conch");
  });

  it("labels interim figures as coming from the closest measured model, keeping the exact numbers", () => {
    const context = classContext(makeInterimCard(), "ductal");
    expect(context?.kind).toBe("reference");
    expect(context?.sentence).toBe(
      "Reference figure from the closest measured model (UNI2-h two-step SVM, test, mean of 10 patient splits): " +
        "it labelled 91.62% of truly ductal test photos as ductal, and its five-category accuracy is 68.54%.",
    );
    expect(context?.caveat).toMatch(/not the deployed model's own figures: it has no held-out estimate/);
    expect(context?.sentence).not.toMatch(/On held-out test patients/);
  });

  it("warns that an interim model's card figures may not describe it", () => {
    const context = classContext(makeCard({ name: "UNI2-h (interim deployment model)" }), "benign");
    expect(context?.sentence).toMatch(/^Model-card reference \(test, mean of 10 patient splits\): 86\.70% of truly benign/);
    expect(context?.caveat).toMatch(/interim deployment model/);
  });
});

describe("crop note", () => {
  const serverWarning =
    "The encoders see only the central 88% of the photo's width and 88% of its height; heatmaps cover that region.";

  it("reads the card's summary, architecture and limitations", () => {
    expect(seesCentralRegion(makeInterimCard())).toBe(true);
    expect(seesCentralRegion(makeCard({ architecture: [{ step: "Input", detail: "Center-crop 224x224." }] }))).toBe(true);
    expect(seesCentralRegion(makeCard())).toBe(false);
    expect(seesCentralRegion(undefined)).toBe(false);
  });

  it("prefers the server's own wording and never calls a rectangle a square", () => {
    const card = makeCard({ architecture: [{ step: "Input", detail: "Squash to 256x256, center crop 224." }] });
    expect(cropNote([serverWarning], card)).toBe(serverWarning);
    expect(cropNote([], card)).toBe(CENTRAL_REGION_NOTE);
    expect(CENTRAL_REGION_NOTE).not.toMatch(/square/);
    expect(cropNote([], makeCard())).toBeNull();
  });

  it("pulls the crop warning out of the list so it is shown once", () => {
    const { crop, others } = splitCropWarning(["Mock response.", serverWarning]);
    expect(crop).toBe(serverWarning);
    expect(others).toEqual(["Mock response."]);
  });
});

describe("confidence", () => {
  it("bands the probability of the answer given", () => {
    expect(confidenceBand(0.95)).toBe("High");
    expect(confidenceBand(0.9)).toBe("High");
    expect(confidenceBand(0.75)).toBe("Moderate");
    expect(confidenceBand(0.5)).toBe("Low");
    expect(confidenceBand(0.42)).toBe("Very low");
  });

  it("states the card's calibration bin for that confidence, or nothing without a table", () => {
    expect(calibrationSentence(makeCard(), 0.93)).toBe(
      "On test patients, answers this confident were right 90% of the time (39% of photos).",
    );
    expect(calibrationSentence(makeCard(), 1)).toMatch(/right 90%/);
    expect(calibrationSentence(makeCard(), 0.62)).toBe(
      "On test patients, answers this confident were right 52% of the time (20% of photos).",
    );
    const bare = makeCard();
    const withoutCalibration = { ...bare, evaluation: { ...bare.evaluation, confidence_calibration: undefined } };
    expect(calibrationSentence(withoutCalibration, 0.93)).toBeNull();
  });
});
