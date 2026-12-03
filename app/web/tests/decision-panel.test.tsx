import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { DecisionPanel } from "@/components/decision/decision-panel";
import { makeBenignResult, makeCard, makeInterimCard, makeResult } from "./fixtures";

describe("DecisionPanel", () => {
  it("shows a malignant photo going through both steps to a subtype answer", () => {
    render(<DecisionPanel result={makeResult()} card={makeCard()} source="live" animate={false} />);

    const step1 = screen.getByRole("region", { name: /benign or malignant/i });
    expect(within(step1).getByText("Malignant")).toBeInTheDocument();
    expect(within(step1).getByRole("img", { name: /P\(malignant\) 0\.83.*Threshold 0\.50/ })).toBeInTheDocument();

    const step2 = screen.getByRole("region", { name: /malignant subtype/i });
    expect(within(step2).getByText("Applied")).toBeInTheDocument();
    expect(within(step2).getByTestId("subtype-row-ductal")).toHaveTextContent("Ductal (chosen)0.71");

    expect(screen.getByTestId("final-label")).toHaveTextContent("Ductal carcinoma");
    expect(screen.getByText(/at or above the 0\.50 threshold, so step 2 ran and chose ductal \(0\.71/)).toBeInTheDocument();
  });

  it("states that step 2 was not applied for a benign photo while still showing its scores", () => {
    render(<DecisionPanel result={makeBenignResult()} card={makeCard()} source="live" animate={false} />);

    const step2 = screen.getByRole("region", { name: /malignant subtype/i });
    expect(within(step2).getByText("Not applied")).toBeInTheDocument();
    expect(within(step2).getByText(/not used\. They are shown for transparency/)).toBeInTheDocument();
    expect(within(step2).queryByText(/chosen/)).not.toBeInTheDocument();
    expect(within(step2).getAllByRole("listitem")).toHaveLength(4);

    expect(screen.getByTestId("final-label")).toHaveTextContent("Benign");
    expect(screen.getByText(/below the 0\.50 threshold, so the photo is labelled benign/)).toBeInTheDocument();
  });

  it("puts the answer in context with the model card's test recall for that class", () => {
    render(<DecisionPanel result={makeResult()} card={makeCard()} source="live" animate={false} />);
    expect(screen.getByText(/UNI2-h labelled 83\.21% of truly ductal photos as ductal/)).toBeInTheDocument();
    expect(screen.getByText(/Test, mean of 10 patient splits/)).toBeInTheDocument();
  });

  it("says an interim model's figures come from the closest measured model and links its card", () => {
    render(<DecisionPanel result={makeResult()} card={makeInterimCard()} source="live" animate={false} />);
    const context = screen.getByTestId("class-context");
    expect(context).toHaveAttribute("data-kind", "reference");
    expect(context).toHaveTextContent(
      "Reference figure from the closest measured model (UNI2-h two-step SVM, test, mean of 10 patient splits): it labelled 91.62% of truly ductal test photos as ductal",
    );
    expect(context).toHaveTextContent("no held-out estimate of its own");
    expect(context).not.toHaveTextContent("On held-out test patients");
    expect(within(context).getByRole("link", { name: "model card" })).toHaveAttribute("href", "/models/uni2h-conch");
  });

  it("shows the answer's confidence with its band and the card's calibration sentence", () => {
    render(<DecisionPanel result={makeResult()} card={makeCard()} source="live" animate={false} />);
    const meter = screen.getByTestId("confidence");
    expect(meter).toHaveTextContent("59%");
    expect(meter).toHaveTextContent("Low");
    expect(meter).toHaveTextContent("On test patients, answers this confident were right 52% of the time (20% of photos).");
    expect(within(meter).getByRole("meter", { name: /Confidence/ })).toHaveAttribute("aria-valuenow", "59");
  });

  it("shows only the score when the card has no calibration table", () => {
    const card = makeCard();
    render(
      <DecisionPanel
        result={makeResult()}
        card={{ ...card, evaluation: { ...card.evaluation, confidence_calibration: undefined } }}
        source="live"
        animate={false}
      />,
    );
    expect(screen.getByTestId("confidence")).toHaveTextContent("59%");
    expect(screen.queryByText(/answers this confident/)).not.toBeInTheDocument();
  });

  it("does not invent context when no model card is available", () => {
    render(<DecisionPanel result={makeResult()} card={undefined} source="live" animate={false} />);
    expect(screen.queryByText(/labelled .* of truly/)).not.toBeInTheDocument();
  });

  it("lists warnings, timing, the research notice and marks mock results", () => {
    render(<DecisionPanel result={makeResult()} card={makeCard()} source="mock" animate={false} />);
    expect(screen.getByRole("region", { name: "Warnings" })).toHaveTextContent("BreakHis photos are 700 × 460");
    expect(screen.getByText("1.84 s total")).toBeInTheDocument();
    expect(screen.getByText("Mock")).toBeInTheDocument();
    expect(screen.getByText("Research use only. Not for clinical diagnosis.")).toBeInTheDocument();
  });
});
