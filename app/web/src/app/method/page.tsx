import type { Metadata } from "next";
import Link from "next/link";
import type { ReactNode } from "react";

export const metadata: Metadata = { title: "Method" };

const CLASS_ROWS = [
  { source: "Adenosis, fibroadenoma, phyllodes tumour, tubular adenoma", answer: "Benign", photos: "2,480", tone: "benign" },
  { source: "Ductal carcinoma", answer: "Ductal", photos: "3,451", tone: "malignant" },
  { source: "Lobular carcinoma", answer: "Lobular", photos: "626", tone: "malignant" },
  { source: "Mucinous carcinoma", answer: "Mucinous", photos: "792", tone: "malignant" },
  { source: "Papillary carcinoma", answer: "Papillary", photos: "560", tone: "malignant" },
] as const;

const SPLIT = [
  { role: "Training", ids: 58, detail: "27 ductal, 3 lobular, 7 mucinous, 4 papillary, 17 benign", use: "Fits both steps." },
  { role: "Validation", ids: 11, detail: "5 ductal, 1 lobular, 1 mucinous, 1 papillary, 3 benign", use: "Chooses settings and thresholds." },
  { role: "Test", ids: 12, detail: "5 ductal, 1 lobular, 1 mucinous, 1 papillary, 4 benign", use: "Scored once; the reported numbers." },
] as const;

const TOTAL_IDS = SPLIT.reduce((sum, s) => sum + s.ids, 0);

function Section({ id, title, children }: { id: string; title: string; children: ReactNode }) {
  return (
    <section aria-labelledby={id} className="flex flex-col gap-4 border-t border-rule pt-8">
      <h2 id={id} className="font-serif text-h2 text-ink">
        {title}
      </h2>
      <div className="flex max-w-[66ch] flex-col gap-4 text-body leading-[1.65] text-ink-2 [&_strong]:font-semibold [&_strong]:text-ink">
        {children}
      </div>
    </section>
  );
}

function SplitDiagram() {
  const fills = ["bg-ink", "bg-ink-3", "bg-malignant"];
  return (
    <figure className="font-sans not-italic">
      <div className="flex h-9 overflow-hidden rounded-ctl" aria-hidden="true">
        {SPLIT.map((s, i) => (
          <div
            key={s.role}
            className={`${fills[i]} flex items-center px-2 text-cap font-semibold text-on-ink`}
            style={{ width: `${(s.ids / TOTAL_IDS) * 100}%` }}
          >
            {s.ids}
          </div>
        ))}
      </div>
      <table className="mt-3 w-full border-collapse text-ui">
        <caption className="sr-only">Patient IDs per role in each split</caption>
        <thead>
          <tr className="text-left text-cap text-ink-2">
            <th scope="col" className="pb-1.5 font-semibold">Role</th>
            <th scope="col" className="pb-1.5 text-right font-semibold">Patient IDs</th>
            <th scope="col" className="pb-1.5 pl-4 font-semibold">Composition</th>
            <th scope="col" className="hidden pb-1.5 pl-4 font-semibold md:table-cell">Used for</th>
          </tr>
        </thead>
        <tbody>
          {SPLIT.map((s, i) => (
            <tr key={s.role} className="border-t border-rule align-top">
              <th scope="row" className="py-2 pr-2 text-left font-semibold whitespace-nowrap text-ink">
                <span aria-hidden="true" className={`mr-2 inline-block size-2.5 rounded-[2px] ${fills[i]}`} />
                {s.role}
              </th>
              <td className="tabular py-2 text-right text-ink">{s.ids}</td>
              <td className="py-2 pl-4 text-ink-2">{s.detail}</td>
              <td className="hidden py-2 pl-4 text-ink-2 md:table-cell">{s.use}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <figcaption className="mt-2 text-cap text-ink-2">
        One of ten outer shuffles. The held-out 30% of patient IDs is cut into 15% validation and 15% test; every photo of
        a patient stays in that patient&apos;s role.
      </figcaption>
    </figure>
  );
}

function Facts() {
  const facts: [string, string][] = [
    ["Photos", "7,909"],
    ["Patient folders", "82"],
    ["Magnifications", "40×, 100×, 200×, 400×"],
    ["Photo size", "700 × 460 px"],
    ["Benign photos", "2,480"],
    ["Malignant photos", "5,429"],
    ["Answers", "5"],
  ];
  return (
    <aside aria-label="BreakHis at a glance" className="card self-start p-5 lg:sticky lg:top-24">
      <h2 className="text-ui font-semibold text-ink">BreakHis at a glance</h2>
      <dl className="tabular mt-3 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-ui">
        {facts.map(([term, value]) => (
          <div key={term} className="contents">
            <dt className="text-ink-2">{term}</dt>
            <dd className="text-right font-semibold text-ink">{value}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-3 border-t border-rule pt-3 text-cap text-ink-2">
        Accuracy figures live on each{" "}
        <Link href="/models" className="font-semibold text-ink underline underline-offset-2">
          model card
        </Link>
        , exactly as the API reports them.
      </p>
    </aside>
  );
}

export default function MethodPage() {
  return (
    <div className="enter mx-auto w-full max-w-[1200px] px-4 py-10 md:px-8">
      <header className="max-w-[68ch]">
        <h1 className="font-serif text-display text-ink">Method</h1>
        <p className="mt-4 max-w-[60ch] text-prose text-ink-2">
          One microscope photo goes in and one answer comes out: benign, or one of four breast carcinoma types. This page
          explains where the training photos come from, how patients are kept apart for testing, how the two steps work,
          and what the heatmap does and does not show.
        </p>
      </header>

      <div
        role="note"
        className="mt-8 flex max-w-[68ch] flex-col gap-1 rounded-[16px] bg-malignant-wash px-5 py-4 shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--malignant)_25%,transparent)]"
      >
        <p className="text-h3 font-bold text-ink">Research use only. Not for clinical diagnosis.</p>
        <p className="text-body text-ink-2">
          This is a research classifier trained and tested on one public dataset. It is not a medical device, has not been
          validated on other hospitals&apos; slides, and must not guide the care of any patient.
        </p>
      </div>

      <div className="mt-10 grid gap-10 lg:grid-cols-[minmax(0,1fr)_280px]">
        <div className="flex flex-col gap-10">
          <Section id="data" title="The photos">
            <p>
              BreakHis holds 7,909 RGB photos of breast tumour tissue stained with haematoxylin and eosin, taken from 82
              patient folders at four magnifications (40×, 100×, 200× and 400×). Almost all are 700 × 460 pixels. The
              eight original tumour types are pooled into the five answers this app gives.
            </p>
            <table className="w-full border-collapse font-sans text-ui">
              <caption className="sr-only">How the original BreakHis types map to the five answers</caption>
              <thead>
                <tr className="text-left text-cap text-ink-2">
                  <th scope="col" className="pb-1.5 font-semibold">BreakHis type</th>
                  <th scope="col" className="pb-1.5 font-semibold">Answer</th>
                  <th scope="col" className="pb-1.5 text-right font-semibold">Photos</th>
                </tr>
              </thead>
              <tbody>
                {CLASS_ROWS.map((row) => (
                  <tr key={row.answer} className="border-t border-rule">
                    <td className="py-2 pr-4 text-ink-2">{row.source}</td>
                    <td className={`py-2 pr-4 font-semibold ${row.tone === "benign" ? "text-benign" : "text-malignant"}`}>
                      {row.answer}
                    </td>
                    <td className="tabular py-2 text-right text-ink">{row.photos}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Section>

          <Section id="split" title="Keeping test patients unseen">
            <p>
              The evaluation follows the patient split of Lang et al. (SPIE 2021). Photos are grouped by patient ID, never
              by photo, so no patient contributes to both training and test. The split is repeated over ten outer shuffles
              and every reported figure is the <strong>mean over those ten test sets</strong>.
            </p>
            <SplitDiagram />
            <p>
              Choices such as features, thresholds and model settings are made on validation patients only. Test patients
              are scored once, after the candidates were locked. Because the protocol counts patient IDs, a few related
              filename stems can still fall on both sides of a split; the split was not altered to hide this.
            </p>
          </Section>

          <Section id="steps" title="Two steps, one answer">
            <p>
              <strong>Step 1</strong> asks whether the tissue is benign or malignant. A small head on top of a frozen
              pathology encoder outputs P(malignant), a score between 0 and 1. If it is at or above the threshold (0.50
              unless validation chose otherwise), the photo is treated as malignant. Below it, the answer is benign and the
              process stops.
            </p>
            <p>
              <strong>Step 2</strong> runs only for malignant photos. A second head, trained on malignant training photos
              only, splits the estimate across ductal, lobular, mucinous and papillary carcinoma. These four values are
              conditional on malignancy and add up to 1; the largest becomes the answer.
            </p>
            <p>
              Each photo is judged alone. The app never averages several photos of a patient into one answer, and the
              result does not depend on which other photos are in the queue.
            </p>
          </Section>

          <Section id="gradcam" title="What the heatmap shows">
            <p>
              Grad-CAM asks which parts of the photo raised the score of a chosen output. It follows the gradient of that
              score back to each encoder&apos;s grid of image patches (16 &times; 16 for UNI2-h, 28 &times; 28 for CONCH),
              weights each patch by how much it mattered and keeps the positive part. The two maps are averaged and scaled
              from 0 to 1. The map is computed on a coarse patch grid and smoothed up to
              photo size, so its edges are soft.
            </p>
            <p>
              Each map explains the answer the model actually gave, as standard Grad-CAM does: step 1 explains
              &ldquo;benign&rdquo; or &ldquo;malignant&rdquo;, whichever it chose, and step 2 explains the chosen subtype. Red
              marks the strongest evidence and blue the weakest, on the jet colour scale used in most Grad-CAM figures.
            </p>
            <p>
              We checked the maps with a deletion test on 40 BreakHis photos (8 per class), run through the app&apos;s
              UNI2-h + CONCH model: blurring the half of the view that Grad-CAM rates highest lowered the subtype probability
              by 0.29 on average, against 0.16 for a random half and 0.06 for the lowest-rated half (step 1: 0.14, 0.08 and
              0.02). Grad-CAM++ uses the same gradients with a different weighting that assumes CNN features that are never
              negative; on these transformers it did no better than random (0.16 and 0.09), so it is offered for comparison
              only. The viewer shows the central part of the
              photo that the model reads, so the map runs edge to edge as in standard Grad-CAM figures.
            </p>
            <p>
              A bright region is where the model drew evidence. It is not an outline of tumour, and it can highlight stain
              artefacts or background just as readily as diagnostic structures.
            </p>
          </Section>

          <Section id="numbers" title="Reading the numbers">
            <dl className="flex flex-col gap-3 font-sans text-body">
              {[
                ["Five-category accuracy", "The share of test photos whose final answer is exactly right among the five."],
                ["Binary accuracy", "The share of test photos placed correctly as benign or malignant. A ductal photo called lobular is still right here, so this is always the higher figure."],
                ["Recall for a class", "Of the test photos that truly belong to that class, the share the model labelled as that class."],
                ["Macro F1", "F1 balances precision and recall for one class; macro F1 averages it over the five classes, each weighted equally, so rare classes count as much as ductal."],
                ["P(malignant)", "The step 1 score for one photo. It is a model output, not a calibrated clinical risk."],
              ].map(([term, text]) => (
                <div key={term} className="grid gap-1 md:grid-cols-[12rem_1fr] md:gap-4">
                  <dt className="font-semibold text-ink">{term}</dt>
                  <dd className="text-ink-2">{text}</dd>
                </div>
              ))}
            </dl>
          </Section>

          <Section id="limits" title="Known limits">
            <p>
              Training includes only 3 lobular, 4 papillary and 7 mucinous patients, so those subtypes are recognised far
              less often than ductal carcinoma; the per-class recall on the model card shows by how much. All photos come
              from one dataset, so performance on other laboratories&apos; staining and scanners is unknown.
            </p>
          </Section>
        </div>
        <Facts />
      </div>
    </div>
  );
}
