import Link from "next/link";
import type { ModelCard } from "@/lib/api";
import { classContext } from "@/lib/decision";
import type { FinalLabel } from "@/lib/labels";

export function ClassContextNote({ card, label }: { card: ModelCard | undefined; label: FinalLabel }) {
  const context = classContext(card, label);
  if (!context) return null;
  return (
    <div
      data-testid="class-context"
      data-kind={context.kind}
      className="mt-4 rounded-[12px] bg-[linear-gradient(180deg,var(--accent-wash),color-mix(in_oklab,var(--accent-wash)_45%,var(--surface)))] px-3.5 py-3 text-ui shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--accent)_14%,transparent)]"
    >
      <p className="text-ink">{context.sentence}</p>
      {context.caveat ? <p className="mt-1 text-cap text-ink-2">{context.caveat}</p> : null}
      <p className="mt-1.5 text-cap text-ink-3">
        {context.kind === "own" ? `Test, mean of ${context.splits} patient splits, from the ` : "Details in the "}
        <Link href={context.cardHref} className="font-semibold text-accent underline-offset-2 hover:underline">
          model card
        </Link>
        .
      </p>
    </div>
  );
}
