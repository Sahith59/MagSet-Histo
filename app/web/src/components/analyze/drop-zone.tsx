"use client";

import clsx from "clsx";
import { motion } from "framer-motion";
import { ImagePlus, X } from "lucide-react";
import { useRef, useState, type DragEvent, type ReactNode, type RefObject } from "react";
import { Button, IconButton } from "@/components/ui/button";
import { Tilt } from "@/components/ui/tilt";
import { ACCEPTED_EXTENSIONS, ACCEPTED_TYPES } from "@/lib/api";
import { SPRING } from "@/lib/motion";
import { useWorkspace } from "@/lib/store/workspace";

const ACCEPT = [...ACCEPTED_TYPES, ...ACCEPTED_EXTENSIONS].join(",");

/** Deterministic "nuclei" for the illustrated section, so server and client render the same SVG. */
const NUCLEI = Array.from({ length: 46 }, (_, i) => {
  const a = i * 2.399963;
  const r = 7 + Math.sqrt(i) * 6.2;
  return { cx: 120 + Math.cos(a) * r * 1.45, cy: 50 + Math.sin(a) * r * 0.78, r: 1.6 + ((i * 7) % 5) * 0.32 };
});

function useFileDrop(onFiles: (files: File[]) => void) {
  const depth = useRef(0);
  const [dragging, setDragging] = useState(false);
  return {
    dragging,
    handlers: {
      onDragEnter(event: DragEvent<HTMLDivElement>) {
        event.preventDefault();
        depth.current += 1;
        setDragging(true);
      },
      onDragOver(event: DragEvent<HTMLDivElement>) {
        event.preventDefault();
      },
      onDragLeave(event: DragEvent<HTMLDivElement>) {
        event.preventDefault();
        depth.current = Math.max(0, depth.current - 1);
        if (depth.current === 0) setDragging(false);
      },
      onDrop(event: DragEvent<HTMLDivElement>) {
        event.preventDefault();
        depth.current = 0;
        setDragging(false);
        const files = Array.from(event.dataTransfer.files);
        if (files.length > 0) onFiles(files);
      },
    },
  };
}

function FileInput({ inputRef, testId }: { inputRef: RefObject<HTMLInputElement | null>; testId: string }) {
  const addFiles = useWorkspace((s) => s.addFiles);
  return (
    <input
      ref={inputRef}
      type="file"
      multiple
      accept={ACCEPT}
      className="hidden"
      data-testid={testId}
      onChange={(event) => {
        const files = Array.from(event.target.files ?? []);
        if (files.length > 0) addFiles(files);
        event.target.value = "";
      }}
    />
  );
}

/** An illustrated glass slide: frosted label end, a stained tissue section, a coverslip edge. */
function SlideIllustration({ lifted }: { lifted: boolean }) {
  return (
    <motion.div
      animate={lifted ? { y: -14, scale: 1.04 } : { y: 0, scale: 1 }}
      transition={SPRING.gentle}
      style={{ rotateX: 14 }}
      className="relative mx-auto w-[min(440px,78vw)] [transform-style:preserve-3d]"
    >
      <div
        className={clsx(
          "relative aspect-[3/1] overflow-hidden rounded-[10px] transition-shadow duration-300",
          "bg-[linear-gradient(160deg,rgb(255_255_255/0.95),rgb(240_244_250/0.85))]",
          lifted
            ? "shadow-[0_0_0_1px_rgb(21_27_43/0.1),0_2px_0_rgb(21_27_43/0.08),0_44px_60px_-24px_rgb(37_80_224/0.45),0_18px_28px_-16px_rgb(21_27_43/0.35)]"
            : "shadow-[0_0_0_1px_rgb(21_27_43/0.1),0_2px_0_rgb(21_27_43/0.08),0_28px_40px_-22px_rgb(21_27_43/0.4),0_10px_18px_-12px_rgb(21_27_43/0.25)]",
        )}
      >
        <div className="absolute inset-y-0 left-0 flex w-[26%] flex-col justify-center gap-1.5 bg-[repeating-linear-gradient(115deg,#e7ecf5_0_2px,#eef2f8_2px_4px)] px-3 shadow-[inset_-1px_0_0_rgb(21_27_43/0.08)]">
          <span className="h-1.5 w-4/5 rounded-full bg-accent/70" />
          <span className="h-1 w-3/5 rounded-full bg-ink-3/40" />
          <span className="h-1 w-2/3 rounded-full bg-ink-3/30" />
        </div>
        <div className="absolute inset-y-[9%] right-[5%] left-[31%] rounded-[4px] shadow-[inset_0_0_0_1px_rgb(21_27_43/0.07)]">
          <svg viewBox="0 0 240 100" className="size-full" aria-hidden="true">
            <defs>
              <radialGradient id="stain" cx="0.5" cy="0.5" r="0.55">
                <stop offset="0" stopColor="#f3b3cf" />
                <stop offset="0.55" stopColor="#e08fb9" />
                <stop offset="1" stopColor="#c27aac" stopOpacity="0.85" />
              </radialGradient>
            </defs>
            <path
              d="M38 52c-6-20 18-38 46-40 22-2 34 8 56 6 26-2 52 4 62 22 10 18-4 40-30 46-22 5-40-4-62 0-30 6-66-8-72-34z"
              fill="url(#stain)"
              opacity="0.92"
            />
            {NUCLEI.map((n, i) => (
              <circle key={i} cx={n.cx} cy={n.cy} r={n.r} fill="#5b3a8f" opacity={0.55 + (i % 4) * 0.1} />
            ))}
          </svg>
        </div>
        <span className="pointer-events-none absolute inset-0 bg-[linear-gradient(115deg,transparent_30%,rgb(255_255_255/0.55)_45%,transparent_60%)]" />
      </div>
      <div className="absolute inset-x-6 -bottom-7 h-6 rounded-[50%] bg-[radial-gradient(closest-side,rgb(21_27_43/0.22),transparent)] blur-[2px]" />
    </motion.div>
  );
}

function HeroTray() {
  const inputRef = useRef<HTMLInputElement>(null);
  const addFiles = useWorkspace((s) => s.addFiles);
  const { dragging, handlers } = useFileDrop(addFiles);
  return (
    <div
      {...handlers}
      data-testid="drop-zone-hero"
      className={clsx(
        "relative flex min-h-[540px] flex-1 flex-col items-center justify-center gap-8 overflow-hidden rounded-[24px] px-6 py-12 text-center transition-[background-color,box-shadow] duration-300",
        dragging
          ? "bg-accent-wash shadow-[inset_0_0_0_2px_var(--accent),inset_0_2px_12px_rgb(37_80_224/0.12)]"
          : "bg-[radial-gradient(120%_90%_at_50%_0%,var(--surface)_0%,var(--surface-2)_55%,var(--sunken)_100%)] shadow-[inset_0_0_0_1px_var(--rule),inset_0_2px_10px_rgb(21_27_43/0.05)]",
      )}
    >
      <Tilt max={7} className="w-full">
        <SlideIllustration lifted={dragging} />
      </Tilt>
      <div className="max-w-[46ch]">
        <h2 className="font-serif text-h1 text-ink">{dragging ? "Release to add the photos" : "Drop microscope photos here"}</h2>
        <p className="mt-3 text-body text-ink-2">
          PNG, JPEG or TIFF, up to 20 MB each. Each photo is sent on its own and judged once; photos are never pooled.
        </p>
      </div>
      <Button variant="primary" size="lg" icon={<ImagePlus size={18} />} onClick={() => inputRef.current?.click()}>
        Choose photos
      </Button>
      <FileInput inputRef={inputRef} testId="file-input-hero" />
    </div>
  );
}

function CompactTray() {
  const inputRef = useRef<HTMLInputElement>(null);
  const addFiles = useWorkspace((s) => s.addFiles);
  const { dragging, handlers } = useFileDrop(addFiles);
  return (
    <div {...handlers} data-testid="drop-zone">
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        className={clsx(
          "flex w-full items-center gap-3 rounded-[12px] px-3 py-2.5 text-left transition-[background-color,box-shadow,transform] duration-200",
          dragging
            ? "-translate-y-0.5 bg-accent-wash shadow-[inset_0_0_0_1.5px_var(--accent),0_8px_18px_-10px_rgb(37_80_224/0.5)]"
            : "bg-surface-2 shadow-[inset_0_0_0_1px_var(--rule)] hover:bg-surface hover:shadow-[var(--bevel),0_0_0_1px_rgb(21_27_43/0.1),0_6px_14px_-8px_rgb(21_27_43/0.25)] active:translate-y-px",
        )}
      >
        <span aria-hidden="true" className="key flex size-9 shrink-0 items-center justify-center rounded-[9px] text-accent">
          <ImagePlus size={17} />
        </span>
        <span className="min-w-0 flex-1 text-cap text-ink-3">
          <span className="block text-ui font-semibold text-ink">Add photos</span>
          Browse, or drop them here
        </span>
      </button>
      <FileInput inputRef={inputRef} testId="file-input" />
    </div>
  );
}

export function DropZone({ size = "compact" }: { size?: "compact" | "hero" }) {
  return size === "hero" ? <HeroTray /> : <CompactTray />;
}

export function RejectedFiles(): ReactNode {
  const rejected = useWorkspace((s) => s.rejected);
  const dismiss = useWorkspace((s) => s.dismissRejected);
  if (rejected.length === 0) return null;
  return (
    <div
      role="alert"
      className="rounded-[14px] bg-danger-wash px-4 py-3 text-ui text-danger shadow-[inset_0_0_0_1px_color-mix(in_oklab,var(--danger)_22%,transparent)]"
    >
      <div className="flex items-start justify-between gap-2">
        <p className="font-semibold">
          {rejected.length === 1 ? "1 file was not added" : `${rejected.length} files were not added`}
        </p>
        <IconButton label="Dismiss" size="sm" onClick={dismiss} className="-mt-1 -mr-1 text-danger hover:text-danger">
          <X size={16} />
        </IconButton>
      </div>
      <ul className="mt-1 flex flex-col gap-1">
        {rejected.map((file) => (
          <li key={file.name} className="text-ink-2">
            <span className="font-semibold break-all text-ink">{file.name}</span>: {file.error.title}. {file.error.action}
          </li>
        ))}
      </ul>
    </div>
  );
}
