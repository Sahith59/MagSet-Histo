interface ArchitectureDiagramProps {
  encoders: string[];
}

function Node({
  x,
  y,
  w,
  h,
  title,
  lines,
  tone = "neutral",
}: {
  x: number;
  y: number;
  w: number;
  h: number;
  title: string;
  lines: string[];
  tone?: "neutral" | "benign" | "malignant";
}) {
  const fill = tone === "benign" ? "var(--benign-wash)" : tone === "malignant" ? "var(--malignant-wash)" : "var(--surface)";
  const stroke = tone === "benign" ? "var(--benign)" : tone === "malignant" ? "var(--malignant)" : "var(--rule-strong)";
  const base = tone === "benign" ? "var(--benign)" : tone === "malignant" ? "var(--malignant)" : "var(--rule-strong)";
  const top = y + h / 2 - (lines.length * 15) / 2;
  return (
    <g>
      <rect x={x} y={y + 6} width={w} height={h} rx={10} fill={base} opacity={0.55} filter="url(#block-shadow)" />
      <rect x={x} y={y} width={w} height={h} rx={10} fill={fill} stroke={stroke} strokeOpacity={0.55} strokeWidth={1} />
      <rect x={x + 1} y={y + 1} width={w - 2} height={h / 2} rx={9} fill="#ffffff" opacity={tone === "neutral" ? 0.6 : 0.35} />
      <text x={x + 12} y={top + 4} fontSize={14} fontWeight={700} fill="var(--ink)">
        {title}
      </text>
      {lines.map((line, i) => (
        <text key={line} x={x + 12} y={top + 21 + i * 15} fontSize={12} fill="var(--ink-2)">
          {line}
        </text>
      ))}
    </g>
  );
}

/** The two-step flow drawn from the card's encoder list. */
export function ArchitectureDiagram({ encoders }: ArchitectureDiagramProps) {
  const list = encoders.length > 0 ? encoders : ["Encoder"];
  const boxHeight = list.length > 1 ? 46 : 60;
  const gap = 12;
  const stackHeight = list.length * boxHeight + (list.length - 1) * gap;
  const stackTop = 115 - stackHeight / 2;

  return (
    <figure className="overflow-x-auto">
      <svg
        viewBox="0 0 940 240"
        role="img"
        aria-label={`Photo goes to ${list.join(" and ")}, then step 1 decides benign or malignant. Benign stops. Malignant goes to step 2, which picks ductal, lobular, mucinous or papillary as the answer.`}
        className="h-auto w-full min-w-[640px] font-sans"
      >
        <defs>
          <filter id="block-shadow" x="-20%" y="-20%" width="140%" height="160%">
            <feDropShadow dx="0" dy="6" stdDeviation="6" floodColor="#151b2b" floodOpacity="0.18" />
          </filter>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--ink-2)" />
          </marker>
        </defs>
        <g fill="none" stroke="var(--ink-3)" strokeWidth={1.5} strokeLinecap="round" markerEnd="url(#arrow)">
          <path d="M112,115 L146,115" />
          {list.map((_, i) => {
            const cy = stackTop + i * (boxHeight + gap) + boxHeight / 2;
            return <path key={i} d={`M306,${cy} C322,${cy} 322,115 340,115`} />;
          })}
          <path d="M504,98 C556,98 556,55 600,55" />
          <path d="M504,132 C556,132 556,185 600,185" />
          <path d="M756,55 L796,55" />
        </g>
        <text x={512} y={46} fontSize={12} fontWeight={700} fill="var(--malignant)">
          malignant
        </text>
        <text x={512} y={204} fontSize={12} fontWeight={700} fill="var(--benign)">
          benign
        </text>
        <Node x={4} y={85} w={106} h={60} title="Photo" lines={["one field, RGB"]} />
        {list.map((encoder, i) => (
          <Node
            key={encoder}
            x={150}
            y={stackTop + i * (boxHeight + gap)}
            w={154}
            h={boxHeight}
            title={encoder}
            lines={["frozen encoder"]}
          />
        ))}
        <Node x={340} y={78} w={162} h={74} title="Step 1" lines={["P(malignant)", "at or above threshold?"]} />
        <Node x={600} y={18} w={154} h={74} title="Step 2" lines={["ductal, lobular,", "mucinous, papillary"]} />
        <Node x={600} y={158} w={154} h={54} title="Benign" lines={["answer; step 2 skipped"]} tone="benign" />
        <Node x={800} y={25} w={136} h={60} title="Answer" lines={["largest subtype share"]} tone="malignant" />
      </svg>
    </figure>
  );
}
