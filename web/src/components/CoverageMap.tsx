/** Compact XY coverage SVG showing the white paper and all saved synthetic marker poses. */
export function CoverageMap({ poses }: { poses: { x: number; y: number }[] }) {
  const toSvg = (x: number, y: number) => ({
    sx: 12 + ((x - 0.05) / 0.37) * 276,
    sy: 70 - (y / 0.24) * 58,
  });
  const pMin = toSvg(0.28 - 0.105, 0.075);
  const pMax = toSvg(0.28 + 0.105, -0.075);

  return (
    <svg viewBox="0 0 300 140" className="w-full rounded border border-border bg-secondary/40" aria-label="cobertura XY">
      <rect
        x={pMin.sx}
        y={pMin.sy}
        width={pMax.sx - pMin.sx}
        height={pMax.sy - pMin.sy}
        fill="rgba(255,255,255,0.12)"
        stroke="rgba(255,255,255,0.45)"
        strokeWidth="1"
        rx="2"
      />
      <text x={pMin.sx + 4} y={pMin.sy + 11} className="fill-muted-foreground font-mono text-[8px]">
        hoja blanca
      </text>
      {poses.map((p, idx) => {
        const { sx, sy } = toSvg(p.x, p.y);
        return <circle key={idx} cx={sx} cy={sy} r="3" fill="var(--cyan, #22d3ee)" fillOpacity="0.85" />;
      })}
      <text x="8" y="133" className="fill-muted-foreground font-mono text-[8px]">
        {poses.length} poses sintéticas guardadas
      </text>
    </svg>
  );
}
