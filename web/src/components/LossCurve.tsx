/** Compact live train + validation MSE loss curve SVG for the PyTorch Behavior Cloning policy. */
export function LossCurve({ history, valHistory }: { history: number[]; valHistory: number[] }) {
  if (history.length < 2) {
    return (
      <div className="flex h-24 items-center justify-center rounded border border-border bg-secondary/30 font-mono text-[11px] text-muted-foreground">
        Sin historial de entrenamiento todavía
      </div>
    );
  }
  const all = valHistory.length >= 2 ? [...history, ...valHistory] : history;
  const maxL = Math.max(...all, 1e-4);
  const minL = Math.min(...all);
  const span = Math.max(maxL - minL, 1e-5);
  const toPts = (arr: number[]) =>
    arr
      .map((v, i) => {
        const x = 10 + (i / Math.max(1, arr.length - 1)) * 280;
        const y = 76 - ((v - minL) / span) * 60;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

  return (
    <svg viewBox="0 0 300 94" className="w-full rounded border border-border bg-secondary/30" aria-label="curva de loss">
      <polyline points={toPts(history)} fill="none" stroke="var(--cyan, #22d3ee)" strokeWidth="2" />
      {valHistory.length >= 2 && (
        <polyline
          points={toPts(valHistory)}
          fill="none"
          stroke="var(--gold, #f59e0b)"
          strokeWidth="1.75"
          strokeDasharray="4 2"
        />
      )}
      <text x="10" y="12" className="fill-muted-foreground font-mono text-[8px]">
        train {history[history.length - 1].toFixed(4)}
      </text>
      {valHistory.length >= 2 && (
        <text x="115" y="12" className="fill-amber-400 font-mono text-[8px]">
          val {valHistory[valHistory.length - 1].toFixed(4)}
        </text>
      )}
      <text x="235" y="12" className="fill-muted-foreground font-mono text-[8px]">
        max {maxL.toFixed(3)}
      </text>
    </svg>
  );
}
