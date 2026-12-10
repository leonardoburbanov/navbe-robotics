import { Step } from "@/components/Step";
import { useApi } from "@/lib/useApi";
import type { Experiment } from "@/types";

const pct = (n: number) => `${Math.round(n * 100)}%`;

/** Success rate per simulation condition for every experiment run, with its 95% interval. */
export function Experiments({ connected }: { connected: boolean }) {
  const { data } = useApi<Experiment[]>(connected ? "/experiments" : null);

  return (
    <Step number="EXPERIMENTOS" title="Tasa de éxito por condición">
      <p className="text-muted-foreground">
        La barra es la tasa de éxito y la línea su intervalo de confianza del 95%. <span className="font-mono">none</span>{" "}
        es la simulación nominal; <span className="font-mono">full</span> cambia física, cámara y luz en cada episodio.
      </p>
      {data?.length === 0 && (
        <p className="font-mono text-xs text-muted-foreground">
          Aún no hay resultados. Corre: uv run python -m navbe run configs/experiments/so101_bc.yaml
        </p>
      )}
      {data?.map((run) => (
        <article key={run.id} className="space-y-2 rounded-md border border-border bg-card p-3">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h3 className="font-semibold">{run.config.name}</h3>
            <span className="font-mono text-[11px] text-muted-foreground">
              {run.created} · seed {run.config.seed} · {run.data.successful_episodes}/{run.data.attempted} demos ·{" "}
              {run.code.commit?.slice(0, 7)}
              {run.code.uncommitted_changes ? " + cambios sin commit" : ""}
            </span>
          </div>
          {Object.entries(run.evaluation).map(([level, r]) => (
            <div key={level} className="grid grid-cols-[4rem_1fr_11rem] items-center gap-3 font-mono text-xs">
              <span>{level}</span>
              <div className="relative h-3 rounded-full bg-muted">
                <div className="h-full rounded-full bg-accent/70" style={{ width: pct(r.success_rate) }} />
                <div
                  className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-foreground"
                  style={{ left: pct(r.ci95[0]), width: pct(r.ci95[1] - r.ci95[0]) }}
                />
              </div>
              <span className="text-right tabular-nums">
                {pct(r.success_rate)}{" "}
                <span className="text-muted-foreground">
                  ({pct(r.ci95[0])}–{pct(r.ci95[1])}, n={r.episodes})
                </span>
              </span>
            </div>
          ))}
        </article>
      ))}
    </Step>
  );
}
