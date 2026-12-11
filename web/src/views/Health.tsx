import { useState } from "react";
import { CheckCircle2, Stethoscope, TriangleAlert, XCircle } from "lucide-react";

import { Step } from "@/components/Step";
import { Button } from "@/components/ui/button";
import { apiCall } from "@/lib/api";
import { useAction } from "@/lib/useAction";
import { useApi } from "@/lib/useApi";
import type { Check, JobRecord, LiveState } from "@/types";

const PREFLIGHTS = [
  { label: "Arena (IK)", query: "job=monitor&mode=ik" },
  { label: "Arena (política)", query: "job=monitor&mode=policy" },
  { label: "Teleoperar", query: "job=teleop" },
  { label: "Grabar demo", query: "job=demo" },
];

/** Preflight checks, live servo readings and what happened to past jobs. */
export function Health({ state, connected }: { state: LiveState; connected: boolean }) {
  const { run, pending } = useAction();
  const [result, setResult] = useState<{ label: string; ok: boolean; checks: Check[] } | null>(null);
  const running = state.job?.status === "running";
  const { data: history } = useApi<JobRecord[]>(connected ? "/jobs/history" : null, `${state.job?.status}`);
  const health = state.health;

  return (
    <div className="grid gap-4">
      <Step number="01 · ANTES DE MOVER" title="Chequeo previo (no mueve el brazo)">
        <div className="flex flex-wrap gap-2">
          {PREFLIGHTS.map((p) => (
            <Button
              key={p.query}
              variant="outline"
              size="sm"
              disabled={!connected || running || pending}
              onClick={() =>
                void run(async () => {
                  const next = await apiCall<{ ok: boolean; checks: Check[] }>("GET", `/health/preflight?${p.query}`);
                  setResult({ label: p.label, ...next });
                })
              }
            >
              <Stethoscope className="mr-1.5 h-3.5 w-3.5" />
              {p.label}
            </Button>
          ))}
        </div>
        {result && (
          <div className="space-y-1.5">
            <p className="font-semibold">
              {result.label}: {result.ok ? "puede arrancar" : "bloqueado"}
            </p>
            <ul className="space-y-1 font-mono text-xs">
              {result.checks.map((c) => (
                <li key={c.name} className="flex items-start gap-2">
                  {c.ok ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-ok" />
                  ) : c.blocking ? (
                    <XCircle className="h-4 w-4 shrink-0 text-rose-400" />
                  ) : (
                    <TriangleAlert className="h-4 w-4 shrink-0 text-gold" />
                  )}
                  <span>{c.detail}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </Step>

      <Step number="02 · EN MOVIMIENTO" title="Monitores del brazo">
        {health?.fault ? (
          <p className="text-rose-400">
            Fallo a las {health.time}: {health.fault}
          </p>
        ) : health ? (
          <p className="font-mono text-xs">
            Servo más caliente: {health.hottest_joint} a {health.temp_c} °C · error de seguimiento{" "}
            {health.tracking_error_deg}°
          </p>
        ) : (
          <p className="text-muted-foreground">Sin lecturas todavía. Aparecen mientras la Arena mueve el brazo.</p>
        )}
      </Step>

      <Step number="03 · HISTORIAL" title="Últimas tareas">
        {!history?.length && <p className="text-muted-foreground">Aún no hay tareas terminadas.</p>}
        <ul className="space-y-1 font-mono text-xs">
          {history?.map((job) => (
            <li key={job.id} className="flex flex-wrap gap-x-3 border-b border-border/60 pb-1">
              <span className={job.status === "ok" ? "text-ok" : job.status === "failed" ? "text-rose-400" : "text-gold"}>
                {job.status}
              </span>
              <span>{job.name}</span>
              <span className="text-muted-foreground">
                {job.started} · {job.seconds}s · {job.id}
              </span>
              {job.error && <span className="w-full text-muted-foreground">{job.error}</span>}
            </li>
          ))}
        </ul>
      </Step>
    </div>
  );
}
