import { Play, Square } from "lucide-react";

import { Frame } from "@/components/Frame";
import { Step } from "@/components/Step";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { apiCall } from "@/lib/api";
import { jpeg } from "@/lib/format";
import { STATUS_STYLE } from "@/lib/status";
import { useAction } from "@/lib/useAction";
import type { LiveState, TrainEnv } from "@/types";

const EMPTY_ENVS: TrainEnv[] = [1, 2, 3, 4].map((id) => ({ id, status: "planeando", detail: "en espera", jpeg: "" }));

/** Four MuJoCo twins generating synthetic episodes in parallel. */
export function Sim({ state, connected }: { state: LiveState; connected: boolean }) {
  const { run, pending } = useAction();
  const running = state.job?.status === "running";
  const generating = running && state.job?.name === "train";
  const envs = state.train?.envs?.length ? state.train.envs : EMPTY_ENVS;
  const attempts = state.train?.result?.attempts ?? 0;
  const successes = state.train?.result?.successes ?? 0;
  const rate = attempts > 0 ? Math.round((successes / attempts) * 100) : 0;

  return (
    <Step
      number="SIM · DATOS SINTÉTICOS"
      title="Generación 4× en MuJoCo"
      action={
        <div className="flex flex-wrap gap-2">
          <Button
            className="btn-navbe border-0 font-semibold"
            disabled={!connected || running || pending}
            onClick={() =>
              void run(() => apiCall("POST", "/jobs/train"), {
                success: "Generación sintética iniciada",
                description: "Cuatro gemelos de MuJoCo grabando episodios.",
              })
            }
          >
            <Play className="mr-1.5 h-4 w-4" />
            Generar datos
          </Button>
          <Button
            variant="outline"
            disabled={!generating || pending}
            onClick={() => void run(() => apiCall("POST", "/jobs/train/stop"), { success: "Generación detenida" })}
          >
            <Square className="mr-1.5 h-4 w-4" />
            Detener
          </Button>
        </div>
      }
    >
      <p className="font-mono text-xs text-muted-foreground">
        Sesión: {successes}/{attempts} exitosos ({rate}%)
      </p>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {envs.map((env) => (
          <div key={env.id} className="space-y-1.5 rounded-md border border-border bg-card p-2.5">
            <div className="flex items-center justify-between gap-2">
              <span className="font-mono text-xs font-semibold">Sim #{env.id}</span>
              <Badge variant="outline" className={`font-mono text-[10px] uppercase ${STATUS_STYLE[env.status]}`}>
                {env.status}
              </Badge>
            </div>
            <Frame
              src={jpeg(env.jpeg)}
              alt={`Simulación MuJoCo ${env.id}`}
              fallback={
                <div className="flex h-full items-center justify-center font-mono text-xs text-muted-foreground">
                  Pulsa Generar datos
                </div>
              }
            />
            <p className="truncate font-mono text-[11px] text-muted-foreground">{env.detail}</p>
          </div>
        ))}
      </div>
    </Step>
  );
}
