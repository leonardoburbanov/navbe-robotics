import { Radio, Square } from "lucide-react";

import { CoverageMap } from "@/components/CoverageMap";
import { Step } from "@/components/Step";
import { Button } from "@/components/ui/button";
import { apiCall } from "@/lib/api";
import { useAction } from "@/lib/useAction";
import { useApi } from "@/lib/useApi";
import type { LiveState, SynthSummary } from "@/types";

function Count({ label, value }: { label: string; value: number }) {
  return (
    <div className="rounded border border-border bg-secondary/50 px-2.5 py-1.5">
      <div className="font-mono text-[10px] uppercase text-muted-foreground">{label}</div>
      <div className="font-mono text-lg font-bold">{value.toLocaleString()}</div>
    </div>
  );
}

/** What is in the dataset, where the marker has been, and recording real demos. */
export function Data({ state, connected }: { state: LiveState; connected: boolean }) {
  const { run, pending } = useAction();
  const running = state.job?.status === "running";
  const demoOn = running && state.job?.name === "demo";
  const { data } = useApi<SynthSummary>(
    connected ? "/synth/summary" : null,
    `${state.job?.name}-${state.train?.result?.successes}`,
  );

  return (
    <Step
      number="DATOS"
      title="Episodios en disco (sim y reales)"
      action={
        demoOn ? (
          <Button
            variant="destructive"
            disabled={pending}
            onClick={() => void run(() => apiCall("POST", "/jobs/demo/stop"), { success: "Demo real guardada" })}
          >
            <Square className="mr-1.5 h-3.5 w-3.5" />
            Detener demo
          </Button>
        ) : (
          <Button
            variant="outline"
            disabled={!connected || running || pending}
            onClick={() =>
              void run(() => apiCall("POST", "/jobs/demo/start"), {
                success: "Grabando demo real con líder",
                description: "Mueve el líder para llevar el resaltador a la hoja y pulsa Detener demo.",
              })
            }
          >
            <Radio className="mr-1.5 h-3.5 w-3.5" />
            Grabar demo con líder
          </Button>
        )
      }
    >
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Count label="Sim útiles" value={data?.episodes ?? 0} />
        <Count label="Reales útiles" value={data?.real_episodes ?? 0} />
        <Count label="Frames sim" value={data?.frames ?? 0} />
        <Count label="Frames reales" value={data?.real_frames ?? 0} />
      </div>
      <p className="text-xs text-muted-foreground">
        Solo se entrena con episodios exitosos o aprobados a mano. Cada uno se valida antes de guardarse.
      </p>
      <div className="max-w-xl">
        <CoverageMap poses={data?.poses ?? []} />
      </div>
    </Step>
  );
}
