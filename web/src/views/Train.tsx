import { useState } from "react";
import { Brain, Square } from "lucide-react";

import { LossCurve } from "@/components/LossCurve";
import { Step } from "@/components/Step";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { apiCall } from "@/lib/api";
import { useAction } from "@/lib/useAction";
import { useApi } from "@/lib/useApi";
import type { LiveState, PolicySource, SynthSummary } from "@/types";

const SOURCE_OPTIONS: { id: PolicySource; label: string }[] = [
  { id: "synth", label: "Solo Sim" },
  { id: "hybrid", label: "Híbrido (Sim + Real)" },
  { id: "real", label: "Solo Real" },
];

/** Behaviour cloning on the saved episodes. */
export function Train({ state, connected }: { state: LiveState; connected: boolean }) {
  const { run, pending } = useAction();
  const [source, setSource] = useState<PolicySource>("synth");
  const running = state.job?.status === "running";
  const training = running && state.job?.name === "policy-train";
  const { data } = useApi<SynthSummary>(connected ? "/synth/summary" : null, `${state.job?.name}`);

  const synth = data?.episodes ?? 0;
  const real = data?.real_episodes ?? 0;
  const available = source === "synth" ? synth : source === "real" ? real : synth + real;
  const live = state.policy_train;
  const saved = data?.policy;
  const history = live?.loss_history?.length ? live.loss_history : (saved?.loss_history ?? []);
  const valHistory = live?.val_loss_history?.length ? live.val_loss_history : (saved?.val_loss_history ?? []);
  const device = live?.device ?? saved?.device;

  return (
    <Step
      number="ENTRENAMIENTO"
      title="Política por imitación (PyTorch)"
      action={
        <div className="flex gap-2">
          <Button
            className="btn-navbe border-0 font-semibold"
            disabled={!connected || running || pending || available < 3}
            onClick={() =>
              void run(() => apiCall("POST", "/jobs/policy/train", { source }), {
                success: "Entrenamiento iniciado",
                description: `Entrenando con ${available} episodios (${source}).`,
              })
            }
          >
            <Brain className="mr-1.5 h-4 w-4" />
            Entrenar política
          </Button>
          {training && (
            <Button
              variant="outline"
              aria-label="detener entrenamiento"
              disabled={pending}
              onClick={() => void run(() => apiCall("POST", "/jobs/policy/train/stop"), { success: "Detenido" })}
            >
              <Square className="h-3.5 w-3.5" />
            </Button>
          )}
        </div>
      }
    >
      <div className="flex flex-wrap items-center gap-1.5">
        {SOURCE_OPTIONS.map((opt) => (
          <Button
            key={opt.id}
            size="sm"
            variant={source === opt.id ? "default" : "outline"}
            className="h-7 px-2.5 font-mono text-[11px]"
            disabled={training}
            onClick={() => setSource(opt.id)}
          >
            {opt.label}
          </Button>
        ))}
        {device && (
          <Badge variant="outline" className="font-mono text-[10px]">
            {device}
          </Badge>
        )}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-muted-foreground">
        <span>
          {available < 3
            ? `Se necesitan al menos 3 episodios para '${source}' (hay ${available}).`
            : `Época ${live?.epoch ?? saved?.epochs ?? 0}/${live?.epochs ?? saved?.epochs ?? "–"} · ${available} episodios`}
        </span>
        {saved?.trained_at && <span>Guardada: {saved.trained_at}</span>}
      </div>
      <div className="max-w-2xl">
        <LossCurve history={history} valHistory={valHistory} />
      </div>
    </Step>
  );
}
