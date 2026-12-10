import { Gamepad2, Sparkles, Square } from "lucide-react";

import { Frame } from "@/components/Frame";
import { Step } from "@/components/Step";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { apiCall } from "@/lib/api";
import { jpeg } from "@/lib/format";
import { STATUS_STYLE } from "@/lib/status";
import { useAction } from "@/lib/useAction";
import type { LiveState } from "@/types";

/** Run the trained policy closed-loop in MuJoCo before letting it near the arm. */
export function EvalSim({
  state,
  connected,
  hasPolicy,
  onPromoteToArena,
}: {
  state: LiveState;
  connected: boolean;
  hasPolicy: boolean;
  onPromoteToArena: () => void;
}) {
  const { run, pending } = useAction();
  const running = state.job?.status === "running";
  const evaluating = running && state.job?.name === "policy-eval";
  const result = state.policy_eval;

  return (
    <Step
      number="EVALUACIÓN · SIM"
      title="La política controla el brazo en MuJoCo"
      action={
        <div className="flex flex-wrap gap-2">
          <Button
            className="btn-navbe border-0 font-semibold"
            disabled={!connected || running || pending || !hasPolicy}
            onClick={() =>
              void run(() => apiCall("POST", "/jobs/policy/eval"), {
                success: "Evaluando política entrenada",
                description: "La red neuronal controla el brazo en MuJoCo sin planificador IK.",
              })
            }
          >
            <Sparkles className="mr-1.5 h-4 w-4" />
            Probar en sim
          </Button>
          {evaluating && (
            <Button
              variant="outline"
              aria-label="detener evaluación"
              disabled={pending}
              onClick={() => void run(() => apiCall("POST", "/jobs/policy/eval/stop"), { success: "Detenido" })}
            >
              <Square className="h-3.5 w-3.5" />
            </Button>
          )}
          <Button variant="outline" disabled={!hasPolicy} onClick={onPromoteToArena}>
            <Gamepad2 className="mr-1.5 h-4 w-4" />
            Probar en Arena real
          </Button>
        </div>
      }
    >
      {!hasPolicy && <p className="font-mono text-xs text-muted-foreground">Primero entrena una política.</p>}
      {result && (
        <Badge
          variant="outline"
          className={`font-mono text-[10px] uppercase ${STATUS_STYLE[result.status === "running" ? "corriendo" : result.status]}`}
        >
          {result.status === "running"
            ? `paso ${result.step}/${result.n_steps}`
            : `${result.status === "ok" ? "DENTRO" : "FUERA"} · +${result.lift_cm} cm`}
        </Badge>
      )}
      <div className="max-w-2xl">
        <Frame
          src={jpeg(result?.jpeg)}
          alt="Evaluación en vivo de la política entrenada"
          fallback={
            <div className="flex h-full items-center justify-center px-4 text-center font-mono text-xs text-muted-foreground">
              Una prueba suelta. La tasa de éxito sobre muchos episodios está en Experimentos.
            </div>
          }
        />
      </div>
    </Step>
  );
}
