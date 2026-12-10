import { useState } from "react";
import { AlertTriangle, Brain, CheckCircle2, Layers, Play, Square } from "lucide-react";

import skeletonSim from "@/assets/skeleton-sim.jpg";
import { EaseCurve } from "@/components/EaseCurve";
import { FlowRail, type FlowItem } from "@/components/FlowRail";
import { Frame } from "@/components/Frame";
import { Joints } from "@/components/Joints";
import { Blueprint, MapSvg } from "@/components/Map";
import { STAGE_ORDER, StageMath } from "@/components/StageMath";
import { Step } from "@/components/Step";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { apiCall } from "@/lib/api";
import { useAction } from "@/lib/useAction";
import type { ArenaMode, LiveState, SetupStatus, View } from "@/types";

const REST_SAMPLE: Record<string, number> = {
  "shoulder_pan.pos": 1.5,
  "shoulder_lift.pos": -104,
  "elbow_flex.pos": 96.8,
  "wrist_flex.pos": 73.1,
  "wrist_roll.pos": 0.4,
  "gripper.pos": 42.8,
};

/** Autonomous play arena: live camera, MuJoCo twin, table radar, stage math, joints and S-curve. */
export function Monitor({
  state,
  connected,
  status,
  mode,
  onModeChange,
  onNavigate,
}: {
  state: LiveState;
  connected: boolean;
  status: SetupStatus | null;
  mode: ArenaMode;
  onModeChange: (mode: ArenaMode) => void;
  onNavigate: (view: View) => void;
}) {
  const { run, pending } = useAction();
  const [approvedOverride, setApprovedOverride] = useState<Record<string, boolean>>({});
  const active = state.stage ?? "idle";
  const running = state.job?.status === "running";
  const monitorOn = running && state.job?.name === "monitor";
  const busyWithOther = running && !monitorOn;
  const hasPolicy = Boolean(status?.policy || state.policy_train?.status === "done");
  const effectiveMode: ArenaMode = mode === "policy" && !hasPolicy ? "ik" : mode;
  const needsSetup = status !== null && (!status.openrouter || !status.calib || !status.profile);
  const simMisaligned = status?.sim_aligned && !status.sim_aligned.ok;
  const lastTrial = state.last_trial;
  const trialApproved = lastTrial ? (approvedOverride[lastTrial.id] ?? lastTrial.approved) : false;

  const flowSteps: FlowItem[] = [
    {
      id: "align",
      label: "Alinear",
      hint: "MuJoCo debe coincidir con el brazo real",
      done: status?.sim_aligned?.ok === true,
      onOpen: () => onNavigate("calibrate"),
    },
    {
      id: "train",
      label: "Política",
      hint: "entrena una política en Entrenar",
      done: hasPolicy,
      onOpen: () => onNavigate("train"),
    },
    {
      id: "run",
      label: "Arena",
      hint: "elige IK clásico o Política y pulsa Iniciar",
      done: Boolean(lastTrial),
    },
    {
      id: "review",
      label: "Revisar",
      hint: "marca el ensayo para reentrenar y vuelve a Entrenar",
      done: Boolean(lastTrial && trialApproved),
      onOpen: lastTrial ? () => onNavigate("train") : undefined,
    },
  ];

  return (
    <div className="grid gap-4">
      <FlowRail steps={flowSteps} />

      {needsSetup && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-gold/40 bg-gold/10 px-4 py-3 text-sm">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-gold" />
            <span>Aún faltan pasos de calibración antes de correr el modo autónomo.</span>
          </div>
          <Button variant="outline" size="sm" onClick={() => onNavigate("journey")}>
            Ver Misiones
          </Button>
        </div>
      )}

      {simMisaligned && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-rose-400" />
            <span>MuJoCo desalineado con la calibración actual ({status.sim_aligned?.issues[0]}).</span>
          </div>
          <Button variant="outline" size="sm" onClick={() => onNavigate("calibrate")}>
            Recalibrar en Taller
          </Button>
        </div>
      )}

      <Step
        number="ARENA · CICLO AUTÓNOMO"
        title="Control de misión"
        action={
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex rounded-md border border-border bg-secondary p-0.5">
              <Button
                size="sm"
                variant={effectiveMode === "ik" ? "default" : "ghost"}
                className="h-7 px-2.5 font-mono text-xs"
                disabled={monitorOn}
                onClick={() => onModeChange("ik")}
              >
                IK clásico
              </Button>
              <Button
                size="sm"
                variant={effectiveMode === "policy" ? "default" : "ghost"}
                className="h-7 px-2.5 font-mono text-xs"
                disabled={monitorOn || !hasPolicy}
                title={hasPolicy ? "Ejecutar política neuronal entrenada" : "Entrena una política en Entrenar primero"}
                onClick={() => onModeChange("policy")}
              >
                <Brain className="mr-1 h-3.5 w-3.5" />
                Política
              </Button>
            </div>
            <Button
              className="btn-navbe border-0 font-semibold"
              disabled={!connected || running || pending}
              onClick={() =>
                void run(() => apiCall("POST", "/monitor/start", { mode: effectiveMode }), {
                  success:
                    effectiveMode === "policy" ? "Arena iniciada (Política entrenada)" : "Arena iniciada (IK clásico)",
                  description: "El brazo vigila la mesa y recoge el resaltador si sale de la hoja.",
                })
              }
            >
              <Play className="mr-1.5 h-4 w-4" />
              Iniciar
            </Button>
            <Button
              variant="outline"
              disabled={!monitorOn || pending}
              onClick={() =>
                void run(() => apiCall("POST", "/monitor/stop"), {
                  success: "Deteniendo monitoreo",
                  description: "El ciclo cerrará al terminar el paso en curso.",
                })
              }
            >
              <Square className="mr-1.5 h-3.5 w-3.5" />
              Detener
            </Button>
          </div>
        }
      >
        {!hasPolicy && (
          <p className="font-mono text-xs text-muted-foreground">
            Modo Política bloqueado: primero entrena una política en <strong className="text-foreground">Entrenar</strong>{" "}
            (paso 3 del flujo).
          </p>
        )}

        <div className="flex flex-wrap items-center gap-2">
          <Badge variant={monitorOn ? "default" : "outline"} className="font-mono">
            {monitorOn ? "VIGILANDO" : "EN ESPERA"}
          </Badge>
          <Badge variant="outline" className="font-mono uppercase">
            {effectiveMode === "policy" ? "política BC" : "planificador IK"}
          </Badge>
          {busyWithOther && <Badge variant="secondary">ocupado: {state.job?.name}</Badge>}
          <span className="text-muted-foreground">{state.message ?? "Listo para iniciar la ronda."}</span>
        </div>

        {lastTrial && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border bg-secondary/40 px-3 py-2 font-mono text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <Badge
                variant="outline"
                className={
                  lastTrial.covered
                    ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-400"
                    : "border-rose-500/40 bg-rose-500/15 text-rose-400"
                }
              >
                {lastTrial.covered ? "DENTRO" : "FUERA"}
              </Badge>
              <span>
                Ensayo {lastTrial.id} ({lastTrial.mode})
              </span>
            </div>
            <div className="flex flex-wrap gap-2">
              <Button
                size="sm"
                variant={trialApproved ? "secondary" : "outline"}
                className="h-7 px-2.5 font-mono text-[11px]"
                disabled={pending}
                onClick={() =>
                  void run(
                    async () => {
                      const next = !trialApproved;
                      await apiCall("POST", `/trials/${lastTrial.id}/label`, { approved: next });
                      setApprovedOverride((prev) => ({ ...prev, [lastTrial.id]: next }));
                    },
                    {
                      success: trialApproved ? "Excluido de reentrenamiento" : "Guardado para reentrenar",
                    },
                  )
                }
              >
                <CheckCircle2 className="mr-1 h-3.5 w-3.5" />
                {trialApproved ? "Incluido en dataset real" : "Guardar para reentrenar"}
              </Button>
              <Button size="sm" variant="outline" className="h-7 px-2.5 font-mono text-[11px]" onClick={() => onNavigate("train")}>
                <Layers className="mr-1 h-3.5 w-3.5" />
                Reentrenar
              </Button>
            </div>
          </div>
        )}

        {/* 7-Stage Pipeline HUD */}
        <ol className="grid grid-cols-2 gap-1.5 pt-1 sm:grid-cols-4 lg:grid-cols-7">
          {(state.stages ?? STAGE_ORDER.map((s) => s.id)).map((id, i) => {
            const label = STAGE_ORDER.find((s) => s.id === id)?.label ?? id;
            const isActive = id === active;
            return (
              <li
                key={id}
                className={`rounded-sm border px-2.5 py-1.5 font-mono text-xs transition-colors ${
                  isActive
                    ? "border-accent bg-accent/10 font-medium text-accent"
                    : "border-border bg-background/60 text-muted-foreground"
                }`}
              >
                <span className="opacity-70">{String(i + 1).padStart(2, "0")}</span> {label}
              </li>
            );
          })}
        </ol>
      </Step>

      <div className="grid gap-4 md:grid-cols-2">
        <Step number="01 · CÁMARA" title="Vista real · 640×480">
          <Frame
            src={state.photo_jpeg ? `data:image/jpeg;base64,${state.photo_jpeg}` : null}
            alt="foto anotada"
            fallback={
              <div className="p-4">
                <Blueprint />
              </div>
            }
          />
        </Step>
        <Step number="02 · GEMELO" title="Simulación MuJoCo · 640×480">
          <Frame
            src={state.sim_jpeg ? `data:image/jpeg;base64,${state.sim_jpeg}` : null}
            alt="render del gemelo"
            fallback={<img src={skeletonSim} alt="muestra del gemelo MuJoCo" className="h-full w-full object-cover" />}
          />
        </Step>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <Step number="03 · RADAR" title="Mapa de la mesa">
          <MapSvg state={state} />
        </Step>
        <Step number="04 · MATEMÁTICA" title="Fórmula de la etapa activa">
          <StageMath state={state} />
        </Step>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <Step number="05 · TELEMETRÍA" title="Articulaciones y ángulos">
          <Joints joints={state.joints ?? REST_SAMPLE} sample={!state.joints} />
        </Step>
        <Step number="06 · PERFIL" title="Curva S de suavizado">
          <EaseCurve s={state.s ?? 0} />
        </Step>
      </div>
    </div>
  );
}
