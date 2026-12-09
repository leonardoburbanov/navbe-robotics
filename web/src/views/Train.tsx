import { useCallback, useEffect, useState } from "react";
import { Brain, Play, Sparkles, Square } from "lucide-react";

import { Frame } from "@/components/Frame";
import { Step } from "@/components/Step";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { apiCall } from "@/lib/api";
import { useAction } from "@/lib/useAction";
import type { LiveState, SynthSummary, TrainEnv } from "@/types";

const EMPTY_ENVS: TrainEnv[] = [1, 2, 3, 4].map((id) => ({
  id,
  status: "planeando",
  detail: "en espera",
  jpeg: "",
}));

const STATUS_STYLE: Record<TrainEnv["status"], string> = {
  planeando: "border-border bg-secondary text-muted-foreground",
  corriendo: "border-cyan/40 bg-cyan/15 text-cyan",
  ok: "border-emerald-500/40 bg-emerald-500/15 text-emerald-400",
  fallo: "border-rose-500/40 bg-rose-500/15 text-rose-400",
};

/** Compact XY coverage SVG showing the white paper and all saved synthetic marker poses. */
function CoverageMap({ poses }: { poses: { x: number; y: number }[] }) {
  // Table bounds in robot meters: x in [0.05, 0.42], y in [-0.24, 0.24].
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
        {poses.length} poses sintéticas guardadas en data/synth/
      </text>
    </svg>
  );
}

/** Compact live MSE loss curve SVG for the PyTorch Behavior Cloning policy. */
function LossCurve({ history }: { history: number[] }) {
  if (history.length < 2) {
    return (
      <div className="flex h-24 items-center justify-center rounded border border-border bg-secondary/30 font-mono text-[11px] text-muted-foreground">
        Sin historial de entrenamiento todavía
      </div>
    );
  }
  const maxL = Math.max(...history, 1e-4);
  const minL = Math.min(...history);
  const span = Math.max(maxL - minL, 1e-5);
  const pts = history
    .map((v, i) => {
      const x = 10 + (i / (history.length - 1)) * 280;
      const y = 76 - ((v - minL) / span) * 62;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  return (
    <svg viewBox="0 0 300 90" className="w-full rounded border border-border bg-secondary/30" aria-label="curva de loss">
      <polyline points={pts} fill="none" stroke="var(--cyan, #22d3ee)" strokeWidth="2" />
      <text x="10" y="12" className="fill-muted-foreground font-mono text-[8px]">
        MSE max {maxL.toFixed(4)}
      </text>
      <text x="200" y="86" className="fill-muted-foreground font-mono text-[8px]">
        final {history[history.length - 1].toFixed(4)}
      </text>
    </svg>
  );
}

/** Parallel MuJoCo synthetic data generator (2x2), disk dataset summary, PyTorch BC training and live eval. */
export function Train({ state, connected }: { state: LiveState; connected: boolean }) {
  const { run, pending } = useAction();
  const [summary, setSummary] = useState<SynthSummary | null>(null);

  const running = state.job?.status === "running";
  const jobName = state.job?.name;
  const trainOn = running && jobName === "train";
  const policyTrainOn = running && jobName === "policy-train";
  const policyEvalOn = running && jobName === "policy-eval";

  const refreshSummary = useCallback(() => {
    apiCall<SynthSummary>("GET", "/synth/summary")
      .then(setSummary)
      .catch(() => {});
  }, []);

  const liveSuccesses = state.train?.result?.successes ?? 0;
  const policyTrainStatus = state.policy_train?.status;

  useEffect(() => {
    if (connected) refreshSummary();
  }, [connected, liveSuccesses, policyTrainStatus, refreshSummary]);

  const envs = state.train?.envs?.length ? state.train.envs : EMPTY_ENVS;
  const result = state.train?.result ?? {
    attempts: 0,
    successes: 0,
    failures: 0,
    last_ok_jpeg: "",
    last_ok_label: "",
  };
  const rate = result.attempts > 0 ? Math.round((result.successes / result.attempts) * 100) : 0;

  const diskEpisodes = summary?.episodes ?? 0;
  const diskFrames = summary?.frames ?? 0;
  const poses = summary?.poses ?? [];

  const lossHistory = state.policy_train?.loss_history?.length
    ? state.policy_train.loss_history
    : (summary?.policy?.loss_history ?? []);
  const device = state.policy_train?.device ?? summary?.policy?.device ?? "";
  const epochNow = state.policy_train?.epoch ?? summary?.policy?.epochs ?? 0;
  const epochTotal = state.policy_train?.epochs ?? summary?.policy?.epochs ?? 120;
  const hasPolicy = Boolean(summary?.policy || state.policy_train?.status === "done");
  const evalState = state.policy_eval;

  return (
    <div className="grid gap-4">
      <Step
        number="ENTRENAR · DATOS SINTÉTICOS + POLÍTICA"
        title="Generación 4× MuJoCo y aprendizaje"
        action={
          <div className="flex flex-wrap gap-2">
            <Button
              className="btn-navbe border-0 font-semibold"
              disabled={!connected || running || pending}
              onClick={() =>
                void run(() => apiCall("POST", "/jobs/train"), {
                  success: "Generación sintética iniciada",
                  description: "Cuatro gemelos de MuJoCo grabando episodios válidos en data/synth/.",
                })
              }
            >
              <Play className="mr-1.5 h-4 w-4" />
              Generar datos
            </Button>
            <Button
              variant="outline"
              disabled={!trainOn || pending}
              onClick={() =>
                void run(() => apiCall("POST", "/jobs/train/stop"), {
                  success: "Generación detenida",
                })
              }
            >
              <Square className="mr-1.5 h-4 w-4" />
              Detener
            </Button>
          </div>
        }
      >
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="space-y-3">
            <div className="flex items-center justify-between font-mono text-xs text-muted-foreground">
              <span>1. Simulación en paralelo (física mj_step)</span>
              <span>
                Sesión: {result.successes}/{result.attempts} ({rate}%)
              </span>
            </div>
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
                    src={env.jpeg ? `data:image/jpeg;base64,${env.jpeg}` : null}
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
          </div>

          <div className="flex flex-col gap-3">
            {/* Block 1: Synthetic Dataset on Disk */}
            <div className="space-y-2.5 rounded-md border border-border bg-card p-3">
              <div className="flex items-center justify-between">
                <h3 className="font-mono text-xs font-semibold uppercase tracking-wide text-soft">
                  1 · Dataset sintético en disco
                </h3>
                <span className="font-mono text-[11px] text-muted-foreground">data/synth/</span>
              </div>
              <div className="grid grid-cols-3 gap-2">
                <div className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1.5">
                  <div className="font-mono text-[10px] uppercase text-emerald-400">Episodios</div>
                  <div className="font-mono text-lg font-bold text-emerald-400">{diskEpisodes}</div>
                </div>
                <div className="rounded border border-border bg-secondary/50 px-2.5 py-1.5">
                  <div className="font-mono text-[10px] uppercase text-muted-foreground">Frames</div>
                  <div className="font-mono text-lg font-bold">{diskFrames.toLocaleString()}</div>
                </div>
                <div className="rounded border border-border bg-secondary/50 px-2.5 py-1.5">
                  <div className="font-mono text-[10px] uppercase text-muted-foreground">Tasa sesión</div>
                  <div className="font-mono text-lg font-bold">{rate}%</div>
                </div>
              </div>
              <CoverageMap poses={poses} />
            </div>

            {/* Block 2: PyTorch BC Policy Training */}
            <div className="space-y-2.5 rounded-md border border-border bg-card p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <h3 className="font-mono text-xs font-semibold uppercase tracking-wide text-soft">
                    2 · Entrenar política (PyTorch BC)
                  </h3>
                  {device && (
                    <Badge variant="outline" className="font-mono text-[10px]">
                      {device}
                    </Badge>
                  )}
                </div>
                <div className="flex gap-2">
                  <Button
                    size="sm"
                    className="btn-navbe border-0 font-semibold"
                    disabled={!connected || running || pending || diskEpisodes < 3}
                    onClick={() =>
                      void run(() => apiCall("POST", "/jobs/policy/train"), {
                        success: "Entrenamiento PyTorch iniciado",
                        description: `Entrenando MLP sobre ${diskEpisodes} episodios sintéticos.`,
                      })
                    }
                  >
                    <Brain className="mr-1.5 h-3.5 w-3.5" />
                    Entrenar política
                  </Button>
                  {policyTrainOn && (
                    <Button
                      size="sm"
                      variant="outline"
                      disabled={pending}
                      onClick={() => void run(() => apiCall("POST", "/jobs/policy/train/stop"), { success: "Detenido" })}
                    >
                      <Square className="h-3.5 w-3.5" />
                    </Button>
                  )}
                </div>
              </div>
              <div className="flex items-center justify-between font-mono text-[11px] text-muted-foreground">
                <span>
                  {diskEpisodes < 3
                    ? `Genera al menos 3 episodios para entrenar (llevas ${diskEpisodes}).`
                    : `Época ${epochNow}/${epochTotal}`}
                </span>
                {summary?.policy?.trained_at && <span>Guardada: {summary.policy.trained_at}</span>}
              </div>
              <LossCurve history={lossHistory} />
            </div>

            {/* Block 3: Live Closed-Loop Policy Evaluation */}
            <div className="space-y-2.5 rounded-md border border-border bg-card p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <h3 className="font-mono text-xs font-semibold uppercase tracking-wide text-soft">
                    3 · Lo que aprendió (sin IK)
                  </h3>
                  {evalState && (
                    <Badge
                      variant="outline"
                      className={`font-mono text-[10px] uppercase ${
                        evalState.status === "ok"
                          ? STATUS_STYLE.ok
                          : evalState.status === "fallo"
                            ? STATUS_STYLE.fallo
                            : STATUS_STYLE.corriendo
                      }`}
                    >
                      {evalState.status === "ok"
                        ? `DENTRO · +${evalState.lift_cm} cm`
                        : evalState.status === "fallo"
                          ? `FUERA · +${evalState.lift_cm} cm`
                          : `paso ${evalState.step}/${evalState.n_steps}`}
                    </Badge>
                  )}
                </div>
                <div className="flex gap-2">
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={!connected || running || pending || !hasPolicy}
                    onClick={() =>
                      void run(() => apiCall("POST", "/jobs/policy/eval"), {
                        success: "Evaluando política entrenada",
                        description: "La red neuronal controla el brazo en MuJoCo sin planificador IK.",
                      })
                    }
                  >
                    <Sparkles className="mr-1.5 h-3.5 w-3.5" />
                    Probar política
                  </Button>
                  {policyEvalOn && (
                    <Button
                      size="sm"
                      variant="outline"
                      disabled={pending}
                      onClick={() => void run(() => apiCall("POST", "/jobs/policy/eval/stop"), { success: "Detenido" })}
                    >
                      <Square className="h-3.5 w-3.5" />
                    </Button>
                  )}
                </div>
              </div>
              <Frame
                src={evalState?.jpeg ? `data:image/jpeg;base64,${evalState.jpeg}` : null}
                alt="Evaluación en vivo de la política entrenada"
                fallback={
                  <div className="flex h-full items-center justify-center px-4 text-center font-mono text-xs text-muted-foreground">
                    Entrena la política y pulsa «Probar política» para ver a la red neuronal controlar el brazo en vivo.
                  </div>
                }
              />
            </div>
          </div>
        </div>
      </Step>
    </div>
  );
}
