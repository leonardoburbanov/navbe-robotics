import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, Brain, CheckCircle2, Gamepad2, Play, Radio, Sparkles, Square } from "lucide-react";

import { FlowRail, type FlowItem } from "@/components/FlowRail";
import { Frame } from "@/components/Frame";
import { Step } from "@/components/Step";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { apiCall } from "@/lib/api";
import { useAction } from "@/lib/useAction";
import type { LiveState, PolicySource, SetupStatus, SynthSummary, TrainEnv, View } from "@/types";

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

const SOURCE_OPTIONS: { id: PolicySource; label: string }[] = [
  { id: "synth", label: "Solo Sim" },
  { id: "hybrid", label: "Híbrido (Sim + Real)" },
  { id: "real", label: "Solo Real" },
];

/** Compact XY coverage SVG showing the white paper and all saved synthetic marker poses. */
function CoverageMap({ poses }: { poses: { x: number; y: number }[] }) {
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

/** Compact live train + validation MSE loss curve SVG for the PyTorch Behavior Cloning policy. */
function LossCurve({ history, valHistory }: { history: number[]; valHistory: number[] }) {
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

/** Parallel MuJoCo synthetic data generator (2x2), real demos, PyTorch BC training and Arena handoff. */
export function Train({
  state,
  connected,
  status,
  onNavigate,
  onPromoteToArena,
}: {
  state: LiveState;
  connected: boolean;
  status: SetupStatus | null;
  onNavigate: (view: View) => void;
  onPromoteToArena: () => void;
}) {
  const { run, pending } = useAction();
  const [summary, setSummary] = useState<SynthSummary | null>(null);
  const [source, setSource] = useState<PolicySource>("synth");

  const running = state.job?.status === "running";
  const jobName = state.job?.name;
  const trainOn = running && jobName === "train";
  const demoOn = running && jobName === "demo";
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
  }, [connected, liveSuccesses, policyTrainStatus, jobName, refreshSummary]);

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
  const realEpisodes = summary?.real_episodes ?? 0;
  const realFrames = summary?.real_frames ?? 0;
  const poses = summary?.poses ?? [];

  const availableForSource =
    source === "synth" ? diskEpisodes : source === "real" ? realEpisodes : diskEpisodes + realEpisodes;

  const lossHistory = state.policy_train?.loss_history?.length
    ? state.policy_train.loss_history
    : (summary?.policy?.loss_history ?? []);
  const valLossHistory = state.policy_train?.val_loss_history?.length
    ? state.policy_train.val_loss_history
    : (summary?.policy?.val_loss_history ?? []);
  const device = state.policy_train?.device ?? summary?.policy?.device ?? "";
  const epochNow = state.policy_train?.epoch ?? summary?.policy?.epochs ?? 0;
  const epochTotal = state.policy_train?.epochs ?? summary?.policy?.epochs ?? 120;
  const hasPolicy = Boolean(summary?.policy || state.policy_train?.status === "done");
  const evalState = state.policy_eval;
  const simAligned = status?.sim_aligned;
  const realInPolicy = summary?.policy?.real_episodes ?? 0;

  const flowSteps: FlowItem[] = [
    {
      id: "align",
      label: "Alinear",
      hint: "zero-pose, hover y touch-z en Taller",
      done: simAligned?.ok === true,
      onOpen: () => onNavigate("calibrate"),
    },
    {
      id: "data",
      label: "Generar datos",
      hint: "al menos 3 episodios (sim y/o demo con líder)",
      done: diskEpisodes + realEpisodes >= 3,
    },
    {
      id: "train",
      label: "Entrenar",
      hint: "elige la fuente y pulsa Entrenar política",
      done: hasPolicy,
    },
    {
      id: "validate",
      label: "Validar",
      hint: "pasa la prueba closed-loop en MuJoCo",
      done: evalState?.status === "ok",
    },
    {
      id: "arena",
      label: "Arena",
      hint: "pulsa Probar en Arena",
      done: state.last_trial?.mode === "policy",
    },
    {
      id: "retrain",
      label: "Reentrenar",
      hint: "guarda ensayos reales válidos y entrena con fuente Híbrido",
      done: realInPolicy > 0,
    },
  ];

  return (
    <div className="grid gap-4">
      <FlowRail steps={flowSteps} />

      {simAligned && !simAligned.ok && (
        <div className="flex flex-wrap items-start justify-between gap-3 rounded-md border border-gold/40 bg-gold/10 px-4 py-3 text-sm">
          <div className="space-y-1">
            <div className="flex items-center gap-2 font-semibold">
              <AlertTriangle className="h-4 w-4 text-gold" />
              <span>Alinea MuJoCo con el brazo real antes de entrenar</span>
            </div>
            <ul className="list-disc pl-5 font-mono text-xs text-muted-foreground">
              {simAligned.issues.map((issue, idx) => (
                <li key={idx}>{issue}</li>
              ))}
            </ul>
          </div>
          <Button variant="outline" size="sm" onClick={() => onNavigate("calibrate")}>
            Ir a Taller
          </Button>
        </div>
      )}

      {simAligned?.ok && (
        <div className="flex items-center gap-2 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 font-mono text-xs text-emerald-400">
          <CheckCircle2 className="h-4 w-4" />
          MuJoCo alineado con zero-pose y calibración de mesa
        </div>
      )}

      <Step
        number="ENTRENAR · SIM A ARENA"
        title="Generación 4× MuJoCo, demos reales y aprendizaje"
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
              <span>Paso 2 · Generación en paralelo (mj_step)</span>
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
            {/* Block 1: Synthetic + Real Dataset on Disk */}
            <div className="space-y-2.5 rounded-md border border-border bg-card p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="font-mono text-xs font-semibold uppercase tracking-wide text-soft">
                  Paso 2 · Datos en disco (sim + reales)
                </h3>
                <div className="flex gap-1.5">
                  {!demoOn ? (
                    <Button
                      size="sm"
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
                      Grabar demo líder
                    </Button>
                  ) : (
                    <Button
                      size="sm"
                      variant="destructive"
                      disabled={pending}
                      onClick={() =>
                        void run(() => apiCall("POST", "/jobs/demo/stop"), {
                          success: "Demo real guardada",
                        })
                      }
                    >
                      <Square className="mr-1.5 h-3.5 w-3.5" />
                      Detener demo
                    </Button>
                  )}
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                <div className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1.5">
                  <div className="font-mono text-[10px] uppercase text-emerald-400">Sim eps</div>
                  <div className="font-mono text-lg font-bold text-emerald-400">{diskEpisodes}</div>
                </div>
                <div className="rounded border border-cyan/30 bg-cyan/10 px-2.5 py-1.5">
                  <div className="font-mono text-[10px] uppercase text-cyan">Reales eps</div>
                  <div className="font-mono text-lg font-bold text-cyan">{realEpisodes}</div>
                </div>
                <div className="rounded border border-border bg-secondary/50 px-2.5 py-1.5">
                  <div className="font-mono text-[10px] uppercase text-muted-foreground">Frames</div>
                  <div className="font-mono text-lg font-bold">{(diskFrames + realFrames).toLocaleString()}</div>
                </div>
                <div className="rounded border border-border bg-secondary/50 px-2.5 py-1.5">
                  <div className="font-mono text-[10px] uppercase text-muted-foreground">Tasa sim</div>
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
                    Paso 3 · Entrenar política (PyTorch BC)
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
                    disabled={!connected || running || pending || availableForSource < 3}
                    onClick={() =>
                      void run(() => apiCall("POST", "/jobs/policy/train", { source }), {
                        success: "Entrenamiento PyTorch iniciado",
                        description: `Entrenando MLP (${source}) sobre ${availableForSource} episodios.`,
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
              <div className="flex flex-wrap gap-1.5">
                {SOURCE_OPTIONS.map((opt) => (
                  <Button
                    key={opt.id}
                    size="sm"
                    variant={source === opt.id ? "default" : "outline"}
                    className="h-7 px-2.5 font-mono text-[11px]"
                    disabled={policyTrainOn}
                    onClick={() => setSource(opt.id)}
                  >
                    {opt.label}
                  </Button>
                ))}
              </div>
              <div className="flex items-center justify-between font-mono text-[11px] text-muted-foreground">
                <span>
                  {availableForSource < 3
                    ? `Se necesitan al menos 3 episodios para '${source}' (hay ${availableForSource}).`
                    : `Época ${epochNow}/${epochTotal} · split 80/20`}
                </span>
                {summary?.policy?.trained_at && <span>Guardada: {summary.policy.trained_at}</span>}
              </div>
              <LossCurve history={lossHistory} valHistory={valLossHistory} />
            </div>

            {/* Block 3: Live Closed-Loop Policy Evaluation + Arena Handoff */}
            <div className="space-y-2.5 rounded-md border border-border bg-card p-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <h3 className="font-mono text-xs font-semibold uppercase tracking-wide text-soft">
                    Paso 4 · Validar en sim (luego Paso 5 · Arena)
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
                <div className="flex flex-wrap gap-2">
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
                    Probar en sim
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
                  <Button size="sm" variant="outline" disabled={!hasPolicy} onClick={onPromoteToArena}>
                    <Gamepad2 className="mr-1.5 h-3.5 w-3.5" />
                    Probar en Arena
                  </Button>
                </div>
              </div>
              <Frame
                src={evalState?.jpeg ? `data:image/jpeg;base64,${evalState.jpeg}` : null}
                alt="Evaluación en vivo de la política entrenada"
                fallback={
                  <div className="flex h-full items-center justify-center px-4 text-center font-mono text-xs text-muted-foreground">
                    Entrena la política, valídala en MuJoCo y pulsa «Probar en Arena» para ejecutarla en el brazo real.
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
