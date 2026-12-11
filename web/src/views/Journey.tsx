import { useState } from "react";
import { ArrowRight, Eye, Gamepad2, Hand, Play, Square, Terminal } from "lucide-react";

import { BotSprite, type BotMood } from "@/components/BotSprite";
import { MissionCard } from "@/components/MissionCard";
import { RobotViewer } from "@/components/RobotViewer";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { apiCall } from "@/lib/api";
import { missionStages } from "@/lib/missions";
import { useRobot } from "@/lib/robot";
import { useAction } from "@/lib/useAction";
import type { JobState, Pipeline, SetupStatus, View } from "@/types";

/** Compute pilot rank from completed core missions. */
function pilotRank(doneCount: number): string {
  if (doneCount === 0) return "Recluta · Recién salido de la caja";
  if (doneCount < 3) return "Ensamblador · Primeros pasos";
  if (doneCount < 5) return "Calibrador · Casi listo";
  return "Piloto Listo · Arena desbloqueada";
}

/** Staged onboarding map with direct leader teleop as the first task and 3D live twin. */
export function Journey({
  status,
  setup,
  connected,
  joints,
  photo,
  job,
  onNavigate,
}: {
  status: SetupStatus | null;
  setup: Pipeline["setup"] | undefined;
  connected: boolean;
  joints?: Record<string, number>;
  photo?: string | null;
  job?: JobState;
  onNavigate: (view: View) => void;
}) {
  const [teleopTested, setTeleopTested] = useState(false);
  const { run } = useAction();
  const spec = useRobot();

  const running = job?.status === "running" ? job.name : null;
  const isTeleop = running === "teleop";
  const isTeach = running === "teach";
  const busy = Boolean(running);

  const send = (path: string, title: string, description?: string) =>
    void run(
      async () => {
        await apiCall("POST", path);
        if (path === "/jobs/teleop") setTeleopTested(true);
      },
      { success: title, description },
    );

  const stages = missionStages(setup, teleopTested);

  const allMissions = stages.flatMap((stage) => stage.missions);
  const coreMissions = allMissions.filter((m) => !m.optional);
  const completedCore = coreMissions.filter((m) => m.done).length;
  const nextMission = coreMissions.find((m) => !m.done) ?? null;

  const botMood: BotMood = !connected
    ? "sad"
    : isTeleop || isTeach
      ? "happy"
      : completedCore === coreMissions.length
        ? "won"
        : completedCore >= 2
          ? "happy"
          : "neutral";

  const botSay = !connected
    ? "No veo el servidor local… enciende navbe.serve"
    : isTeleop
      ? "Teleoperación en vivo · mueve el brazo líder y observa el gemelo 3D"
      : isTeach
        ? "Modo Teach activo · sujeta el resaltador y pulsa Guardar pose"
        : nextMission
          ? `Siguiente paso ${nextMission.code}: ${nextMission.title}`
          : "¡Todo calibrado! Vámonos a la Arena";

  const pbarTone = !connected ? "pbar--warn" : completedCore === coreMissions.length ? "pbar--ok" : "pbar--blue";

  return (
    <div className="grid gap-6">
      {/* Navbe Robotics HUD with Bot copilot and the active model's 3D view */}
      <Card className="hud-frame overflow-hidden border-border bg-card">
        <CardContent className="grid gap-6 py-6 lg:grid-cols-[1.15fr_0.85fr] lg:items-center">
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-3">
              <BotSprite
                mood={botMood}
                tint={botMood === "happy" ? "#7ec3e6" : "#9fb4ff"}
                size={68}
                label="Copiloto Bot de Navbe Robotics"
              />
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge variant="outline" className="border-callline font-mono text-soft">
                    {spec?.name} · LVL {completedCore}/{coreMissions.length}
                  </Badge>
                  <span className="font-mono text-xs text-muted-foreground">{pilotRank(completedCore)}</span>
                </div>
                <p className="inline-block rounded-lg border border-callline bg-secondary px-2.5 py-1 font-mono text-[11px] leading-snug text-foreground">
                  {botSay}
                </p>
              </div>
            </div>

            {!connected ? (
              <div className="space-y-2.5">
                <h2 className="text-xl font-semibold tracking-tight md:text-2xl">
                  Enciende la consola local para <span className="navbe-grad-text">despertar el robot</span>
                </h2>
                <p className="text-sm text-muted-foreground">
                  Conecta USB y energía del brazo, luego ejecuta este comando en la raíz del proyecto:
                </p>
                <div className="inline-flex items-center gap-2 rounded-lg border border-callline bg-secondary px-3 py-2 font-mono text-xs text-cyan">
                  <Terminal className="h-3.5 w-3.5" />
                  <span>uv run python -m navbe.serve</span>
                </div>
              </div>
            ) : isTeleop || isTeach ? (
              <div className="space-y-2">
                <h2 className="text-xl font-semibold tracking-tight md:text-2xl">
                  {isTeleop ? "Teleoperando con el " : "Enseñando agarre con el "}
                  <span className="navbe-grad-text">brazo líder en vivo</span>
                </h2>
                <p className="text-sm text-muted-foreground">
                  {isTeleop
                    ? "Mueve el líder suavemente para probar el follower. La cámara se ve sobre el gemelo 3D."
                    : "Coloca la pinza sujetando el resaltador y pulsa Guardar pose para registrar el agarre."}
                </p>
              </div>
            ) : nextMission ? (
              <div className="space-y-2">
                <h2 className="text-xl font-semibold tracking-tight md:text-2xl">
                  Siguiente misión: <span className="navbe-grad-text">{nextMission.title}</span>
                </h2>
                <p className="text-sm text-muted-foreground">{nextMission.why}</p>
              </div>
            ) : (
              <div className="space-y-2">
                <h2 className="text-xl font-semibold tracking-tight md:text-2xl">
                  El modelo activo está <span className="navbe-grad-text">listo para la Arena</span>
                </h2>
                <p className="text-sm text-muted-foreground">
                  Todas las etapas base están completas. Teleopera en vivo, prueba Ojo IA o inicia la Arena.
                </p>
              </div>
            )}

            {/* Segmented readiness meter */}
            <div className="space-y-1.5 pt-1">
              <div className="flex items-center justify-between font-mono text-xs text-muted-foreground">
                <span>Preparación del robot</span>
                <span>{Math.round((completedCore / coreMissions.length) * 100)}%</span>
              </div>
              <div
                className={`pbar ${pbarTone}`}
                role="meter"
                aria-valuemin={0}
                aria-valuemax={coreMissions.length}
                aria-valuenow={completedCore}
              >
                {coreMissions.map((m) => (
                  <span key={m.id} className={m.done ? "on" : undefined} title={`${m.code} · ${m.title}`} />
                ))}
              </div>
            </div>

            <div className="flex flex-wrap gap-2 pt-1">
              {isTeleop ? (
                <Button
                  size="lg"
                  variant="destructive"
                  onClick={() => send("/jobs/teleop/stop", "Deteniendo teleoperación")}
                >
                  <Square className="mr-1.5 h-4 w-4" />
                  Detener teleop
                </Button>
              ) : isTeach ? (
                <Button
                  size="lg"
                  className="btn-navbe border-0 font-semibold"
                  onClick={() => send("/jobs/teach/save", "Guardando pose de agarre")}
                >
                  <Hand className="mr-1.5 h-4 w-4" />
                  Guardar pose de agarre
                </Button>
              ) : (
                <Button
                  size="lg"
                  className="btn-navbe border-0 font-semibold"
                  disabled={!connected || busy}
                  onClick={() =>
                    send(
                      "/jobs/teleop",
                      "Teleoperación iniciada",
                      "Mueve el brazo líder para controlar el follower en tiempo real",
                    )
                  }
                >
                  <Gamepad2 className="mr-1.5 h-4 w-4" />
                  Teleoperar con líder
                </Button>
              )}

              {nextMission && !isTeleop && !isTeach ? (
                <Button
                  variant="outline"
                  size="lg"
                  className="border-callline"
                  onClick={() => onNavigate(nextMission.target)}
                >
                  {nextMission.code} · {nextMission.cta}
                  <ArrowRight className="ml-1.5 h-4 w-4" />
                </Button>
              ) : !isTeleop && !isTeach ? (
                <Button variant="outline" size="lg" className="border-callline" onClick={() => onNavigate("monitor")}>
                  <Play className="mr-1.5 h-4 w-4" />
                  Entrar a la Arena
                </Button>
              ) : null}

              <Button variant="ghost" size="lg" onClick={() => onNavigate("vision")}>
                <Eye className="mr-1.5 h-4 w-4" />
                Ojo IA
              </Button>
            </div>
          </div>

          <RobotViewer joints={joints} photo={isTeleop || isTeach ? photo : null} />
        </CardContent>
      </Card>

      {/* Staged Mission Roadmap */}
      <div className="grid gap-6">
        {stages.map((stage) => {
          const stageCore = stage.missions.filter((m) => !m.optional);
          const stageDone = stageCore.filter((m) => m.done).length;
          const stageComplete = stageCore.length > 0 && stageDone === stageCore.length;

          return (
            <section key={stage.id} className="space-y-3">
              <div className="flex flex-wrap items-end justify-between gap-2 border-b border-border pb-2">
                <div className="space-y-0.5">
                  <div className="flex items-center gap-2">
                    <Badge
                      variant="outline"
                      className={stageComplete ? "border-ok/40 font-mono text-ok" : "border-callline font-mono text-soft"}
                    >
                      {stage.step}
                    </Badge>
                    <h3 className="text-base font-semibold tracking-tight">{stage.title}</h3>
                  </div>
                  <p className="text-xs text-muted-foreground">{stage.subtitle}</p>
                </div>
                {stageCore.length > 0 && (
                  <span className="font-mono text-xs text-muted-foreground">
                    {stageDone}/{stageCore.length} completadas
                  </span>
                )}
              </div>

              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {stage.missions.map((mission) => (
                  <MissionCard
                    key={mission.id}
                    mission={mission}
                    isNext={nextMission?.id === mission.id}
                    running={running}
                    connected={connected}
                    send={send}
                    onNavigate={onNavigate}
                  />
                ))}
              </div>
            </section>
          );
        })}
      </div>

      {/* Hardware & Ports Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-card px-4 py-3 font-mono text-xs text-muted-foreground">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-1">
          <span>
            Modelo activo: <strong className="text-foreground">{spec?.name}</strong>
          </span>
          <span>
            Líder: <strong className="text-foreground">{spec?.leader.port}</strong>
          </span>
          <span>
            Follower: <strong className="text-foreground">{spec?.follower.port}</strong>
          </span>
          <span>
            Modelo: <strong className="text-cyan">{status?.model ?? "anthropic/claude-sonnet-4.5"}</strong>
          </span>
        </div>
        <span>Consola API: 127.0.0.1:8765</span>
      </div>
    </div>
  );
}
