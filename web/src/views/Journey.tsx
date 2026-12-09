import { useState } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Circle,
  Compass,
  Crosshair,
  Eye,
  Gamepad2,
  Hand,
  KeyRound,
  Play,
  Sliders,
  Square,
  Terminal,
} from "lucide-react";

import { BotSprite, type BotMood } from "@/components/BotSprite";
import { So101Viewer } from "@/components/So101Viewer";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { apiCall } from "@/lib/api";
import { botToast } from "@/lib/botToast";
import type { JobState, SetupStatus, View } from "@/types";

type Mission = {
  id: string;
  code: string;
  title: string;
  why: string;
  done: boolean;
  optional?: boolean;
  target: View;
  cta: string;
  icon: typeof KeyRound;
  liveAction?: "teleop" | "teach";
};

type Stage = {
  id: string;
  step: string;
  title: string;
  subtitle: string;
  missions: Mission[];
};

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
  connected,
  joints,
  photo,
  job,
  onNavigate,
}: {
  status: SetupStatus | null;
  connected: boolean;
  joints?: Record<string, number>;
  photo?: string | null;
  job?: JobState;
  onNavigate: (view: View) => void;
}) {
  const [teleopTested, setTeleopTested] = useState(false);

  const running = job?.status === "running" ? job.name : null;
  const isTeleop = running === "teleop";
  const isTeach = running === "teach";
  const busy = Boolean(running);

  const runApi = async (path: string, okTitle: string, okDesc?: string) => {
    try {
      await apiCall("POST", path);
      if (path === "/jobs/teleop") setTeleopTested(true);
      botToast.info(okTitle, okDesc);
    } catch (err) {
      botToast.error("No se pudo ejecutar la acción", err instanceof Error ? err.message : String(err));
    }
  };

  const stages: Stage[] = [
    {
      id: "leader",
      step: "Etapa 1",
      title: "Control con el Líder",
      subtitle: "Mueve el follower en tiempo real con el brazo líder y enséñale cómo agarrar el resaltador.",
      missions: [
        {
          id: "teleop",
          code: "M01",
          title: "Teleoperar con el Líder",
          why: "Primera prueba: conecta líder y follower para mover el brazo en vivo y ver el gemelo 3D responder.",
          done: teleopTested || Boolean(status?.grasp),
          optional: true,
          target: "journey",
          cta: "Teleoperar ahora",
          icon: Gamepad2,
          liveAction: "teleop",
        },
        {
          id: "teach",
          code: "M02",
          title: "Enseñar el agarre (Teach)",
          why: "Guía la pinza con el líder hasta sujetar el resaltador y guarda la pose de agarre.",
          done: Boolean(status?.grasp),
          target: "calibrate",
          cta: "Enseñar agarre",
          icon: Hand,
          liveAction: "teach",
        },
      ],
    },
    {
      id: "table",
      step: "Etapa 2",
      title: "Geometría y Mesa",
      subtitle: "Alinea el gemelo 3D con los servos reales y mapea la hoja de papel en metros.",
      missions: [
        {
          id: "zero-pose",
          code: "M03",
          title: "Alinear Pose Cero",
          why: "Empata los grados reales de cada servo con el gemelo 3D de MuJoCo.",
          done: Boolean(status?.profile),
          target: "calibrate",
          cta: "Ir a zero-pose",
          icon: Sliders,
        },
        {
          id: "hover",
          code: "M04",
          title: "Mapear la mesa (Hover)",
          why: "Marca las 4 esquinas de la hoja y 4 sondas del brazo para convertir píxeles en metros.",
          done: Boolean(status?.calib),
          target: "calibrate",
          cta: "Ir a hover",
          icon: Compass,
        },
        {
          id: "touch-z",
          code: "M05",
          title: "Medir altura del papel (Touch-Z)",
          why: "Baja la punta hasta rozar la hoja para que el brazo no choque ni se quede corto.",
          done: Boolean(status?.tips),
          target: "calibrate",
          cta: "Ir a touch-z",
          icon: Crosshair,
        },
      ],
    },
    {
      id: "autonomy",
      step: "Etapa 3",
      title: "Ojo IA y Arena Autónoma",
      subtitle: "Conecta el modelo de visión y deja que el robot vigile y devuelva el resaltador solo.",
      missions: [
        {
          id: "openrouter",
          code: "M06",
          title: "Darle ojos al brazo (OpenRouter)",
          why: "Guarda tu clave de OpenRouter para que el modelo de visión decida qué hacer con el resaltador.",
          done: Boolean(status?.openrouter),
          target: "settings",
          cta: "Configurar clave",
          icon: KeyRound,
        },
        {
          id: "arena",
          code: "M07",
          title: "Lanzar Arena Autónoma",
          why: "Inicia el ciclo continuo: cámara cenital, decisión IA y devolución suave a la hoja.",
          done: false,
          optional: true,
          target: "monitor",
          cta: "Entrar a la Arena",
          icon: Play,
        },
      ],
    },
  ];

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
    ? "No veo el servidor local… enciende so101.serve"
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
      {/* Navbe Robots Space HUD Hero with Bot Copilot + Live 3D LeRobot SO-101 */}
      <Card className="hud-frame overflow-hidden border-border bg-card">
        <CardContent className="grid gap-6 py-6 lg:grid-cols-[1.15fr_0.85fr] lg:items-center">
          <div className="space-y-4">
            <div className="flex flex-wrap items-center gap-3">
              <BotSprite
                mood={botMood}
                tint={botMood === "happy" ? "#7ec3e6" : "#9fb4ff"}
                size={68}
                label="Copiloto Bot de Navbe Robots"
              />
              <div className="space-y-1">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge variant="outline" className="border-callline font-mono text-soft">
                    LeRobot SO-101 · LVL {completedCore}/{coreMissions.length}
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
                  Enciende la consola local para <span className="navbe-grad-text">despertar tu LeRobot SO-101</span>
                </h2>
                <p className="text-sm text-muted-foreground">
                  Conecta USB y energía del brazo, luego ejecuta este comando en la raíz del proyecto:
                </p>
                <div className="inline-flex items-center gap-2 rounded-lg border border-callline bg-secondary px-3 py-2 font-mono text-xs text-cyan">
                  <Terminal className="h-3.5 w-3.5" />
                  <span>uv run python -m so101.serve</span>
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
                  Tu LeRobot SO-101 está <span className="navbe-grad-text">listo para la Arena</span>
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
                  onClick={() => runApi("/jobs/teleop/stop", "Deteniendo teleoperación")}
                >
                  <Square className="mr-1.5 h-4 w-4" />
                  Detener teleop
                </Button>
              ) : isTeach ? (
                <Button
                  size="lg"
                  className="btn-navbe border-0 font-semibold"
                  onClick={() => runApi("/jobs/teach/save", "Guardando pose de agarre")}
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
                    runApi(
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

          <So101Viewer joints={joints} photo={isTeleop || isTeach ? photo : null} />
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
                {stage.missions.map((mission) => {
                  const Icon = mission.icon;
                  const isNext = nextMission?.id === mission.id;
                  const isActiveTeleop = mission.liveAction === "teleop" && isTeleop;
                  const isActiveTeach = mission.liveAction === "teach" && isTeach;

                  return (
                    <Card
                      key={mission.id}
                      className={`flex flex-col justify-between gap-3 py-4 transition-colors ${
                        isActiveTeleop || isActiveTeach || isNext ? "border-callline ring-1 ring-soft/30" : ""
                      }`}
                    >
                      <CardHeader className="flex flex-row items-start justify-between gap-2 pb-0">
                        <div className="space-y-1">
                          <div className="flex items-center gap-2">
                            <span className="font-mono text-xs text-soft">{mission.code}</span>
                            {isActiveTeleop || isActiveTeach ? (
                              <Badge className="btn-navbe border-0 font-mono text-[11px]">En vivo</Badge>
                            ) : mission.done ? (
                              <Badge variant="outline" className="border-ok/40 text-ok">
                                <CheckCircle2 className="mr-1 h-3 w-3" />
                                Lista
                              </Badge>
                            ) : isNext ? (
                              <Badge className="btn-navbe border-0 font-mono text-[11px]">Siguiente</Badge>
                            ) : (
                              <Badge variant="outline" className="text-muted-foreground">
                                <Circle className="mr-1 h-3 w-3" />
                                {mission.optional ? "Acción rápida" : "Pendiente"}
                              </Badge>
                            )}
                          </div>
                          <CardTitle className="text-base font-semibold tracking-tight">{mission.title}</CardTitle>
                        </div>
                        <div className="rounded-lg border border-border bg-secondary p-2 text-soft">
                          <Icon className="h-4 w-4" />
                        </div>
                      </CardHeader>

                      <CardContent className="flex flex-1 flex-col justify-between gap-4 text-sm">
                        <p className="text-muted-foreground">{mission.why}</p>

                        {mission.liveAction === "teleop" ? (
                          <div className="flex flex-col gap-2">
                            {isTeleop ? (
                              <Button
                                size="sm"
                                variant="destructive"
                                className="w-full justify-between"
                                onClick={() => runApi("/jobs/teleop/stop", "Deteniendo teleoperación")}
                              >
                                <span>Detener teleop</span>
                                <Square className="h-3.5 w-3.5" />
                              </Button>
                            ) : (
                              <Button
                                size="sm"
                                className="btn-navbe w-full justify-between border-0 font-semibold"
                                disabled={!connected || busy}
                                onClick={() =>
                                  runApi(
                                    "/jobs/teleop",
                                    "Teleoperación iniciada",
                                    "Mueve el líder para controlar el follower",
                                  )
                                }
                              >
                                <span>{mission.cta}</span>
                                <Gamepad2 className="h-3.5 w-3.5" />
                              </Button>
                            )}
                            <Button
                              variant="ghost"
                              size="sm"
                              className="h-7 w-full justify-between text-xs text-muted-foreground"
                              disabled={!connected || busy}
                              onClick={() =>
                                runApi(
                                  "/jobs/leader",
                                  "Calibración de líder abierta",
                                  "Sigue las instrucciones en la consola de LeRobot",
                                )
                              }
                            >
                              <span>¿Primera vez? Calibrar topes del líder</span>
                              <ArrowRight className="h-3 w-3" />
                            </Button>
                          </div>
                        ) : mission.liveAction === "teach" ? (
                          isTeach ? (
                            <Button
                              size="sm"
                              className="btn-navbe w-full justify-between border-0 font-semibold"
                              onClick={() => runApi("/jobs/teach/save", "Guardando pose de agarre")}
                            >
                              <span>Guardar pose actual</span>
                              <Hand className="h-3.5 w-3.5" />
                            </Button>
                          ) : (
                            <Button
                              variant={isNext ? "default" : "outline"}
                              size="sm"
                              disabled={!connected || busy}
                              className={`w-full justify-between ${isNext ? "btn-navbe border-0 font-semibold" : "border-callline"}`}
                              onClick={() =>
                                runApi(
                                  "/jobs/teach",
                                  "Modo Teach iniciado",
                                  "Sujeta el resaltador con el líder y pulsa Guardar pose",
                                )
                              }
                            >
                              <span>{mission.done ? "Re-enseñar agarre" : mission.cta}</span>
                              <Hand className="h-3.5 w-3.5" />
                            </Button>
                          )
                        ) : (
                          <Button
                            variant={isNext ? "default" : "outline"}
                            size="sm"
                            className={`w-full justify-between ${isNext ? "btn-navbe border-0 font-semibold" : "border-callline"}`}
                            onClick={() => onNavigate(mission.target)}
                          >
                            <span>{mission.done ? "Repetir paso" : mission.cta}</span>
                            <ArrowRight className="h-3.5 w-3.5" />
                          </Button>
                        )}
                      </CardContent>
                    </Card>
                  );
                })}
              </div>
            </section>
          );
        })}
      </div>

      {/* Hardware & Ports Strip */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-card px-4 py-3 font-mono text-xs text-muted-foreground">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-1">
          <span>
            Robot activo: <strong className="text-foreground">LeRobot SO-101</strong>
          </span>
          <span>
            Líder: <strong className="text-foreground">{status?.leader_port ?? "COM3"}</strong>
          </span>
          <span>
            Follower: <strong className="text-foreground">{status?.follower_port ?? "COM4"}</strong>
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
