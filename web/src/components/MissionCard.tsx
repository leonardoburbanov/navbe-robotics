import { ArrowRight, CheckCircle2, Circle, Gamepad2, Hand, Square } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import type { Mission } from "@/lib/missions";
import type { View } from "@/types";

/** One onboarding step: its state and the button that does it. */
export function MissionCard({
  mission,
  isNext,
  running,
  connected,
  send,
  onNavigate,
}: {
  mission: Mission;
  isNext: boolean;
  running: string | null;
  connected: boolean;
  send: (path: string, title: string, description?: string) => void;
  onNavigate: (view: View) => void;
}) {
  const Icon = mission.icon;
  const busy = Boolean(running);
  const isTeleop = running === "teleop";
  const isTeach = running === "teach";
  const isActiveTeleop = mission.liveAction === "teleop" && isTeleop;
  const isActiveTeach = mission.liveAction === "teach" && isTeach;

  return (
    <Card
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
                onClick={() => send("/jobs/teleop/stop", "Deteniendo teleoperación")}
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
                  send(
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
                send(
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
              onClick={() => send("/jobs/teach/save", "Guardando pose de agarre")}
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
                send(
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
}
