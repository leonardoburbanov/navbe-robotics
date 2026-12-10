import { useEffect, useState } from "react";
import { CheckCircle2, Play, Radio, Save, Square } from "lucide-react";

import { CalibPanel } from "@/components/CalibPanel";
import { Frame } from "@/components/Frame";
import { Step } from "@/components/Step";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { apiCall } from "@/lib/api";
import { useAction } from "@/lib/useAction";
import type { LiveState, RobotProfile, SetupStatus } from "@/types";

const ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"] as const;
const ALL_JOINTS = [...ARM_JOINTS, "gripper"] as const;

function StatusPill({ done }: { done: boolean }) {
  return done ? (
    <Badge variant="outline" className="border-ok/40 text-ok">
      <CheckCircle2 className="mr-1 h-3 w-3" />
      Guardado
    </Badge>
  ) : (
    <Badge variant="outline" className="text-muted-foreground">
      Pendiente
    </Badge>
  );
}

/** Calibration hangar: interactive prompt pinned on top, ordered setup stations, and Sim-to-Real mirror. */
export function Calibrate({
  state,
  connected,
  status,
}: {
  state: LiveState;
  connected: boolean;
  status: SetupStatus | null;
}) {
  const { run, pending } = useAction();
  const [offsets, setOffsets] = useState<Record<string, number>>({});
  const [gripHold, setGripHold] = useState<number>(30);
  const [dirty, setDirty] = useState(false);

  const running = state.job?.status === "running";
  const jobName = state.job?.name;
  const mirrorOn = running && jobName === "mirror";
  const idle = connected && !running && !pending;

  useEffect(() => {
    if (!connected) return;
    apiCall<RobotProfile>("GET", "/profile")
      .then((p) => {
        setOffsets(p.joint_offsets_deg);
        setGripHold(p.gripper_hold);
        setDirty(false);
      })
      .catch(() => {});
  }, [connected, status?.profile]);

  const launch = (path: string, title: string, description: string) => () =>
    void run(() => apiCall("POST", path), { success: title, description });

  const updateOffset = (joint: string, value: number) => {
    setOffsets((prev) => ({ ...prev, [joint]: Number(value.toFixed(2)) }));
    setDirty(true);
  };

  const saveProfile = () =>
    void run(
      async () => {
        await apiCall("PUT", "/profile", { joint_offsets_deg: offsets, gripper_hold: gripHold });
        setDirty(false);
      },
      {
        success: "Offsets guardados en data/robot_profile.json",
        description: "MuJoCo aplica los nuevos offsets al instante.",
      },
    );

  const mirror = state.mirror;

  return (
    <div className="grid gap-4">
      {/* Active Interactive Calibration Console pinned to top when waiting for clicks/keys */}
      {state.calib && (
        <Step
          number="EN CURSO"
          title={`Calibración interactiva · ${jobName ?? "paso"}`}
          className="border-accent/60 ring-1 ring-accent/20"
          action={
            <Badge className="bg-accent text-accent-foreground">
              <Radio className="mr-1 h-3 w-3" />
              Esperando entrada
            </Badge>
          }
        >
          <CalibPanel calib={state.calib} />
        </Step>
      )}

      {/* Follower Calibration Sequence: Zero-Pose -> Hover -> Touch-Z */}
      <Step
        number="01 · FOLLOWER"
        title="Calibración del brazo y la mesa"
        action={
          <Badge variant={running ? "default" : "outline"} className="font-mono">
            {running ? `corriendo: ${jobName}` : "robot libre"}
          </Badge>
        }
      >
        <p className="text-muted-foreground">
          Sigue este orden la primera vez. Cada paso guarda su archivo en <span className="font-mono">data/</span> y
          muestra aquí arriba la foto interactiva cuando necesite un clic o tecla.
        </p>

        <div className="grid gap-3 md:grid-cols-3">
          <div className="flex flex-col justify-between gap-3 rounded-sm border border-border bg-background/60 p-3.5">
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-xs text-muted-foreground">Paso A</span>
                <StatusPill done={Boolean(status?.profile)} />
              </div>
              <h3 className="font-medium">Pose Cero (zero-pose)</h3>
              <p className="text-xs text-muted-foreground">
                Coloca el follower en la postura cero del CAD para guardar el offset de cada articulación.
              </p>
            </div>
            <Button
              variant="outline"
              disabled={!idle}
              onClick={launch("/jobs/zero-pose", "Zero-pose iniciado", "Sigue la indicación del panel.")}
            >
              Iniciar zero-pose
            </Button>
          </div>

          <div className="flex flex-col justify-between gap-3 rounded-sm border border-border bg-background/60 p-3.5">
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-xs text-muted-foreground">Paso B</span>
                <StatusPill done={Boolean(status?.calib)} />
              </div>
              <h3 className="font-medium">Mapa de mesa (hover)</h3>
              <p className="text-xs text-muted-foreground">
                Haz clic en las 4 esquinas de la hoja y luego en 4 sondas del brazo para calcular la homografía.
              </p>
            </div>
            <Button
              variant="outline"
              disabled={!idle}
              onClick={launch("/jobs/hover", "Hover iniciado", "Aparecerá la foto para marcar las 4 esquinas.")}
            >
              Iniciar hover
            </Button>
          </div>

          <div className="flex flex-col justify-between gap-3 rounded-sm border border-border bg-background/60 p-3.5">
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-xs text-muted-foreground">Paso C</span>
                <StatusPill done={Boolean(status?.tips)} />
              </div>
              <h3 className="font-medium">Altura del papel (touch-z)</h3>
              <p className="text-xs text-muted-foreground">
                Baja la punta con las teclas S y W hasta rozar el papel en cada esquina y guarda la altura Z.
              </p>
            </div>
            <Button
              variant="outline"
              disabled={!idle}
              onClick={launch("/jobs/touch-z", "Touch-Z iniciado", "Usa S/W para rozar el papel y Enter para confirmar.")}
            >
              Iniciar touch-z
            </Button>
          </div>
        </div>
      </Step>

      {/* Leader + Grasp Teaching */}
      <div className="grid gap-4 md:grid-cols-2">
        <Step
          number="02 · LÍDER"
          title="Calibración básica · LeRobot"
          action={
            <Button
              variant="outline"
              disabled={!idle}
              onClick={launch(
                "/jobs/leader",
                "Consola de LeRobot abierta",
                "Completa el asistente en la ventana nueva de Windows.",
              )}
            >
              Abrir lerobot-calibrate
            </Button>
          }
        >
          <p className="text-muted-foreground">
            Ejecuta el comando oficial <span className="font-mono">lerobot-calibrate</span> para el brazo líder (
            <span className="font-mono">{status?.leader_port ?? "COM3"}</span>). Centra las articulaciones y recorre
            sus topes una sola vez al estrenar el robot.
          </p>
        </Step>

        <Step
          number="03 · AGARRE"
          title="Enseñar agarre del resaltador"
          action={
            jobName === "teach" ? (
              <Button
                disabled={pending}
                onClick={() =>
                  void run(() => apiCall("POST", "/jobs/teach/save"), {
                    success: "Pose de agarre guardada",
                    description: "Se actualizó data/grasp_pose.json y el perfil de pinza.",
                  })
                }
              >
                Guardar pose
              </Button>
            ) : (
              <div className="flex items-center gap-2">
                <StatusPill done={Boolean(status?.grasp)} />
                <Button
                  variant="outline"
                  disabled={!idle}
                  onClick={launch(
                    "/jobs/teach",
                    "Modo teach activo",
                    "Mueve el líder hasta agarrar el resaltador y pulsa Guardar pose.",
                  )}
                >
                  Empezar teach
                </Button>
              </div>
            )
          }
        >
          <p className="text-muted-foreground">
            El follower imita al líder en tiempo real. Coloca la pinza sujetando el resaltador en vertical y pulsa{" "}
            <span className="font-mono">Guardar pose</span>.
          </p>
        </Step>
      </div>

      {/* Step 04: Sim-to-Real Mirror with Master (Leader) Arm */}
      <Step
        number="04 · ESPEJO SIM-TO-REAL"
        title="Comprobar y ajustar simulación con el brazo maestro"
        action={
          <div className="flex flex-wrap gap-2">
            {!mirrorOn ? (
              <Button
                className="btn-navbe border-0 font-semibold"
                disabled={!idle}
                onClick={launch(
                  "/jobs/mirror/start",
                  "Espejo Sim-to-Real iniciado",
                  "Mueve el brazo maestro y compara la cámara real con MuJoCo en vivo.",
                )}
              >
                <Play className="mr-1.5 h-4 w-4" />
                Iniciar espejo
              </Button>
            ) : (
              <Button
                variant="destructive"
                disabled={pending}
                onClick={() => void run(() => apiCall("POST", "/jobs/mirror/stop"), { success: "Espejo detenido" })}
              >
                <Square className="mr-1.5 h-3.5 w-3.5" />
                Detener espejo
              </Button>
            )}
            <Button variant="outline" disabled={!connected || !dirty || pending} onClick={saveProfile}>
              <Save className="mr-1.5 h-3.5 w-3.5" />
              Guardar offsets
            </Button>
          </div>
        }
      >
        <p className="text-muted-foreground">
          Teleopera con el líder (<span className="font-mono">{status?.leader_port ?? "COM3"}</span>) para mover el
          follower y el gemelo de MuJoCo a la vez. Si la postura simulada no coincide con la cámara real, ajusta los
          offsets y pulsa <span className="font-mono">Guardar offsets</span>.
        </p>

        <div className="grid gap-4 md:grid-cols-2">
          <div className="space-y-1.5">
            <span className="font-mono text-xs text-muted-foreground">Cámara real</span>
            <Frame
              src={state.photo_jpeg ? `data:image/jpeg;base64,${state.photo_jpeg}` : null}
              alt="Cámara real en espejo"
              fallback={
                <div className="flex h-full items-center justify-center font-mono text-xs text-muted-foreground">
                  Pulsa Iniciar espejo para ver la cámara real
                </div>
              }
            />
          </div>
          <div className="space-y-1.5">
            <div className="flex items-center justify-between font-mono text-xs text-muted-foreground">
              <span>Gemelo MuJoCo</span>
              {mirror?.tip_xyz && (
                <span>
                  tip: [{mirror.tip_xyz[0].toFixed(3)}, {mirror.tip_xyz[1].toFixed(3)}, {mirror.tip_xyz[2].toFixed(3)}]
                  m
                </span>
              )}
            </div>
            <Frame
              src={state.sim_jpeg ? `data:image/jpeg;base64,${state.sim_jpeg}` : null}
              alt="Gemelo MuJoCo en espejo"
              fallback={
                <div className="flex h-full items-center justify-center font-mono text-xs text-muted-foreground">
                  MuJoCo se renderiza aquí en vivo al mover el maestro
                </div>
              }
            />
          </div>
        </div>

        {/* Live Leader vs Follower delta table + Offset tuning */}
        <div className="overflow-x-auto rounded-md border border-border">
          <table className="w-full text-left font-mono text-xs">
            <thead className="border-b border-border bg-secondary/50 text-[11px] text-muted-foreground">
              <tr>
                <th className="px-3 py-2">Articulación</th>
                <th className="px-3 py-2">Líder (°)</th>
                <th className="px-3 py-2">Follower (°)</th>
                <th className="px-3 py-2">Δ (°)</th>
                <th className="px-3 py-2">Ajuste offset (°)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {ALL_JOINTS.map((joint) => {
                const key = `${joint}.pos`;
                const lVal = mirror?.leader?.[key];
                const fVal = mirror?.follower?.[key];
                const dVal = mirror?.delta?.[key];
                const bigDelta = dVal !== undefined && Math.abs(dVal) > 5;
                const isArm = joint !== "gripper";
                const off = offsets[joint] ?? 0;

                return (
                  <tr key={joint}>
                    <td className="px-3 py-2 font-medium">{joint}</td>
                    <td className="px-3 py-2">{lVal !== undefined ? lVal.toFixed(1) : "—"}</td>
                    <td className="px-3 py-2">{fVal !== undefined ? fVal.toFixed(1) : "—"}</td>
                    <td className={`px-3 py-2 ${bigDelta ? "font-semibold text-amber-400" : "text-muted-foreground"}`}>
                      {dVal !== undefined ? `${dVal > 0 ? "+" : ""}${dVal.toFixed(1)}` : "—"}
                    </td>
                    <td className="px-3 py-2">
                      {isArm ? (
                        <div className="flex items-center gap-2">
                          <Button
                            size="sm"
                            variant="outline"
                            className="h-6 px-1.5 text-[10px]"
                            onClick={() => updateOffset(joint, off - 1)}
                          >
                            -1°
                          </Button>
                          <input
                            type="range"
                            min={-30}
                            max={30}
                            step={0.5}
                            value={Math.max(-30, Math.min(30, off))}
                            onChange={(e) => updateOffset(joint, Number(e.target.value))}
                            className="w-24 accent-cyan"
                            aria-label={`offset ${joint}`}
                          />
                          <Button
                            size="sm"
                            variant="outline"
                            className="h-6 px-1.5 text-[10px]"
                            onClick={() => updateOffset(joint, off + 1)}
                          >
                            +1°
                          </Button>
                          <span className="w-12 text-right">{off.toFixed(1)}°</span>
                        </div>
                      ) : (
                        <div className="flex items-center gap-2">
                          <span className="text-[11px] text-muted-foreground">hold:</span>
                          <input
                            type="range"
                            min={4}
                            max={60}
                            step={0.5}
                            value={gripHold}
                            onChange={(e) => {
                              setGripHold(Number(e.target.value));
                              setDirty(true);
                            }}
                            className="w-24 accent-cyan"
                            aria-label="gripper hold"
                          />
                          <span className="w-12 text-right">{gripHold.toFixed(1)}</span>
                        </div>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Step>
    </div>
  );
}
