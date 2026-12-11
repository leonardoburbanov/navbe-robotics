import { angleBar, fmt } from "@/lib/format";
import { useRobot } from "@/lib/robot";

/** Bars and readouts for the servos, with a note on the pitch constraint. */
export function Joints({ joints, sample = false }: { joints?: Record<string, number>; sample?: boolean }) {
  const spec = useRobot();
  if (!spec) return null;
  return (
    <div className="space-y-3">
      <ul className="space-y-2.5">
        {spec.joints.map((joint) => {
          const info = spec.joint_help[joint];
          const value = joints?.[`${joint}.pos`] ?? 0;
          const isGrip = joint === "gripper";
          const pct = isGrip ? Math.min(100, Math.max(0, value)) : angleBar(value);
          return (
            <li key={joint} className="grid grid-cols-[7.5rem_1fr_4.5rem] items-center gap-3">
              <div>
                <p className="font-mono text-xs">{info.name}</p>
                <p className="text-xs text-muted-foreground">{info.what}</p>
              </div>
              <div className="h-2 overflow-hidden rounded-full bg-muted">
                <div className="h-full rounded-full bg-accent transition-[width] duration-150" style={{ width: `${pct}%` }} />
              </div>
              <span className="text-right font-mono text-xs tabular-nums">
                {fmt(value, 1)}
                <span className="text-muted-foreground"> {isGrip ? "0–100" : "°"}</span>
              </span>
            </li>
          );
        })}
      </ul>
      <p className="text-xs text-muted-foreground">
        {sample ? "muestra · pose de reposo. " : ""}
        Barras de ángulo: −180° a 180°. Para que la pinza quede vertical se cumple{" "}
        <span className="font-mono">pitch = hombro + codo + muñeca = constante</span> (92.3° en el modelo).
      </p>
    </div>
  );
}
