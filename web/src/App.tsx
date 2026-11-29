import "katex/dist/katex.min.css";
import { InlineMath, BlockMath } from "react-katex";
import { useLive } from "./useLive";
import type { LiveState } from "./types";
import "./App.css";

const STAGE_LABELS: Record<string, string> = {
  foto: "foto",
  homografia: "homografía",
  dentro: "dentro",
  frase: "frase",
  postura: "postura",
  trayectoria: "trayectoria",
  servos: "servos",
  idle: "idle",
};

const JOINT_ORDER = [
  "shoulder_pan.pos",
  "shoulder_lift.pos",
  "elbow_flex.pos",
  "wrist_flex.pos",
  "wrist_roll.pos",
  "gripper.pos",
];

export default function App() {
  const { state, connected } = useLive();
  const stages = state.stages ?? Object.keys(STAGE_LABELS).filter((k) => k !== "idle");
  const active = state.stage ?? "idle";

  return (
    <div className="app">
      <header className="top">
        <div>
          <p className="brand">SO-101</p>
          <h1>ciclo del marcador</h1>
        </div>
        <div className={`pill ${connected ? "on" : "off"}`}>
          {connected ? "en vivo" : "sin socket"}
          {state.demo ? " · demo" : ""}
        </div>
      </header>

      <nav className="rail" aria-label="etapas">
        {stages.map((name) => (
          <span key={name} className={name === active ? "step active" : "step"}>
            {STAGE_LABELS[name] ?? name}
          </span>
        ))}
      </nav>

      <p className="status">{state.message ?? "—"}</p>

      <main className="grid">
        <section className="panel">
          <h2>foto real</h2>
          {state.photo_jpeg ? (
            <img src={`data:image/jpeg;base64,${state.photo_jpeg}`} alt="foto anotada" />
          ) : (
            <div className="empty">sin foto todavía</div>
          )}
        </section>

        <section className="panel">
          <h2>MuJoCo overhead</h2>
          {state.sim_jpeg ? (
            <img src={`data:image/jpeg;base64,${state.sim_jpeg}`} alt="render del gemelo" />
          ) : (
            <div className="empty">sin render todavía</div>
          )}
        </section>

        <section className="panel">
          <h2>mapa XY</h2>
          <MapSvg state={state} />
        </section>

        <section className="panel formula">
          <h2>fórmula de la etapa</h2>
          <Formula state={state} />
        </section>

        <section className="panel wide">
          <h2>articulaciones</h2>
          <Joints state={state} />
          <EaseCurve s={state.s ?? 0} />
        </section>
      </main>
    </div>
  );
}

function MapSvg({ state }: { state: LiveState }) {
  const paper = state.paper_xy;
  const half = state.paper_half ?? [0.105, 0.075];
  if (!paper) return <div className="empty">esperando mapa</div>;

  const pad = 0.04;
  const minX = paper[0] - half[0] - pad;
  const maxX = paper[0] + half[0] + pad;
  const minY = paper[1] - half[1] - pad;
  const maxY = paper[1] + half[1] + pad;
  const w = maxX - minX;
  const h = maxY - minY;
  const sx = (x: number) => ((x - minX) / w) * 320;
  const sy = (y: number) => ((maxY - y) / h) * 240;

  const corners = state.marker_corners ?? [];
  const pick = state.plan?.pick_xy;
  const drop = state.plan?.drop_xy;
  const tip = state.tip_xy;
  const marker = state.marker_xy;

  return (
    <svg viewBox="0 0 320 240" className="map" role="img" aria-label="mapa de la mesa">
      <rect
        x={sx(paper[0] - half[0])}
        y={sy(paper[1] + half[1])}
        width={(2 * half[0]) / w * 320}
        height={(2 * half[1]) / h * 240}
        className="paper"
      />
      {corners.length === 4 && (
        <polygon
          points={corners.map((c) => `${sx(c[0])},${sy(c[1])}`).join(" ")}
          className="marker"
        />
      )}
      {marker && <circle cx={sx(marker[0])} cy={sy(marker[1])} r="4" className="dot marker-dot" />}
      {pick && <circle cx={sx(pick[0])} cy={sy(pick[1])} r="5" className="dot pick" />}
      {drop && <circle cx={sx(drop[0])} cy={sy(drop[1])} r="5" className="dot drop" />}
      {tip && <circle cx={sx(tip[0])} cy={sy(tip[1])} r="4" className="dot tip" />}
      <g className="legend">
        <text x="8" y="16">hoja</text>
        <text x="8" y="32" className="t-marker">marcador</text>
        <text x="8" y="48" className="t-tip">punta</text>
      </g>
    </svg>
  );
}

function Formula({ state }: { state: LiveState }) {
  const stage = state.stage ?? "idle";

  if (stage === "homografia" && state.pixel_xy && state.marker_xy && state.H) {
    const [u, v] = state.pixel_xy;
    const [x, y] = state.marker_xy;
    return (
      <div>
        <BlockMath math={String.raw`\begin{bmatrix}x\\y\\1\end{bmatrix}
          \propto H\begin{bmatrix}u\\v\\1\end{bmatrix}`} />
        <p>
          píxel <InlineMath math={`(${fmt(u)},\\,${fmt(v)})`} /> →{" "}
          <InlineMath math={`(${fmt(x)},\\,${fmt(y)})\\,\\mathrm{m}`} />
        </p>
        <p className="muted">yaw = {fmt(state.yaw_deg ?? 0)}°</p>
      </div>
    );
  }

  if (stage === "dentro" && state.paper_xy && state.paper_half) {
    const [cx, cy] = state.paper_xy;
    const [hx, hy] = state.paper_half;
    return (
      <div>
        <BlockMath
          math={String.raw`|c_x-p_x|<h_x\;\land\;|c_y-p_y|<h_y
            \quad\text{para las 4 esquinas}`}
        />
        <p>
          hoja <InlineMath math={`(${fmt(cx)},\\,${fmt(cy)})`} />, semiejes{" "}
          <InlineMath math={`(${fmt(hx)},\\,${fmt(hy)})`} />
        </p>
        <p className={state.inside ? "ok" : "warn"}>
          {state.inside ? "todo el marcador está dentro" : "alguna esquina queda fuera"}
        </p>
      </div>
    );
  }

  if (stage === "frase") {
    return (
      <div>
        <p>El modelo elige una de dos frases fijas.</p>
        <p className="task">{state.choice?.task ?? state.message ?? "…"}</p>
        {state.map && <p className="muted mono">{state.map}</p>}
      </div>
    );
  }

  if (stage === "postura" || stage === "trayectoria") {
    const lam = state.plan?.lam ?? 0.05;
    const off = state.plan?.drop_offset ?? [0.015, 0.012];
    return (
      <div>
        <BlockMath
          math={`\\Delta q = J^{\\top}(JJ^{\\top} + \\lambda^{2} I)^{-1}\\dot{x},\\quad\\lambda=${lam}`}
        />
        <p>muñeca fija · solo pan, lift, elbow</p>
        <p>
          offset de suelta{" "}
          <InlineMath math={`(${fmt(off[0])},\\,${fmt(off[1])})\\,\\mathrm{m}`} />
        </p>
      </div>
    );
  }

  if (stage === "servos") {
    const s = state.s ?? 0;
    const g = state.joints?.["gripper.pos"];
    return (
      <div>
        <BlockMath math={String.raw`s=\tfrac12-\tfrac12\cos(\pi t)`} />
        <p>
          ahora <InlineMath math={`s=${fmt(s, 3)}`} />
          {state.segment ? ` · ${state.segment}` : ""}
        </p>
        {g != null && (
          <p>
            pinza{" "}
            <InlineMath
              math={`\\frac{q-q_{\\min}}{q_{\\max}-q_{\\min}}\\times 100=${fmt(g, 1)}`}
            />
          </p>
        )}
        {state.frame_i != null && state.n_frames != null && (
          <p className="muted">
            frame {state.frame_i + 1} / {state.n_frames}
          </p>
        )}
      </div>
    );
  }

  return (
    <div>
      <p>Esperando el ciclo.</p>
      <p className="muted mono">
        uv run python -m so101.watch --demo
      </p>
    </div>
  );
}

function Joints({ state }: { state: LiveState }) {
  const joints = state.joints;
  if (!joints) return <div className="empty">sin objetivos articulares</div>;
  return (
    <div className="bars">
      {JOINT_ORDER.map((key) => {
        const value = joints[key] ?? 0;
        const isGrip = key.startsWith("gripper");
        const pct = isGrip ? Math.min(100, Math.max(0, value)) : ((value + 180) / 360) * 100;
        return (
          <div key={key} className="bar-row">
            <span className="bar-label">{key.replace(".pos", "")}</span>
            <div className="bar-track">
              <div className="bar-fill" style={{ width: `${Math.min(100, Math.max(0, pct))}%` }} />
            </div>
            <span className="bar-val">{fmt(value, 1)}</span>
          </div>
        );
      })}
    </div>
  );
}

function EaseCurve({ s }: { s: number }) {
  const clamped = Math.min(1, Math.max(0, s));
  // s is the eased value; recover t so the dot sits on the curve.
  const t = Math.acos(1 - 2 * clamped) / Math.PI;
  const pts: string[] = [];
  for (let i = 0; i <= 40; i++) {
    const ti = i / 40;
    const yi = 0.5 - 0.5 * Math.cos(Math.PI * ti);
    pts.push(`${8 + ti * 280},${70 - yi * 56}`);
  }
  const x = 8 + t * 280;
  const y = 70 - clamped * 56;
  return (
    <svg viewBox="0 0 300 80" className="ease" aria-label="curva coseno">
      <polyline points={pts.join(" ")} className="ease-line" />
      <circle cx={x} cy={y} r="5" className="ease-dot" />
      <text x="8" y="14">
        s(t)
      </text>
    </svg>
  );
}

function fmt(n: number, d = 3): string {
  return Number(n).toFixed(d);
}
