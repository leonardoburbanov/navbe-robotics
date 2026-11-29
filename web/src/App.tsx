import "katex/dist/katex.min.css";
import { useEffect, useState } from "react";
import { InlineMath, BlockMath } from "react-katex";
import { useLive } from "./useLive";
import type { LiveState } from "./types";
import skeletonSim from "./assets/skeleton-sim.jpg";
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

/** Parked follower pose from so101.park.REST, shown until live joints arrive. */
const REST_SAMPLE: Record<string, number> = {
  "shoulder_pan.pos": 1.5,
  "shoulder_lift.pos": -104,
  "elbow_flex.pos": 96.8,
  "wrist_flex.pos": 73.1,
  "wrist_roll.pos": 0.4,
  "gripper.pos": 42.8,
};

type Theme = "light" | "dark";

export default function App() {
  const { state, connected } = useLive();
  const [theme, setTheme] = useState<Theme>(() => {
    const fromClass = document.documentElement.classList.contains("dark");
    return fromClass ? "dark" : "light";
  });
  const stages = state.stages ?? Object.keys(STAGE_LABELS).filter((k) => k !== "idle");
  const active = state.stage ?? "idle";

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    window.localStorage.setItem("theme", theme);
  }, [theme]);

  return (
    <div className="app">
      <header className="top">
        <div>
          <p className="brand">SO-101 · LeRobot</p>
          <h1>
            ciclo del <span>resaltador</span>
          </h1>
          <p className="mission">tarea: recoger el resaltador amarillo y dejarlo dentro de la hoja</p>
          <div className="header-tags" aria-label="terminología">
            <span className="header-tag">resaltador</span>
            <span className="header-tag">marcatextos</span>
          </div>
        </div>
        <div className="top-actions">
          <button
            type="button"
            className="theme-toggle"
            onClick={() => setTheme(theme === "light" ? "dark" : "light")}
            aria-label={`cambiar a modo ${theme === "light" ? "oscuro" : "claro"}`}
          >
            {theme === "light" ? "dark" : "light"}
          </button>
          <div className={`pill ${connected ? "on" : "off"}`}>
            {connected ? "en vivo" : "sin socket"}
            {state.demo ? " · demo" : ""}
          </div>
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

      <main className="monitor">
        <section className="panel photo-panel">
          <h2>foto real <span className="dim">640×480</span></h2>
          <div className="frame">
            {state.photo_jpeg ? (
              <img src={`data:image/jpeg;base64,${state.photo_jpeg}`} alt="foto anotada" />
            ) : (
              <Blueprint />
            )}
          </div>
        </section>

        <section className="panel sim-panel">
          <h2>MuJoCo <span className="dim">640×480</span></h2>
          <div className="frame">
            {state.sim_jpeg ? (
              <img src={`data:image/jpeg;base64,${state.sim_jpeg}`} alt="render del gemelo" />
            ) : (
              <SkeletonShot
                src={skeletonSim}
                alt="muestra del gemelo MuJoCo"
                caption="render MuJoCo"
              />
            )}
          </div>
        </section>

        <div className="side">
          <section className="panel formula-panel formula">
            <h2>fórmula de la etapa</h2>
            <Formula state={state} />
          </section>

          <section className="panel map-panel">
            <h2>mapa de la mesa</h2>
            <p className="map-lead">Vista cenital, en metros. La pinza agarra el resaltador y lo deja dentro de la hoja.</p>
            <MapSvg state={state} />
          </section>
        </div>

        <section className="panel joints-panel">
          <h2>articulaciones</h2>
          <Joints state={state} />
          <EaseCurve s={state.s ?? 0} />
        </section>
      </main>
    </div>
  );
}

function Blueprint() {
  return (
    <figure className="skeleton plano">
      <svg viewBox="0 0 360 270" className="blueprint" preserveAspectRatio="xMidYMid meet" role="img" aria-label="plano cenital de la hoja y el resaltador">
        <defs>
          <pattern id="bp-grid" width="18" height="18" patternUnits="userSpaceOnUse">
            <path d="M 18 0 L 0 0 0 18" className="bp-grid" />
          </pattern>
        </defs>
        <rect width="360" height="270" className="bp-sheet" />
        <rect width="360" height="270" fill="url(#bp-grid)" />
        <text x="16" y="22" className="bp-label">cenital · índice 0</text>
        <rect x="108" y="62" width="148" height="112" className="bp-paper" />
        <text x="116" y="78" className="bp-label">hoja</text>
        <g transform="rotate(24 286 108)">
          <rect x="274" y="72" width="20" height="86" rx="3" className="bp-pen" />
          <rect x="274" y="72" width="20" height="12" className="bp-pen-cap" />
        </g>
        <text x="248" y="196" className="bp-label">resaltador</text>
        <g className="bp-arm">
          <circle cx="182" cy="36" r="9" />
          <line x1="182" y1="36" x2="154" y2="86" />
          <circle cx="154" cy="86" r="4" />
          <line x1="154" y1="86" x2="196" y2="124" />
          <circle cx="196" cy="124" r="3.5" />
        </g>
        <line x1="108" y1="192" x2="256" y2="192" className="bp-dim" />
        <text x="162" y="208" className="bp-label">21 cm</text>
      </svg>
      <figcaption>plano · cámara 0</figcaption>
    </figure>
  );
}

function SkeletonShot({
  src,
  alt,
  caption,
}: {
  src: string;
  alt: string;
  caption: string;
}) {
  return (
    <figure className="skeleton">
      <img src={src} alt={alt} />
      <figcaption>{caption}</figcaption>
    </figure>
  );
}

function MapKey() {
  return (
    <ul className="map-key" aria-label="leyenda del mapa">
      <li><i className="swatch sheet" /> hoja</li>
      <li><i className="swatch pen" /> resaltador</li>
      <li><i className="swatch pick" /> dónde agarra</li>
      <li><i className="swatch drop" /> dónde suelta</li>
      <li><i className="swatch tip" /> punta de la pinza</li>
    </ul>
  );
}

function MapSvg({ state }: { state: LiveState }) {
  const paper = state.paper_xy;
  const half = state.paper_half ?? [0.105, 0.075];
  if (!paper) {
    return (
      <div className="map-block">
        <svg viewBox="0 0 320 200" className="map" role="img" aria-label="mapa de muestra de la mesa">
          <rect width="320" height="200" className="desk" />
          <rect x="28" y="72" width="128" height="92" className="paper" />
          <text x="36" y="88" className="map-label">hoja</text>
          <g className="arm-trace">
            <circle cx="168" cy="16" r="5" className="arm-joint" />
            <line x1="168" y1="16" x2="196" y2="48" />
            <circle cx="196" cy="48" r="3.5" className="arm-joint" />
            <line x1="196" y1="48" x2="168" y2="78" />
          </g>
          <circle cx="168" cy="78" r="4.5" className="dot tip" />
          <text x="178" y="74" className="map-label">pinza</text>
          <g transform="rotate(16 250 108)">
            <rect x="240" y="74" width="16" height="68" rx="3" className="marker" />
            <rect x="240" y="74" width="16" height="12" className="pen-cap" />
          </g>
          <text x="214" y="162" className="map-label">resaltador</text>
          <circle cx="252" cy="96" r="5" className="dot pick" />
          <text x="262" y="100" className="map-label">agarra</text>
          <circle cx="92" cy="124" r="5" className="dot drop" />
          <text x="102" y="128" className="map-label">suelta</text>
        </svg>
        <MapKey />
      </div>
    );
  }

  const pad = 0.04;
  const minX = paper[0] - half[0] - pad;
  const maxX = paper[0] + half[0] + pad;
  const minY = paper[1] - half[1] - pad;
  const maxY = paper[1] + half[1] + pad;
  const w = maxX - minX;
  const h = maxY - minY;
  const sx = (x: number) => 8 + ((x - minX) / w) * 304;
  const sy = (y: number) => 8 + ((maxY - y) / h) * 184;

  const corners = state.marker_corners ?? [];
  const pick = state.plan?.pick_xy;
  const drop = state.plan?.drop_xy;
  const tip = state.tip_xy;
  const marker = state.marker_xy;

  return (
    <div className="map-block">
      <svg viewBox="0 0 320 200" className="map" role="img" aria-label="mapa de la mesa">
        <rect width="320" height="200" className="desk" />
        <rect
          x={sx(paper[0] - half[0])}
          y={sy(paper[1] + half[1])}
          width={(2 * half[0]) / w * 304}
          height={(2 * half[1]) / h * 184}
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
        {tip && (
          <>
            <line x1="160" y1="8" x2={sx(tip[0])} y2={sy(tip[1])} className="arm-trace" />
            <circle cx={sx(tip[0])} cy={sy(tip[1])} r="4" className="dot tip" />
          </>
        )}
      </svg>
      <MapKey />
    </div>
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
          {state.inside ? "todo el resaltador está dentro" : "alguna esquina queda fuera"}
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
      <BlockMath math={String.raw`\begin{bmatrix}x\\y\\1\end{bmatrix}\propto H\begin{bmatrix}u\\v\\1\end{bmatrix}`} />
      <p className="muted">muestra · homografía de la etapa</p>
    </div>
  );
}

function Joints({ state }: { state: LiveState }) {
  const joints = state.joints;
  if (!joints) {
    return (
      <div>
        <JointBars joints={REST_SAMPLE} sample />
        <p className="muted skeleton-note">muestra · pose de reposo del follower</p>
      </div>
    );
  }
  return <JointBars joints={joints} />;
}

function JointBars({ joints, sample = false }: { joints: Record<string, number>; sample?: boolean }) {
  return (
    <div className={sample ? "bars sample" : "bars"}>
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
