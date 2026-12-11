import "katex/dist/katex.min.css";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  Boxes,
  Brain,
  Compass,
  Database,
  FlaskConical,
  Gamepad2,
  HeartPulse,
  Menu,
  Moon,
  Power,
  Square,
  Sun,
  TriangleAlert,
} from "lucide-react";

import { FlowRail } from "@/components/FlowRail";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Sheet, SheetContent, SheetHeader, SheetTitle, SheetTrigger } from "@/components/ui/sheet";
import { Toaster } from "@/components/ui/sonner";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { apiCall } from "@/lib/api";
import { botToast } from "@/lib/botToast";
import { RobotContext } from "@/lib/robot";
import { useAction } from "@/lib/useAction";
import { useApi } from "@/lib/useApi";
import type { ArenaMode, Pipeline, RobotSpec, SetupStatus, View } from "@/types";
import { Calibrate } from "@/views/Calibrate";
import { Data } from "@/views/Data";
import { EvalSim } from "@/views/EvalSim";
import { Experiments } from "@/views/Experiments";
import { Health } from "@/views/Health";
import { Journey } from "@/views/Journey";
import { Monitor } from "@/views/Monitor";
import { Settings } from "@/views/Settings";
import { Sim } from "@/views/Sim";
import { Train } from "@/views/Train";
import { Vision } from "@/views/Vision";
import { useLive } from "./useLive";

type Theme = "light" | "dark";

/** The main navigation follows the pipeline. A section with several screens shows a second row. */
const SECTIONS: { label: string; icon: typeof Compass; views: [View, string][] }[] = [
  {
    label: "Onboarding",
    icon: Compass,
    views: [
      ["journey", "Misiones"],
      ["calibrate", "Taller"],
      ["vision", "Ojo IA"],
      ["settings", "Ajustes"],
    ],
  },
  { label: "Sim", icon: Boxes, views: [["sim", "Sim"]] },
  { label: "Datos", icon: Database, views: [["data", "Datos"]] },
  { label: "Entrenamiento", icon: Brain, views: [["train", "Entrenamiento"]] },
  {
    label: "Evaluación",
    icon: Gamepad2,
    views: [
      ["eval", "En simulación"],
      ["monitor", "Arena real"],
    ],
  },
  { label: "Experimentos", icon: FlaskConical, views: [["experiments", "Experimentos"]] },
  { label: "Salud", icon: HeartPulse, views: [["health", "Salud"]] },
];

/** Screens that belong to the data → train → evaluate loop show the progress rail. */
const RAIL_VIEWS: View[] = ["sim", "data", "train", "eval", "monitor"];

const sectionOf = (view: View) => SECTIONS.find((s) => s.views.some(([id]) => id === view));

/** Read the screen from the URL hash so refresh and bookmarks land on the same tab. */
function readView(): View {
  const hash = window.location.hash.replace("#", "") as View;
  return sectionOf(hash) ? hash : "journey";
}

export default function App() {
  const { state, connected } = useLive();
  const { run } = useAction();
  const [view, setView] = useState<View>(readView);
  const [arenaMode, setArenaMode] = useState<ArenaMode>("ik");
  const [menuOpen, setMenuOpen] = useState(false);
  const [robotId, setRobotId] = useState(() => window.localStorage.getItem("robot") ?? "so101");
  const [theme, setTheme] = useState<Theme>(() =>
    document.documentElement.classList.contains("dark") ? "dark" : "light",
  );

  // Progress is read again whenever a job starts or ends.
  const progressKey = `${connected}-${state.job?.status}`;
  const { data: robots } = useApi<{ id: string; name: string }[]>(connected ? "/robots" : null);
  const { data: spec } = useApi<RobotSpec>(connected ? `/robots/${robotId}/spec` : null);
  const status = useApi<SetupStatus>(connected ? "/status" : null, progressKey);
  const pipeline = useApi<Pipeline>(connected ? `/robots/${robotId}/pipeline` : null, progressKey);

  const { refresh: refreshStatus } = status;
  const { refresh: refreshPipeline } = pipeline;
  const refresh = useCallback(() => {
    refreshStatus();
    refreshPipeline();
  }, [refreshStatus, refreshPipeline]);

  const prevJobRef = useRef<string | null>(null);
  const prevConnectedRef = useRef<boolean | null>(null);

  useEffect(() => {
    const onHash = () => setView(readView());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    window.localStorage.setItem("theme", theme);
  }, [theme]);

  useEffect(() => {
    window.localStorage.setItem("robot", robotId);
  }, [robotId]);

  // Bot alerts when the live WebSocket connects or drops.
  useEffect(() => {
    if (prevConnectedRef.current === null) {
      prevConnectedRef.current = connected;
      return;
    }
    if (connected && !prevConnectedRef.current) {
      botToast.success("Navbe Robotics en línea", "Socket en vivo activo en 127.0.0.1:8765");
    } else if (!connected && prevConnectedRef.current) {
      botToast.warning("Conexión perdida con la consola", "Reintentando conectar con navbe.serve…");
    }
    prevConnectedRef.current = connected;
  }, [connected]);

  // Bot alerts when a backend robot job finishes or errors.
  useEffect(() => {
    const runningName = state.job?.status === "running" ? state.job.name : null;
    const prevName = prevJobRef.current;
    if (prevName && !runningName) {
      if (state.job?.error) botToast.error(`Paso ${prevName} detenido`, state.job.error);
      else botToast.success(`Misión ${prevName} completada`);
    }
    prevJobRef.current = runningName;
  }, [state.job]);

  const go = (next: View) => {
    window.location.hash = next;
    setMenuOpen(false);
  };

  const section = sectionOf(view) ?? SECTIONS[0];
  const setup = pipeline.data?.setup;
  const setupDone = setup ? Object.values(setup).filter(Boolean).length : 0;
  const hasPolicy = Boolean(pipeline.data?.steps.find((s) => s.id === "train")?.done);

  return (
    <RobotContext.Provider value={spec}>
      <div className="mx-auto flex min-h-screen max-w-[1180px] flex-col gap-5 px-4 py-5 md:px-6">
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-border pb-4">
          <div className="space-y-1">
            <div className="flex flex-wrap items-center gap-2 font-mono text-xs text-muted-foreground">
              <span className="inline-block h-2 w-2 rounded-full bg-cyan" />
              <span className="text-foreground">Navbe Robotics</span>
              <span aria-hidden="true">/</span>
              <span className="text-soft">LVL {setupDone}/5</span>
            </div>
            <h1 className="text-2xl font-bold tracking-tight md:text-3xl">
              Navbe <span className="navbe-grad-text">Robots</span>
            </h1>
            <p className="text-sm text-muted-foreground">
              Del onboarding a la mesa: simula, entrena, evalúa y vigila cada robot.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {robots && (
              <select
                aria-label="robot activo"
                value={robotId}
                onChange={(e) => setRobotId(e.target.value)}
                className="h-8 rounded-md border border-border bg-card px-2 font-mono text-xs"
              >
                {robots.map((r) => (
                  <option key={r.id} value={r.id}>
                    {r.name}
                  </option>
                ))}
              </select>
            )}
            {connected && state.job?.status === "running" && (
              <Button
                variant="destructive"
                size="sm"
                onClick={() =>
                  void run(() => apiCall("POST", "/jobs/stop"), { success: `Deteniendo ${state.job?.name}` })
                }
              >
                <Square className="mr-1.5 h-3.5 w-3.5" />
                Detener {state.job.name}
              </Button>
            )}
            {connected && (
              <Button
                variant="outline"
                size="sm"
                title="Cerrar limpiamente el servidor Python (navbe.serve)"
                onClick={() =>
                  void run(() => apiCall("POST", "/shutdown"), {
                    success: "Apagando servidor backend",
                    description: "Puertos serie y socket liberados.",
                  })
                }
              >
                <Power className="mr-1.5 h-3.5 w-3.5" />
                Apagar API
              </Button>
            )}
            <Badge variant={connected ? "outline" : "secondary"} className={connected ? "border-ok/50 text-ok" : ""}>
              <span
                className={`mr-1.5 inline-block h-2 w-2 rounded-full ${connected ? "bg-ok" : "bg-muted-foreground"}`}
              />
              {connected ? "online" : "offline"}
              {state.demo ? " · demo" : ""}
            </Badge>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setTheme(theme === "light" ? "dark" : "light")}
              aria-label={`cambiar a modo ${theme === "light" ? "oscuro" : "claro"}`}
            >
              {theme === "light" ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
            </Button>
          </div>
        </header>

        <nav className="hidden md:block" aria-label="secciones">
          <Tabs value={section.label} onValueChange={(label) => go(SECTIONS.find((s) => s.label === label)!.views[0][0])}>
            <TabsList className="border border-border bg-secondary">
              {SECTIONS.map(({ label, icon: Icon }) => (
                <TabsTrigger key={label} value={label} className="gap-1.5">
                  <Icon className="h-3.5 w-3.5" />
                  {label}
                </TabsTrigger>
              ))}
            </TabsList>
          </Tabs>
        </nav>

        <div className="flex items-center justify-between md:hidden">
          <p className="font-mono text-xs uppercase tracking-wide text-soft">{section.label}</p>
          <Sheet open={menuOpen} onOpenChange={setMenuOpen}>
            <SheetTrigger asChild>
              <Button variant="outline" size="sm" className="border-callline">
                <Menu className="mr-1.5 h-4 w-4" />
                Menú
              </Button>
            </SheetTrigger>
            <SheetContent side="left">
              <SheetHeader>
                <SheetTitle>Navbe Robotics</SheetTitle>
              </SheetHeader>
              <ul className="flex flex-col gap-1 px-4">
                {SECTIONS.map(({ label, icon: Icon, views }) => (
                  <li key={label}>
                    <Button
                      variant={label === section.label ? "secondary" : "ghost"}
                      className="w-full justify-start gap-2"
                      onClick={() => go(views[0][0])}
                    >
                      <Icon className="h-4 w-4" />
                      {label}
                    </Button>
                  </li>
                ))}
              </ul>
            </SheetContent>
          </Sheet>
        </div>

        {section.views.length > 1 && (
          <nav className="flex flex-wrap gap-1.5" aria-label={section.label}>
            {section.views.map(([id, label]) => (
              <Button
                key={id}
                size="sm"
                variant={id === view ? "secondary" : "ghost"}
                aria-current={id === view ? "page" : undefined}
                onClick={() => go(id)}
              >
                {label}
              </Button>
            ))}
          </nav>
        )}

        {state.health?.fault && view !== "health" && (
          <button
            type="button"
            role="alert"
            onClick={() => go("health")}
            className="flex items-center gap-2 rounded-md border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-left text-sm"
          >
            <TriangleAlert className="h-4 w-4 shrink-0 text-rose-400" />
            El brazo se detuvo a las {state.health.time}: {state.health.fault}
          </button>
        )}

        <main className="grid gap-4">
          {RAIL_VIEWS.includes(view) && pipeline.data && (
            <FlowRail steps={pipeline.data.steps.map((s) => ({ ...s, onOpen: () => go(s.view) }))} />
          )}
          {view === "journey" && (
            <Journey
              status={status.data}
              setup={setup}
              connected={connected}
              joints={state.joints}
              photo={state.photo_jpeg}
              job={state.job}
              onNavigate={go}
            />
          )}
          {view === "calibrate" && <Calibrate state={state} connected={connected} status={status.data} />}
          {view === "vision" && <Vision state={state} connected={connected} />}
          {view === "settings" && <Settings onSaved={refresh} />}
          {view === "sim" && <Sim state={state} connected={connected} />}
          {view === "data" && <Data state={state} connected={connected} />}
          {view === "train" && <Train state={state} connected={connected} />}
          {view === "eval" && (
            <EvalSim
              state={state}
              connected={connected}
              hasPolicy={hasPolicy}
              onPromoteToArena={() => {
                setArenaMode("policy");
                go("monitor");
              }}
            />
          )}
          {view === "monitor" && (
            <Monitor
              state={state}
              connected={connected}
              status={status.data}
              hasPolicy={hasPolicy}
              mode={arenaMode}
              onModeChange={setArenaMode}
              onNavigate={go}
            />
          )}
          {view === "experiments" && <Experiments connected={connected} />}
          {view === "health" && <Health state={state} connected={connected} />}
        </main>

        <Toaster theme={theme} />
      </div>
    </RobotContext.Provider>
  );
}
