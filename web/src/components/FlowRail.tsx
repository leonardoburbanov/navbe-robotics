import { Check } from "lucide-react";

import { cn } from "@/lib/utils";

export type FlowItem = {
  id: string;
  label: string;
  hint: string;
  done: boolean;
  onOpen?: () => void;
};

/** Ordered pipeline rail: the first unfinished step is marked as current, with the next action named below. */
export function FlowRail({ steps }: { steps: FlowItem[] }) {
  const currentIdx = steps.findIndex((step) => !step.done);
  const current = currentIdx === -1 ? null : steps[currentIdx];

  return (
    <nav aria-label="flujo de trabajo" className="space-y-3 rounded-md border border-border bg-card p-3">
      <ol className="grid gap-2 sm:grid-cols-3 lg:grid-cols-6">
        {steps.map((step, idx) => {
          const state = step.done ? "done" : idx === currentIdx ? "current" : "pending";
          return (
            <li key={step.id}>
              <button
                type="button"
                onClick={step.onOpen}
                disabled={!step.onOpen}
                aria-current={state === "current" ? "step" : undefined}
                className={cn(
                  "flex w-full items-start gap-2 rounded-md border px-2.5 py-2 text-left font-mono text-xs transition-colors disabled:cursor-default",
                  state === "done" && "border-ok/40 bg-ok/10 text-ok",
                  state === "current" && "border-accent bg-accent/10 text-accent",
                  state === "pending" && "border-border bg-background/60 text-muted-foreground",
                )}
              >
                <span
                  className={cn(
                    "flex h-5 w-5 shrink-0 items-center justify-center rounded-full border text-[10px]",
                    state === "done" ? "border-ok bg-ok text-background" : "border-current",
                  )}
                >
                  {state === "done" ? <Check className="h-3 w-3" /> : idx + 1}
                </span>
                <span className="space-y-0.5">
                  <span className="block font-semibold">{step.label}</span>
                  <span className="block text-[10px] opacity-80">
                    {state === "done" ? "Listo" : state === "current" ? "Ahora" : "Pendiente"}
                  </span>
                </span>
              </button>
            </li>
          );
        })}
      </ol>
      <p className="font-mono text-xs text-muted-foreground">
        {current ? (
          <>
            Siguiente: <strong className="text-foreground">{current.label}</strong> · {current.hint}
          </>
        ) : (
          "Flujo completo. Puedes volver a Generar datos o Entrenar cuando tengas nuevos ensayos reales."
        )}
      </p>
    </nav>
  );
}
