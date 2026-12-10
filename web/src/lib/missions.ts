import { Compass, Crosshair, Gamepad2, Hand, KeyRound, Play, Sliders } from "lucide-react";

import type { Pipeline, View } from "@/types";

export type Mission = {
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

export type Stage = {
  id: string;
  step: string;
  title: string;
  subtitle: string;
  missions: Mission[];
};

/** The onboarding map. What is done comes from the server's pipeline. */
export function missionStages(setup: Pipeline["setup"] | undefined, teleopTested: boolean): Stage[] {
  return [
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
          done: teleopTested || Boolean(setup?.grasp),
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
          done: Boolean(setup?.grasp),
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
          done: Boolean(setup?.profile),
          target: "calibrate",
          cta: "Ir a zero-pose",
          icon: Sliders,
        },
        {
          id: "hover",
          code: "M04",
          title: "Mapear la mesa (Hover)",
          why: "Marca las 4 esquinas de la hoja y 4 sondas del brazo para convertir píxeles en metros.",
          done: Boolean(setup?.calib),
          target: "calibrate",
          cta: "Ir a hover",
          icon: Compass,
        },
        {
          id: "touch-z",
          code: "M05",
          title: "Medir altura del papel (Touch-Z)",
          why: "Baja la punta hasta rozar la hoja para que el brazo no choque ni se quede corto.",
          done: Boolean(setup?.tips),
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
          done: Boolean(setup?.openrouter),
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
}
