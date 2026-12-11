import { createContext, useContext } from "react";

import type { RobotSpec } from "@/types";

/** The robot picked in the header. null until the server answers. */
export const RobotContext = createContext<RobotSpec | null>(null);

export const useRobot = () => useContext(RobotContext);

/** Every joint except the gripper, which runs 0..100 instead of degrees. */
export const armJoints = (spec: RobotSpec) => spec.joints.filter((j) => j !== "gripper");
