/** Robot job currently owned by navbe.serve. */
export type JobState = {
  name: string | null;
  status: "idle" | "running";
  error: string | null;
};

/** One prompt the calibration job is waiting on. keys are the actions the panel may send. */
export type CalibPrompt = {
  prompt: string;
  keys: string[];
  photo_jpeg: string | null;
};

/** Result of one marker check: geometry first, then the model's sentence if it is outside. */
export type VisionResult = {
  inside: boolean;
  model: string;
  photo_jpeg: string;
  choice: { marker_inside?: boolean; task?: string } | null;
  map: string | null;
};

/** MuJoCo-to-hardware alignment check returned by GET /status. */
export type SimAlignment = {
  ok: boolean;
  issues: string[];
};

/** Disk-backed setup progress reported by GET /status. */
export type SetupStatus = {
  openrouter: boolean;
  profile: boolean;
  calib: boolean;
  tips: boolean;
  grasp: boolean;
  policy?: boolean;
  sim_aligned?: SimAlignment;
  model: string;
  leader_port: string;
  follower_port: string;
};

/** Data source for BC policy training. */
export type PolicySource = "synth" | "real" | "hybrid";

/** Execution mode in Arena. */
export type ArenaMode = "ik" | "policy";

/** One parallel MuJoCo simulation card in the Train tab. */
export type TrainEnv = {
  id: number;
  status: "planeando" | "corriendo" | "ok" | "fallo";
  detail: string;
  jpeg: string;
};

/** Aggregate outcome of the parallel MuJoCo rollouts. */
export type TrainState = {
  envs: TrainEnv[];
  result: {
    attempts: number;
    successes: number;
    failures: number;
    last_ok_jpeg: string;
    last_ok_label: string;
  };
};

/** Saved policy training metadata returned by GET /synth/summary. */
export type PolicyMeta = {
  source?: PolicySource;
  episodes_used: number;
  synth_episodes?: number;
  real_episodes?: number;
  frames_used: number;
  epochs: number;
  final_loss: number;
  final_val_loss?: number;
  loss_history: number[];
  val_loss_history?: number[];
  device: string;
  trained_at: string;
};

/** Disk-backed synthetic + real dataset summary from GET /synth/summary. */
export type SynthSummary = {
  episodes: number;
  frames: number;
  real_episodes?: number;
  real_frames?: number;
  poses: { x: number; y: number; yaw_deg: number }[];
  policy: PolicyMeta | null;
};

/** Live PyTorch BC training progress published under policy_train. */
export type PolicyTrainState = {
  status: "running" | "done";
  source?: PolicySource;
  epoch: number;
  epochs: number;
  loss: number | null;
  val_loss?: number | null;
  loss_history: number[];
  val_loss_history?: number[];
  device: string;
  episodes_used: number;
  synth_episodes?: number;
  real_episodes?: number;
  frames_used: number;
};

/** Live leader vs follower comparison published by teach.mirror. */
export type MirrorState = {
  leader: Record<string, number>;
  follower: Record<string, number>;
  delta: Record<string, number>;
  tip_xyz: number[];
};

/** Saved joint offsets and gripper thresholds from GET /profile. */
export type RobotProfile = {
  joint_offsets_deg: Record<string, number>;
  gripper_hold: number;
  gripper_open?: number;
  sim_aligned?: SimAlignment;
};

/** Summary of the most recent Arena trial for retraining feedback. */
export type LastTrial = {
  id: string;
  mode: ArenaMode;
  covered: boolean;
  approved: boolean;
};

/** Live closed-loop neural policy evaluation published under policy_eval. */
export type PolicyEvalState = {
  status: "running" | "ok" | "fallo";
  step: number;
  n_steps: number;
  jpeg: string;
  covered: boolean;
  lift_cm: number;
  marker_pose?: { x: number; y: number; yaw_deg: number };
};

/** Console screen, also the URL hash. */
export type View =
  | "journey"
  | "calibrate"
  | "vision"
  | "settings"
  | "sim"
  | "data"
  | "train"
  | "eval"
  | "monitor"
  | "experiments"
  | "health";

/** configs/robots/<id>.yaml, from GET /robots/{id}/spec. */
export type RobotSpec = {
  id: string;
  name: string;
  urdf: string;
  joints: string[];
  rest: Record<string, number>;
  follower: { port: string };
  leader: { port: string };
  joint_help: Record<string, { name: string; what: string }>;
  gripper_urdf_rad: [number, number];
};

/** Progress computed by the server, from GET /robots/{id}/pipeline. */
export type Pipeline = {
  setup: Record<"openrouter" | "profile" | "calib" | "tips" | "grasp", boolean>;
  episodes: { usable: number; real: number };
  steps: { id: string; label: string; hint: string; done: boolean; view: View }[];
};

/** Live readings from the in-motion monitors. */
export type HealthState = {
  fault: string | null;
  time?: string;
  hottest_joint?: string;
  temp_c?: number;
  tracking_error_deg?: number;
};

/** One preflight check from GET /health/preflight. */
export type Check = { name: string; ok: boolean; detail: string; blocking: boolean };

/** One finished job from GET /jobs/history. */
export type JobRecord = {
  id: string;
  name: string;
  started: string;
  seconds: number;
  status: "ok" | "failed" | "cancelled";
  error: string | null;
};

/** The parts of a run manifest the Experiments view shows. */
export type Experiment = {
  id: string;
  created: string;
  code: { commit: string | null; uncommitted_changes: boolean };
  config: { name: string; seed: number };
  data: { successful_episodes: number; attempted: number };
  evaluation: Record<string, { episodes: number; successes: number; success_rate: number; ci95: [number, number] }>;
};

/** Live state pushed by navbe.live, navbe.watch and navbe.serve. */
export type LiveState = {
  stage?: string;
  message?: string;
  stages?: string[];
  photo_jpeg?: string;
  sim_jpeg?: string;
  marker_xy?: number[];
  paper_xy?: number[];
  paper_half?: number[];
  yaw_deg?: number;
  pixel_xy?: number[];
  H?: number[][];
  marker_corners?: number[][];
  tip_xy?: number[];
  inside?: boolean;
  map?: string;
  choice?: { marker_inside?: boolean; task?: string };
  plan?: {
    pick_xy?: number[];
    drop_xy?: number[];
    drop_offset?: number[];
    segments?: { name: string; start: number; end: number; seconds: number }[];
    lam?: number;
  };
  n_frames?: number;
  frame_i?: number;
  seconds?: number;
  s?: number;
  joints?: Record<string, number>;
  segment?: string;
  demo?: boolean;
  trial?: string;
  mode?: ArenaMode;
  last_trial?: LastTrial;
  mirror?: MirrorState;
  job?: JobState;
  calib?: CalibPrompt | null;
  vision?: VisionResult;
  train?: TrainState;
  policy_train?: PolicyTrainState;
  policy_eval?: PolicyEvalState;
  health?: HealthState;
};
