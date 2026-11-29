/** Live state pushed by so101.live / so101.watch. */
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
};
