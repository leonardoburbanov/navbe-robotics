# Navbe Robotics

A local bench for robot models. The first supported arm is the SO-101 (LeRobot). Its task is concrete: pick up the yellow highlighter and leave it fully inside the white sheet.

The same task runs in two worlds:

- **Real:** overhead camera, homography, deterministic geometry, and the follower arm.
- **Simulated:** a MuJoCo digital twin that plans the motion, generates synthetic episodes, and trains a behavior-cloning policy.

---

## What This Repository Includes

| Component | Purpose |
| --- | --- |
| Watch cycle (`navbe/watch.py`, `see.py`, `table.py`, `motion.py`) | Camera capture, homography mapping, inside/outside geometric gate, IK planning in MuJoCo, and replay on the follower |
| Calibration (`navbe/calibrate.py`) | Camera-to-table homography, tilted table plane, per-joint zero-pose offsets, and Z touch-down |
| Teleoperation (`navbe/teach.py`) | Leader-to-follower teleop with live joints and camera, and grasp-pose teaching |
| Synthetic data (`navbe/synth.py`) | 4 seeded `NavbeEnv` scenes with contact physics and domain randomization; every episode saved and labelled success or failure |
| Policy (`navbe/policy.py`) | Behavior-cloning MLP in PyTorch (CUDA when available), evaluated closed-loop in MuJoCo |
| Control panel API (`navbe/serve.py`) | FastAPI jobs (one robot job at a time) plus the live WebSocket |
| MuJoCo twin (`Simulation/SO101/`) | URDF and MJCF model of the arm, the table, the sheet, and the marker |
| Web viewer (`web/`) | React + Vite panel that follows the pipeline: onboarding, sim, data, training, evaluation, experiments, and health |
| Local artifacts (`data/`, gitignored) | Calibration, grasp pose, real trials, synthetic episodes, and the trained policy |

## Task Status

| Stage | Status |
| --- | --- |
| Camera-to-table calibration and table plane | Implemented |
| Geometric inside/outside gate | Implemented |
| LLM task selection between two approved phrases | Implemented |
| MuJoCo IK planning and replay on the real arm | Implemented |
| Leader-follower teleoperation | Implemented |
| Synthetic episode generation in MuJoCo | Implemented |
| Behavior-cloning policy: training and closed-loop evaluation in simulation | Implemented |
| Policy deployment on the real arm | Not yet |
| Measured sim-to-real gap (commanded vs. measured joints, tip error) | Not yet |
| Servo system identification | Not yet |

---

## Architecture

```mermaid
flowchart LR
  subgraph real [Real cycle]
    observe[Overhead camera] --> mapStep[Homography into MuJoCo]
    mapStep --> gate{Marker inside by geometry}
    gate -->|yes| idle[No motion, keep watching]
    gate -->|no| decide[LLM picks an approved phrase]
    decide --> plan[IK plan in MuJoCo]
    plan --> follower[SO-101 follower]
  end
  subgraph sim [Simulation and learning]
    synth[4 parallel MuJoCo scenes] --> episodes[Successful episodes in data/synth]
    episodes --> bc[Behavior-cloning MLP]
    bc --> evalSim[Closed-loop eval in MuJoCo]
  end
  leader[SO-101 leader] -->|teleop| follower
  real --> live[FastAPI + WebSocket :8765]
  sim --> live
  live --> web[Vite panel :5173]
```

---

## Real Cycle: Observe -> Decide -> Act

- **Observe:** the overhead camera (index `0`) takes a photo. `navbe.table` maps the sheet and the highlighter into MuJoCo with the homography and the fitted table plane.
- **Decide:** when geometry says the whole highlighter is inside the sheet, the cycle skips the LLM. Otherwise `navbe.see` sends the photo and the mapped poses to `anthropic/claude-sonnet-4.5` through OpenRouter, constrained to exactly two approved task phrases.
- **Act:** `navbe.motion` solves IK (damped least squares, locked wrist), builds cosine joint tracks, and replays them on MuJoCo and on the follower.
- **Guardrail:** geometry is the safety gate. The LLM selects between approved strings and never produces joint commands.

## Simulation and Learning

- **Simulation:** `navbe.env.NavbeEnv` is a Gymnasium environment, reproducible from a seed. `configs/randomization.yaml` defines the levels `none`, `visual`, `dynamics` (friction, mass, damping, actuator gain, backlash, latency, marker pose noise) and `full`.
- **Synthetic data:** `navbe.synth` runs 4 environments with a scripted expert (`navbe.expert`) that aims the finger pads at the marker. Each episode records its seed, randomization level and whether the marker ended inside the sheet; training only imitates the successful ones.
- **Expert success rate** (200 seeds per level): `none` 79 %, `visual` 82 %, `dynamics` 74 %, `full` 68 %.
- **Data:** synthetic episodes, leader demos and Arena trials go into one LeRobotDataset v3 in `data/dataset/`. Broken recordings (NaN, jumps, impossible angles, too short) are rejected. Training imitates episodes that succeeded, or that you approved. Import older recordings once with `uv run python -m navbe.migrate`.
- **Policy:** `navbe.policy` trains an MLP (5 -> 256 -> 256 -> 256 -> 6) with MSE on normalized data. Input: the marker pose (x, y, sin yaw, cos yaw) and normalized episode time. Output: the 6 joint targets.
- **Evaluation:** the trained policy drives MuJoCo without the IK planner, and success is checked with the same `table.covered()` gate. Experiments report the success rate over many new scenes with a 95 % confidence interval.
- **Runs:** every training saves `runs/<id>/` with its checkpoint and a `manifest.json` (configuration, git commit, library versions, data hash, results).
- **Panel:** the Sim, Datos, Entrenamiento and Evaluación screens show the 2x2 live scenes, XY dataset coverage, the loss curve, and the evaluation rollout. Experimentos lists every run with its success rates.

## Failure Detection

**Before a job starts** the server checks what it needs (arm ports, camera, calibration, API key, a compatible policy) and refuses with the reason. `GET /health/preflight?job=monitor` runs the same checks on demand.

**While the arm moves**, it stops, goes slowly to rest and reports why when:

| Failure | Trigger |
|---|---|
| Stalled or colliding | a joint more than 30° behind its command for 0.2 s (normal runs peak at 26°) |
| Overheating | a servo at 65 °C |
| Servos silent | 5 failed position reads in a row |
| Camera lost | 3 failed frames in a row |
| Erratic policy | commands clipped by the speed limit for a full second |

The policy also refuses to move when the marker is far from every position it trained on. These monitors cover the Arena cycle, not leader teleoperation, where a person is in control.

## Experiments

An experiment is a YAML file: it generates data, trains, evaluates and records a run.

```powershell
uv run python -m navbe run configs/experiments/so101_bc.yaml
```

The same file gives the same data and results on the same machine. Result of `so101_bc` (200 expert episodes without randomization, 161 successful; 100 new scenes per level):

| Tested in | Success | 95 % CI |
|---|---|---|
| Same conditions as training (`none`) | 81 % | 72 to 87 % |
| Everything randomized (`full`) | 72 % | 63 to 80 % |

`so101_bc_smoke.yaml` runs the whole pipeline in half a minute.

### Why the first policy never worked

It scored 0 of 10 with a very low training loss, for two reasons:

1. **The expert was inconsistent.** The marker looks the same turned 180 degrees, and the expert used either wrist angle for similar scenes. The network learned the average of both (56 degrees of wrist error on new scenes, 0.2 after the fix).
2. **The joint positions were an input.** The next command is almost the current position, so the network learned to copy it and the arm barely moved.

## Limitations

- The policy is trained and evaluated only in simulation.
- The policy gets the marker pose from the simulator (privileged state). On the real arm it would come from the homography, with its calibration error.
- The policy uses state, not pixels, so visual randomization does not affect it.
- The policy does not see the joint positions: it is a trajectory conditioned on the marker pose and cannot correct itself mid-motion.
- In simulation, the gripper's lower limit is extended during `mj_step` so the jaw can pinch the 19 mm barrel. This is a known modeling gap.
- Servo gains, mass, and friction are not identified against the real arm yet.
- The homography assumes a flat plane, so objects with height carry parallax error.
- Windows only, with fixed serial ports (`COM4` follower, `COM3` leader).

---

## Models

SO-101 is the model wired up today. Its joints, rest pose, MJCF and USB ports live in `configs/robots/so101.yaml`; other models will add their own file there.

## References

- SO-101 docs (Hugging Face LeRobot): [https://huggingface.co/docs/lerobot/so101](https://huggingface.co/docs/lerobot/so101)
- LeRobot repository: [https://github.com/huggingface/lerobot](https://github.com/huggingface/lerobot)
- SO-ARM hardware repository: [https://github.com/TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)
- LeRobot workflow (record/train): [https://huggingface.co/docs/lerobot/il_robots](https://huggingface.co/docs/lerobot/il_robots)

---

## Prerequisites

| Requirement | Notes |
| --- | --- |
| Windows | Configured and tested on Windows |
| Python 3.13 | Defined in `.python-version` |
| [uv](https://docs.astral.sh/uv/) | Python package and environment manager |
| Node.js + [pnpm](https://pnpm.io/) | Web panel |
| NVIDIA GPU (optional) | PyTorch is pinned to the CUDA 13.4 build; training falls back to CPU |
| Follower arm on `COM4` | Required for the watch cycle, calibration, teleop, and park |
| Leader arm on `COM3` | Required for teleop and grasp teaching |
| Overhead camera at index `0` | Index `1` was the OBS virtual camera in this setup |
| OpenRouter API key | Required for the real cycle's task decision; can be set from the panel |

Synthetic data, policy training, and policy evaluation need no hardware.

---

## Quick Start

### 1) Install dependencies

```bash
uv sync
cd web
pnpm install
cd ..
```

### 2) Configure the environment

Create `.env` from `.env.example`, or set the key later in the panel's Settings view:

```text
OPENROUTER_API_KEY=your_key_here
```

### 3) Start the panel

Terminal A (control panel API + WebSocket):

```bash
uv run python -m navbe.serve
```

Terminal B (web panel):

```bash
cd web
pnpm dev
```

Open [http://127.0.0.1:5173/](http://127.0.0.1:5173/). From there you can calibrate, teleoperate, teach the grasp, check vision, monitor the cycle, generate synthetic data, and train and evaluate the policy.

### 4) Demo mode (no camera, no servos)

Replay the newest real trial:

```bash
uv run python -m navbe.watch --demo
```

---

## Command Reference

| Command | Purpose |
| --- | --- |
| `uv run python -m navbe.serve` | Control panel API and live WebSocket on port `8765` |
| `uv run python -m navbe.calibrate` | Touch the 4 sheet corners with the tip, then click them, and save the homography |
| `uv run python -m navbe.calibrate --clicks` | Redo only the clicks with the saved tips |
| `uv run python -m navbe.calibrate --hover` | Torque-on calibration with 4 table probes |
| `uv run python -m navbe.calibrate --touch-z` | Lower the pad in 2 mm steps until it touches the sheet at 4 corners |
| `uv run python -m navbe.calibrate --zero-pose` | Record per-joint offsets between the CAD zero pose and LeRobot degrees |
| `uv run python -m navbe.teach` | Leader-follower teleop; save the grasp pose on stop |
| `uv run python -m navbe.watch` | Full live cycle (camera + LLM + motion + WebSocket) |
| `uv run python -m navbe.watch --demo` | Replay the latest saved trajectory without hardware |
| `uv run python -m navbe run <experiment.yaml>` | Generate data, train, evaluate and record a run |
| `uv run python -m navbe.migrate` | Import recordings from `data/synth`, `data/demos` and `data/trials` into the dataset |
| `uv run python -m navbe.park` | Move the follower to the rest pose and release torque |

Synthetic generation and policy training and evaluation run from the panel's Train view (`/jobs/train`, `/jobs/policy/train`, `/jobs/policy/eval`).

---

## Repository Structure

```text
navbe-robotics/
├── configs/           # robots, tasks, randomization levels, experiments
├── navbe/
│   ├── api/           # panel routes: system, hardware, learning, robots
│   ├── calibrate.py   # homography, table plane, zero pose, touch-down
│   ├── dataset.py     # the one episode store (LeRobotDataset v3) and its validation
│   ├── env.py         # Gymnasium environment, reproducible from a seed
│   ├── experiments.py # YAML experiment: data, training, evaluation with intervals
│   ├── expert.py      # scripted pick-and-place that generates sim demonstrations
│   ├── health.py      # preflight checks and in-motion monitors
│   ├── hw.py          # the one place that builds the follower and leader
│   ├── migrate.py     # imports recordings made before dataset.py
│   ├── jobs.py        # one job at a time, with ids and history
│   ├── live.py        # FastAPI + WebSocket state bus
│   ├── motion.py      # MuJoCo load, IK, joint tracks, render
│   ├── operator.py    # calibration input from the console or the panel
│   ├── park.py        # rest pose and torque release
│   ├── paths.py
│   ├── policy.py      # behavior-cloning MLP: train and sim eval
│   ├── randomize.py   # domain randomization from configs/randomization.yaml
│   ├── robots.py      # loads and validates configs/robots
│   ├── runs.py        # run folders and their manifest
│   ├── see.py         # camera and LLM task selection
│   ├── serve.py       # control panel server
│   ├── synth.py       # parallel synthetic episodes
│   ├── table.py       # table map, marker detection, inside/outside gate
│   ├── task.py        # where episodes start and what counts as success
│   ├── teach.py       # leader-follower teleop and grasp teaching
│   └── watch.py       # live cycle and demo replay
├── Simulation/SO101/  # scene.xml, MJCF, URDF, meshes
├── web/src/
│   ├── views/         # Calibrate, Journey, Monitor, Vision, Train, Settings
│   └── components/    # RobotViewer (Three.js + URDF), Map, Joints, StageMath, ...
├── runs/              # gitignored: one folder per training run
└── data/              # gitignored: calibration, grasp pose, trials, dataset, policy
```

---

## License

Copyright 2026 Leonardo Burbano.

The source is public under the [PolyForm Noncommercial License 1.0.0](LICENSE). That license does not transfer commercial rights. Copyright stays with the owner.

| Use | Permission |
| --- | --- |
| Read, study, modify, and share for a noncommercial purpose | Allowed |
| Personal research, experiments, hobby projects | Allowed |
| Use by schools, charities, public research, or government | Allowed |
| Sell the software, ship it in a paid product, or any other commercial use | Not allowed without a separate license from the copyright holder |

A commercial use needs written permission from [@leonardoburbanov](https://github.com/leonardoburbanov). This is a source-available license. It is not an OSI open-source license, because those licenses must allow commercial use.

## Contributing

`main` and `develop` only accept pull requests. The repository owner (`@leonardoburbanov`) can bypass that and push directly.

1. Start the branch from `main`.
2. Open one pull request into `develop` and one into `main`.
3. Both need an approving review from `@leonardoburbanov` before they can merge.

```bash
git checkout main
git pull
git checkout -b feat/short-name
```

## Notes

- Run Python commands from repository root, not from `web/`.
- If port `8765` is busy, close previous `navbe.watch` processes first.
- If highlighter detection fails repeatedly, verify camera index and lighting before retrying.
