# SO-101 Marker Watch Cycle

Control local para SO-101 que observa una hoja blanca con una camara cenital, decide si el marcador amarillo esta dentro o fuera, y ejecuta una trayectoria suave para devolverlo dentro de la hoja cuando corresponde.

---

## What This Repository Includes

| Component | Purpose |
| --- | --- |
| Python cycle (`so101/`) | Camera capture, homography mapping, geometric inside/outside check, robot motion playback |
| MuJoCo twin (`Simulation/SO101/`) | Visual twin used to plan and render the movement |
| Live viewer (`web/`) | React + Vite UI showing real photo, MuJoCo render, XY map, formulas and stages |
| Local run artifacts (`data/`, ignored by git) | Calibration, grasp pose, and recorded trials |

---

## Architecture

```mermaid
flowchart LR
  overheadCam[OverheadCameraIndex0] --> watchCycle[so101.watch]
  followerRobot[SO101FollowerCOM4] --> watchCycle
  watchCycle --> tableMap[so101.table]
  tableMap --> twin[MuJoCoTwin]
  twin --> motionPlan[so101.motion]
  watchCycle --> vlm[OpenRouterVLM]
  vlm --> decision[TaskDecision]
  decision --> motionPlan
  motionPlan --> followerRobot
  watchCycle --> liveBus[so101.liveWs8765]
  liveBus --> webViewer[ViteReactViewer5173]
```

---

## Prerequisites

| Requirement | Notes |
| --- | --- |
| Windows | Project is configured and tested on Windows |
| Python 3.13 | Defined in `.python-version` |
| [uv](https://docs.astral.sh/uv/) | Python package and environment manager |
| Node.js + [pnpm](https://pnpm.io/) | Frontend viewer |
| Follower arm on `COM4` | Required for `so101.watch`, `so101.park`, `so101.calibrate` |
| Leader arm on `COM3` | Required only for `so101.teach` |
| Overhead camera at index `0` | Index `1` was OBS virtual camera in this setup |
| OpenRouter API key | Required for real cycle task decision |

---

## Quick Start

### 1) Install dependencies

From repository root:

```bash
uv sync
```

Install frontend dependencies:

```bash
cd web
pnpm install
cd ..
```

### 2) Configure environment

Create `.env` from `.env.example` in repository root:

```text
OPENROUTER_API_KEY=your_key_here
```

### 3) One-time robot setup

Run calibration and teach grasp once (or when hardware/camera setup changes):

```bash
uv run python -m so101.calibrate
uv run python -m so101.teach
```

What these commands generate:

- `data/table_calib.npz`: camera-to-table homography and table height.
- `data/grasp_pose.json`: operator-provided grasp seed pose.

### 4) Run the live cycle

Terminal A (backend cycle + websocket):

```bash
uv run python -m so101.watch
```

Terminal B (viewer):

```bash
cd web
pnpm dev
```

Open:

- Viewer: [http://127.0.0.1:5173/](http://127.0.0.1:5173/)
- Live state API: [http://127.0.0.1:8765/state](http://127.0.0.1:8765/state)
- WebSocket feed: `ws://127.0.0.1:8765/ws`

### 5) Demo mode (no camera, no servos)

Replay the newest trial:

```bash
uv run python -m so101.watch --demo
```

### 6) Park robot safely

```bash
uv run python -m so101.park
```

---

## Command Reference

| Command | Purpose |
| --- | --- |
| `uv run python -m so101.calibrate` | Capture 4 physical corners + 4 pixel clicks and save homography |
| `uv run python -m so101.teach` | Save grasp seed pose using leader arm |
| `uv run python -m so101.watch` | Run full live cycle (camera + VLM + motion + websocket) |
| `uv run python -m so101.watch --demo` | Replay latest saved trajectory without hardware |
| `uv run python -m so101.park` | Move follower to rest pose and release torque |

---

## Repository Structure

```text
robotics-le-robot-so-101/
├── .env.example
├── .python-version
├── pyproject.toml
├── uv.lock
├── LICENSE
├── README.md
├── .github/
│   └── CODEOWNERS
├── so101/
│   ├── calibrate.py
│   ├── live.py
│   ├── motion.py
│   ├── park.py
│   ├── paths.py
│   ├── see.py
│   ├── table.py
│   ├── teach.py
│   └── watch.py
├── Simulation/
│   └── SO101/
│       ├── scene.xml
│       ├── so101_new_calib.xml
│       ├── so101_new_calib.urdf
│       ├── joints_properties.xml
│       └── assets/
├── web/
│   ├── index.html
│   ├── package.json
│   ├── pnpm-lock.yaml
│   ├── vite.config.ts
│   ├── public/
│   │   └── favicon.svg
│   └── src/
│       ├── App.tsx
│       ├── App.css
│       ├── index.css
│       ├── main.tsx
│       ├── types.ts
│       ├── useLive.ts
│       └── react-katex.d.ts
└── data/                      # Local runtime artifacts (gitignored)
    ├── table_calib.npz
    ├── grasp_pose.json
    └── trials/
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
- If port `8765` is busy, close previous `so101.watch` processes first.
- If marker detection fails repeatedly, verify camera index and lighting before retrying.
