# SO-101 · ciclo del marcador

Vigila una hoja blanca con un marcador amarillo. Si el marcador está fuera, el follower lo devuelve. Un visor Vite muestra la foto, el gemelo MuJoCo y las fórmulas en vivo.

## Requisitos

- Python 3.13, [uv](https://docs.astral.sh/uv/)
- Node.js y [pnpm](https://pnpm.io/)
- Windows: follower en `COM4`, leader en `COM3`, cámara cenital en el índice `1`

## Instalación

```bash
uv sync
```

Crea un `.env` en la raíz (solo hace falta para el ciclo real):

```text
OPENROUTER_API_KEY=...
```

Visor:

```bash
cd web
pnpm install
```

## Una vez: calibrar y guardar el agarre

```bash
uv run python -m so101.calibrate
uv run python -m so101.teach
```

- `calibrate` — toca las cuatro esquinas de la hoja con la punta y haz clic en las mismas en la foto. Guarda `data/table_calib.npz`.
- `teach` — mueve el leader hasta un agarre vertical y pulsa Enter. Guarda `data/grasp_pose.json`.

Para aparcar el brazo y soltar torque:

```bash
uv run python -m so101.park
```

## Ciclo + visor

Dos terminales:

```bash
uv run python -m so101.watch
```

```bash
cd web
pnpm dev
```

Abre [http://127.0.0.1:5173/](http://127.0.0.1:5173/). El feed vive en `ws://127.0.0.1:8765/ws`.

Sin cámara ni servos, reproduce el último ensayo:

```bash
uv run python -m so101.watch --demo
```

## Layout

- `so101/` — ciclo actual (cámara, mapa, motion, WebSocket)
- `web/` — visor React
- `Simulation/` — MJCF del brazo
- `data/` — calibración, pose de agarre y trials (local, ignorado por git)
- `archive/` — scripts de exploración; no entran en el ciclo
