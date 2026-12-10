"""Control panel server: the routes in navbe.api plus the live WebSocket, on one port.

Run with `uv run python -m navbe.serve`. watch.py publishes to the same WebSocket,
so the panel and the monitor share one process.
"""

from __future__ import annotations

from fastapi import FastAPI

from navbe import jobs, live
from navbe.api import ROUTERS, system
from navbe.api.common import stop_active


def _routes(app: FastAPI) -> None:
    """Register the panel routes on the FastAPI app that navbe.live serves."""
    for router in ROUTERS:
        app.include_router(router)


def main() -> None:
    """Serve on 127.0.0.1:8765 with clean Ctrl+C and /shutdown."""
    system.shutdown.clear()
    live.start(configure=_routes)
    print("panel API lista en http://127.0.0.1:8765 · Ctrl+C para salir", flush=True)
    try:
        # Poll with short timeout so Windows delivers KeyboardInterrupt promptly.
        while not system.shutdown.wait(0.3):
            pass
    except KeyboardInterrupt:
        print("\nCerrando consola...", flush=True)
    finally:
        stopped = stop_active()
        if stopped:
            print(f"Deteniendo proceso activo: {stopped}...", flush=True)
        jobs.wait(timeout=4.0)
        live.stop()
        print("Consola cerrada.", flush=True)


if __name__ == "__main__":
    main()
