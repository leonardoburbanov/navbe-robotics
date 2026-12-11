"""Panel API routes, one module per area."""

from navbe.api import hardware, learning, robots, system

ROUTERS = (system.router, hardware.router, learning.router, robots.router)
