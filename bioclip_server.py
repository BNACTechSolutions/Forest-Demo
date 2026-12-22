# Old module name, kept so setups that still run "uvicorn bioclip_server:app" (the PM2 box) keep working.
# New setups use ai_server.py directly.
from ai_server import app  # noqa: F401
