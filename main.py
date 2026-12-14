import os

import uvicorn


if __name__ == "__main__":
  # Auto-reload is for development only: it watches every project file and restarts
  # the server (and anything running in it, such as an upload) when one changes.
  # Turn it on locally with UVICORN_RELOAD=1.
  reload = os.getenv("UVICORN_RELOAD", "").strip().lower() in ("1", "true", "yes")
  uvicorn.run("app.server.api:app", host="0.0.0.0", port=6000, reload=reload)
