"""Entrypoint: launch the Interviewly FastAPI + Gradio server."""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

import logging
import os
import threading
import time
import urllib.error
import urllib.request
import webbrowser

import uvicorn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger(__name__)

HOST = os.getenv("GRADIO_SERVER_NAME") or os.getenv("HOST") or "localhost"
PORT = int(os.getenv("GRADIO_SERVER_PORT") or os.getenv("PORT") or "7860")

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1"}
_TRUTHY = {"1", "true", "yes", "on"}


def _should_auto_open(host: str) -> bool:
    """Decide whether to open a browser, respecting env and headless contexts."""
    if os.getenv("PYTEST_CURRENT_TEST") or os.getenv("CI"):
        return False

    configured = os.getenv("AUTO_OPEN_BROWSER")
    if configured is not None:
        return configured.strip().lower() in _TRUTHY

    return host.lower() in _LOCAL_HOSTS


def _open_when_ready(host: str, port: int) -> None:
    """Poll the health endpoint, then open the app in the default browser once."""
    health_url = f"http://{host}:{port}/health"
    app_url = f"http://{host}:{port}"
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as response:
                if response.status == 200:
                    logger.info("Server ready at %s; opening browser", app_url)
                    webbrowser.open(app_url)
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    logger.warning("Server did not become ready in time; skipping browser open")


def _start_browser_opener(host: str, port: int) -> None:
    """Start a daemon thread that opens the browser once the server responds."""
    threading.Thread(
        target=_open_when_ready,
        args=(host, port),
        name="auto-open-browser",
        daemon=True,
    ).start()


def main() -> None:
    """Run the Interviewly server on localhost:7860 with a single worker."""
    if _should_auto_open(HOST):
        _start_browser_opener(HOST, PORT)
    uvicorn.run("app.main:app", host=HOST, port=PORT, reload=False, workers=1)


if __name__ == "__main__":
    main()
