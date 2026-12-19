from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
import webbrowser
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def default_data_directory() -> Path:
    configured = os.getenv("AI_TRANSCRIBER_DATA_DIR")
    if configured:
        return Path(configured).expanduser().resolve()
    legacy = Path(__file__).resolve().parents[3] / "data"
    if (legacy / "web_jobs.sqlite3").is_file() or (legacy / "web_config.json").is_file():
        return legacy
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "AI Transcriber"
    if os.name == "nt":
        return Path(os.getenv("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "AI Transcriber"
    return Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "ai-transcriber"


def open_web(data_dir: Path, port: int, timeout: float = 45) -> str:
    data_dir = data_dir.expanduser().resolve()
    data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{port}"
    instance = sha256(os.fsencode(data_dir)).hexdigest()
    client = build_opener(ProxyHandler({}), _NoRedirect())

    def ready() -> bool:
        try:
            with client.open(f"{url}/api/health", timeout=1) as response:
                state = json.loads(response.read(4096))
        except (HTTPException, URLError, OSError, ValueError):
            return False
        return isinstance(state, dict) and (
            state.get("service"), state.get("ready"), state.get("instance")
        ) == ("ai-transcriber", True, instance)

    if not ready():
        log = data_dir / "web-server.log"
        windows = {}
        if os.name == "nt":
            windows["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        with log.open("ab") as output:
            process = subprocess.Popen(
                [sys.executable, "-m", "ai_transcriber.cli", "web", "--port", str(port)],
                stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                env={**os.environ, "AI_TRANSCRIBER_DATA_DIR": str(data_dir)},
                start_new_session=os.name != "nt",
                **windows,
            )
        deadline = time.monotonic() + timeout
        exited_at = None
        try:
            while not ready():
                now = time.monotonic()
                if process.poll() is not None and exited_at is None:
                    # A second launch can lose the bind or directory lock while
                    # the first server is still starting.
                    exited_at = now
                if now >= deadline or (exited_at is not None and now - exited_at > 3):
                    raise RuntimeError(f"Web server did not start. See {log}")
                time.sleep(0.25)
        except BaseException:
            if process.poll() is None:
                process.terminate()
            raise

    webbrowser.open(url)
    return url


def install_shortcut(directory: Path, data_dir: Path, port: int) -> Path:
    directory = directory.expanduser().resolve()
    args = [
        sys.executable, "-m", "ai_transcriber.cli", "launch",
        "--data-dir", str(data_dir.expanduser().resolve()), "--port", str(port),
    ]
    if sys.platform == "darwin":
        path = directory / "AI Transcriber.command"
        contents = (
            f"#!/bin/sh\n{shlex.join(args)}\n"
            'status=$?\nif [ "$status" -ne 0 ]; then\n'
            '  printf "Press Enter to close. "\n  read -r answer\nfi\nexit "$status"\n'
        )
    elif os.name == "nt":
        path = directory / "AI Transcriber.cmd"
        quoted = []
        for arg in args:
            value = arg.replace("%", "%%")
            trailing_backslashes = len(value) - len(value.rstrip(chr(92)))
            quoted.append('"' + value + chr(92) * trailing_backslashes + '"')
        command = " ".join(quoted)
        contents = f"@echo off\r\nsetlocal DisableDelayedExpansion\r\nchcp 65001 >nul\r\n{command}\r\nif errorlevel 1 pause\r\n"
    else:
        path = directory / "AI Transcriber.desktop"
        # Escape the desktop entry's quoted Exec arguments and field codes.
        escaped = [arg.replace("\\", "\\\\\\\\").replace('"', '\\\\"')
                   .replace("$", "\\\\$").replace("`", "\\\\`").replace("%", "%%") for arg in args]
        command = " ".join(f'"{arg}"' for arg in escaped)
        contents = (
            "[Desktop Entry]\nType=Application\nName=AI Transcriber\n"
            f"Exec={command}\nIcon=audio-x-generic\nTerminal=true\n"
        )
    directory.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as output:
        output.write(contents)
    if os.name != "nt":
        path.chmod(0o755)
    return path
