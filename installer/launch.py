"""Start the MarineChat chat of an installed copy, offline, or open the browser if it is already running.

Run by the desktop shortcut (installer/windows/marinechat.cmd):
    app/.venv/Scripts/python.exe app/installer/launch.py --data-root <data folder>

The chat output goes both to the console window and to logs/chat.log next to the data folder.
"""

import argparse
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Mapping
from pathlib import Path

from manifest import Manifest, load_manifest

PORT = 7860
URL = f"http://127.0.0.1:{PORT}/"
REPO_ROOT = Path(__file__).resolve().parent.parent


def is_running(url: str = URL, timeout: float = 1.0) -> bool:
    """True only if the page at url is MarineChat, not another app on the same port.

    Gradio 6 sets the page title from the JSON config embedded in the page (gr.Blocks(title=...)).
    """
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status == 200 and b'"title":"MarineChat"' in response.read()
    except (urllib.error.URLError, OSError):
        return False


def chat_env(base: Mapping[str, str], data_root: Path) -> dict[str, str]:
    return {
        **base,
        "MARINECHAT_DATA": str(data_root),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "GRADIO_ANALYTICS_ENABLED": "False",
        "GRADIO_SERVER_PORT": str(PORT),
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
    }


def gradio_command(manifest: Manifest, python: Path, repo_root: Path) -> list[str]:
    return [
        str(python),
        str(repo_root / "bin" / "main_gradio.py"),
        "--model",
        manifest.model,
        "--profile",
        manifest.profile,
        "--port",  # a fixed port: Gradio would otherwise move to the next free one and is_running would miss it
        str(PORT),
    ]


def acquire_instance_lock(path: Path):
    """Open and lock path; None if another launcher holds it. The OS releases the lock when the process ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+b")  # kept open, and locked, for the whole life of the launcher
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def wait_until_running(timeout: float = 900, interval: float = 2) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if is_running():
            return True
        time.sleep(interval)
    return False


def run_logged(command: list[str], env: dict[str, str], log_path: Path) -> int:
    """Run command, copying its output to the console and to log_path."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        open(log_path, "w", encoding="utf-8") as log,
        subprocess.Popen(
            command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace"
        ) as process,
    ):
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        return process.wait()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Start MarineChat")
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args(argv)
    data_root = args.data_root.resolve()

    logs = data_root.parent / "logs"
    lock = acquire_instance_lock(logs / "chat.lock")
    if lock is None:  # another launcher is running the chat, or still loading the model
        if not is_running():
            print("MarineChat si sta già avviando in un'altra finestra: la pagina si apre appena è pronta.", flush=True)
            if not wait_until_running():
                return 1
        webbrowser.open(URL)
        return 0
    print("Avvio MarineChat: la pagina si apre nel browser appena il modello è caricato.", flush=True)
    log_path = logs / "chat.log"
    command = gradio_command(load_manifest(), Path(sys.executable), REPO_ROOT)
    code = run_logged(command, chat_env(os.environ, data_root), log_path)
    if code != 0:
        print(
            "\nMarineChat non è partito. Se nel dettaglio si parla della porta 7860, un altro programma la sta usando:"
            " chiudilo e riprova."
            f"\nIl dettaglio è in {log_path}",
            flush=True,
        )
    return code


if __name__ == "__main__":
    sys.exit(main())
