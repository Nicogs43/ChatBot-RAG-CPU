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
    # HF_HOME next to data/, the folder install.ps1 uses: nothing goes to the user's ~/.cache/huggingface.
    hf_home = data_root.parent / "hf"
    return {
        **base,
        "MARINECHAT_DATA": str(data_root),
        "HF_HOME": str(hf_home),
        "HF_XET_CACHE": str(hf_home / "xet"),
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


def wait_for_other_launcher(lock_path: Path, timeout: float = 900, interval: float = 2, url: str = URL):
    """Wait while another launcher, holding the lock, starts the chat.

    Returns the lock if that launcher exits before the page is up (it failed: this one starts the chat itself, and
    shows the error, instead of waiting for nothing), None once the page is up or on timeout.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if is_running(url):
            return None
        lock = acquire_instance_lock(lock_path)
        if lock is not None:
            return lock
        time.sleep(interval)
    return None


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
    lock_path = logs / "chat.lock"
    lock = acquire_instance_lock(lock_path)
    if lock is None and not is_running():  # another launcher is still loading the model
        print("MarineChat si sta già avviando in un'altra finestra: la pagina si apre appena è pronta.", flush=True)
        lock = wait_for_other_launcher(lock_path)
        if lock is None and not is_running():
            return 1  # timed out
    if lock is None:  # the chat of another launcher is up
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
