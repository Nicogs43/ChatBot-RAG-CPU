"""Start the MarineChat chat of an installed copy, offline, or open the browser if it is already running.

Run by the desktop shortcut (installer/windows/marinechat.cmd):
    app/.venv/Scripts/python.exe app/installer/launch.py --data-root <data folder>

The chat output goes both to the console window and to logs/chat.log next to the data folder.
"""

import argparse
import os
import subprocess
import sys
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
    ]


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

    if is_running():
        webbrowser.open(URL)
        return 0
    print("Avvio MarineChat: la pagina si apre nel browser appena il modello è caricato.", flush=True)
    log_path = data_root.parent / "logs" / "chat.log"
    command = gradio_command(load_manifest(), Path(sys.executable), REPO_ROOT)
    code = run_logged(command, chat_env(os.environ, data_root), log_path)
    if code != 0:
        print(
            "\nMarineChat non è partito. Se un altro programma usa la porta 7860 chiudilo e riprova."
            f"\nIl dettaglio è in {log_path}",
            flush=True,
        )
    return code


if __name__ == "__main__":
    sys.exit(main())
