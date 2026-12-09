import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from launch import acquire_instance_lock, chat_env, gradio_command, is_running, wait_for_other_launcher
from manifest import Manifest


def serve(body: str):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/"


@pytest.fixture
def page():
    servers = []

    def start(body):
        server, url = serve(body)
        servers.append(server)
        return url

    yield start
    for server in servers:
        server.shutdown()


def test_is_running_true_for_marinechat(page):
    # Gradio 6 sets the page title from its JSON config, not from a <title> tag in the HTML
    assert is_running(page('<html><script>window.gradio_config = {"title":"MarineChat","space_id":null};</script>'))


def test_is_running_false_for_another_app(page):
    assert not is_running(page('<html><script>window.gradio_config = {"title":"Other app"};</script>'))


def test_is_running_false_when_nothing_listens():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert not is_running(f"http://127.0.0.1:{port}/", timeout=0.5)


def test_chat_env_is_offline_and_keeps_base(tmp_path):
    env = chat_env({"PATH": "C:/bin"}, tmp_path)
    assert env["PATH"] == "C:/bin"
    assert env["MARINECHAT_DATA"] == str(tmp_path)
    assert env["HF_HOME"] == str(tmp_path.parent / "hf")
    assert env["HF_XET_CACHE"] == str(tmp_path.parent / "hf" / "xet")
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["GRADIO_ANALYTICS_ENABLED"] == "False"
    assert env["GRADIO_SERVER_PORT"] == "7860"


def test_gradio_command_keeps_paths_with_spaces_as_one_argument():
    manifest = Manifest("me/a", "", "qwen_0.5b", "hybrid_m3", 6, ())
    root = Path("C:/Users/Nicolò Rossi/app")
    python = root / ".venv/Scripts/python.exe"
    assert gradio_command(manifest, python, root) == [
        str(python),
        str(root / "bin" / "main_gradio.py"),
        "--model",
        "qwen_0.5b",
        "--profile",
        "hybrid_m3",
        "--port",
        "7860",
    ]


def test_only_one_launcher_holds_the_instance_lock(tmp_path):
    # Held by the launcher for its whole life, also while the model loads and nothing answers on the port yet.
    first = acquire_instance_lock(tmp_path / "logs" / "chat.lock")
    assert first is not None
    assert acquire_instance_lock(tmp_path / "logs" / "chat.lock") is None
    first.close()
    again = acquire_instance_lock(tmp_path / "logs" / "chat.lock")
    assert again is not None
    again.close()


def free_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}/"


def test_wait_takes_the_lock_when_the_other_launcher_fails(tmp_path):
    # The first launcher exits with an error (port taken, model error): stop waiting and start the chat here.
    lock_path = tmp_path / "logs" / "chat.lock"
    first = acquire_instance_lock(lock_path)
    threading.Timer(0.3, first.close).start()
    lock = wait_for_other_launcher(lock_path, timeout=10, interval=0.05, url=free_url())
    assert lock is not None
    lock.close()


def test_wait_returns_none_once_the_page_is_up(tmp_path, page):
    lock_path = tmp_path / "logs" / "chat.lock"
    first = acquire_instance_lock(lock_path)
    try:
        url = page('<script>window.gradio_config = {"title":"MarineChat"};</script>')
        assert wait_for_other_launcher(lock_path, timeout=10, interval=0.05, url=url) is None
    finally:
        first.close()


def test_wait_gives_up_on_timeout(tmp_path):
    lock_path = tmp_path / "logs" / "chat.lock"
    first = acquire_instance_lock(lock_path)
    try:
        assert wait_for_other_launcher(lock_path, timeout=0.3, interval=0.05, url=free_url()) is None
    finally:
        first.close()
