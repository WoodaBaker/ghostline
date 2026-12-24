"""A real HTTP endpoint for adapter tests, so urllib itself is exercised."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest


class ChatServer:
    """OpenAI-shaped server. `replies` holds (status, headers, body) or a function."""

    def __init__(self):
        self.replies = []
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                size = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(size))
                outer.requests.append((self.path, dict(self.headers), body))
                index = min(len(outer.requests), len(outer.replies)) - 1
                reply = outer.replies[index]
                status, headers, text = reply(body) if callable(reply) else reply
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(text.encode())

            def log_message(self, *args):
                pass

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()


def completion(text):
    usage = {"prompt_tokens": 7, "completion_tokens": 3}
    body = {"choices": [{"message": {"content": text}}], "usage": usage}
    return 200, {}, json.dumps(body)


@pytest.fixture
def chat_server(monkeypatch):
    server = ChatServer()
    monkeypatch.setenv("OPENAI_BASE_URL", server.url)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr("kiru_ghostline.targets.chat.time.sleep", lambda s: None)
    yield server
    server.close()
