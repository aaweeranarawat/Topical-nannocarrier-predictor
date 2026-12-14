"""Local server: the static dashboard (docs/) plus the live 'Ask' endpoint backed by a LOCAL model (LM Studio).

    lms server start && lms load qwen/qwen3.6-35b-a3b --context-length 16384 -y
    python serve.py            # http://127.0.0.1:8000
    python serve.py --port 8080

Binds to 127.0.0.1 only. /api/ask runs a local 35B model and reads project files, so do not expose it to a network without
adding authentication and rate limits. No API keys are used or needed.
"""

import _root  # noqa: F401  (side effect: chdir to the project root, see _root.py)
import argparse
import json
import mimetypes
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import agent

ROOT = Path("docs").resolve()
LOCK = Lock()  # one generation at a time: a local model is a single shared resource


def clean_history(h):
    """Keep only well-formed user/assistant turns from the client's history (last 6, length-capped) so it cannot inject system or tool messages."""
    out = []
    for m in (h or [])[-6:]:
        if (
            isinstance(m, dict)
            and m.get("role") in ("user", "assistant")
            and isinstance(m.get("content"), str)
        ):
            out.append({"role": m["role"], "content": m["content"][:4000]})
    return out


class H(BaseHTTPRequestHandler):
    def _json(self, obj, code=200):
        """Send a JSON response."""
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        """Serve /api/status and the static files in docs/ (paths cannot escape docs/)."""
        path = self.path.split("?")[0]
        if path == "/api/status":
            return self._json(dict(llm=agent.available(), model=agent.MODEL))
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        f = (ROOT / rel).resolve()
        if ROOT not in f.parents and f != ROOT or not f.is_file():
            self.send_error(404)
            return
        b = f.read_bytes()
        self.send_response(200)
        self.send_header(
            "Content-Type",
            (mimetypes.guess_type(str(f))[0] or "application/octet-stream")
            + ("; charset=utf-8" if f.suffix in (".html", ".csv", ".json") else ""),
        )
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        """POST /api/ask: validate the request, then run the agent (one generation at a time)."""
        if self.path != "/api/ask":
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > 50_000:
                return self._json(dict(error="bad request size"), 400)
            body = json.loads(self.rfile.read(n))
            q = str(body.get("question", "")).strip()
            if not q or len(q) > 1000:
                return self._json(dict(error="question must be 1-1000 characters"), 400)
            if not agent.available():
                return self._json(
                    dict(error="local model server not reachable; run `lms server start` and load the model"),
                    503,
                )
            with LOCK:
                out = agent.ask(q, history=clean_history(body.get("history")))
            return self._json(out)
        except Exception as e:
            return self._json(dict(error=f"{type(e).__name__}: {e}"), 500)

    def log_message(self, fmt, *a):
        """Log requests to stderr."""
        sys.stderr.write("[serve] " + fmt % a + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    if not ROOT.exists():
        sys.exit("docs/ not found; run python build_site.py first")
    print(
        f"SkinRetain on http://{a.host}:{a.port}  (live agent: {'ready' if agent.available() else 'model server not running'})"
    )
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()
