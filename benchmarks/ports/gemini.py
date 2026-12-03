"""The benchmark of gemini-chatbot-app (#408), Python (Streamlit) against Telvax.

    python gemini.py <python repo> <python venv> <telvax service binary>

Gemini is one local stand-in for both: its native API for the Python app (google-genai: the model list that checks the
key, and `generateContent`) and its OpenAI-compatible API for the Telvax service (`chat/completions`, streamed). Both
answer the same text.

A turn is one message of the user until the whole answer is there:
* Python: the app run by `streamlit.testing.v1.AppTest`, as Streamlit runs the script on an interaction, without the
  browser and the websocket (which favours Python). The app writes the answer word by word with a sleep of 0.05 s per
  word (`utils/streaming.py`); that sleep is set to 0, so it does not count against Python.
* Telvax: `POST /api/chat` with the session cookie, read until the `done` event of its server-sent events.

Cold: a new process, the page, and one turn (one discarded run, then the median of 5). Warm: 30 turns one after the
other in the same session, after 5; requests per second and the latency percentiles of a turn.
"""
import http.cookiejar
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

py_repo, py_venv, binary = sys.argv[1:4]
MODEL = "gemini-3.8-flash"
ANSWER = "Olá! Eu sou um assistente e posso ajudar com perguntas sobre muitos assuntos. Em que posso ajudar hoje?"


class StandIn(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send_json(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send_json({"models": [{"name": f"models/{MODEL}", "displayName": MODEL}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        if "chat/completions" in self.path:
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            words = ANSWER.split(" ")
            for i in range(0, len(words), 4):
                piece = " ".join(words[i:i + 4]) + (" " if i + 4 < len(words) else "")
                event = {"id": "x", "object": "chat.completion.chunk", "model": body.get("model", MODEL),
                         "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                self.chunk(f"data: {json.dumps(event)}\n\n")
            self.chunk("data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
        else:
            self.send_json({"candidates": [{"content": {"role": "model", "parts": [{"text": ANSWER}]},
                                            "finishReason": "STOP", "index": 0}],
                            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 20, "totalTokenCount": 25}})

    def chunk(self, text):
        data = text.encode()
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def log_message(self, *args):
        pass


server = ThreadingHTTPServer(("127.0.0.1", 18295), StandIn)
threading.Thread(target=server.serve_forever, daemon=True).start()
env = dict(os.environ, GOOGLE_API_KEY="bench-key", GEMINI_API_KEY="bench-key",
           GOOGLE_GEMINI_BASE_URL="http://127.0.0.1:18295", GEMINI_BASE_URL="http://127.0.0.1:18295/v1beta/openai/",
           PYTHONPATH=os.path.join(py_repo, "src"))
PY = os.path.join(py_venv, "bin", "python")
PY_SESSION = f"""
import os, sys, time, json
sys.path.insert(0, {os.path.join(py_repo, 'src')!r})
import utils.streaming
utils.streaming.time.sleep = lambda s: None
from streamlit.testing.v1 import AppTest
at = AppTest.from_file({os.path.join(py_repo, 'src', 'app.py')!r}, default_timeout=60)
at.run()
def turn(text):
    t = time.perf_counter()
    at.chat_input[0].set_value(text).run()
    took = time.perf_counter() - t
    assert not at.exception, at.exception
    assert any({ANSWER[:20]!r} in m.value for m in at.markdown), [m.value for m in at.markdown][-3:]
    return took
mode = sys.argv[1]
if mode == "cold":
    turn("Olá")
else:
    for _ in range(5): turn("Olá")
    ms = sorted(turn("Olá") * 1000 for _ in range(30))
    print(json.dumps({{"rps": round(len(ms) / (sum(ms) / 1000), 1),
                      "p50_ms": round(ms[len(ms) // 2], 3), "p99_ms": round(ms[-1], 3)}}))
"""


def median_of(run):
    times = []
    for i in range(6):
        t = time.perf_counter()
        run()
        if i:
            times.append(time.perf_counter() - t)
    return round(statistics.median(times), 3)


def py_cold():
    subprocess.run([PY, "-c", PY_SESSION, "cold"], env=env, check=True, capture_output=True, cwd=py_repo)


def start(port):
    p = subprocess.Popen([binary, "--port", str(port)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    while True:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1):
                return p
        except Exception:
            time.sleep(0.005)


def tvx_turn(opener, port):
    body = json.dumps({"message": "Olá", "model": MODEL, "api_key": ""}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/api/chat", data=body, method="POST",
                                 headers={"content-type": "application/json"})
    with opener.open(req, timeout=30) as r:
        text = r.read().decode()
    assert "event: done" in text, text[-300:]


def tvx_session(port):
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    with opener.open(f"http://127.0.0.1:{port}/", timeout=10) as r:
        r.read()
    return opener


def tvx_cold():
    p = start(18296)
    try:
        tvx_turn(tvx_session(18296), 18296)
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait()


cold_py, cold_tvx = median_of(py_cold), median_of(tvx_cold)
warm_py = json.loads(subprocess.run([PY, "-c", PY_SESSION, "warm"],
                                    env=env, check=True, capture_output=True, text=True, cwd=py_repo).stdout.strip().splitlines()[-1])
p = start(18297)
try:
    opener = tvx_session(18297)
    for _ in range(5):
        tvx_turn(opener, 18297)
    ms = []
    for _ in range(30):
        t = time.perf_counter()
        tvx_turn(opener, 18297)
        ms.append((time.perf_counter() - t) * 1000)
    ms.sort()
    warm_tvx = {"rps": round(len(ms) / (sum(ms) / 1000), 1), "p50_ms": round(ms[len(ms) // 2], 3), "p99_ms": round(ms[-1], 3)}
finally:
    os.killpg(p.pid, signal.SIGTERM)
    p.wait()
server.shutdown()
print(json.dumps({"label": "gemini-chatbot-app cold python", "median_s": cold_py}))
print(json.dumps({"label": "gemini-chatbot-app cold telvax", "median_s": cold_tvx}))
print(json.dumps({"label": "gemini-chatbot-app warm python", **warm_py}))
print(json.dumps({"label": "gemini-chatbot-app warm telvax", **warm_tvx}))
