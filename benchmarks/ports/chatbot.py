"""The benchmark of the orchestrator Lambda of serverless-chatbot-aws (#408), Python against Telvax.

    python chatbot.py <python repo> <python venv> <telvax service binary>

AppSync and Bedrock are one local stand-in for both sides (the history of a chat, the answer saved back, and a Nova
reply), so what is timed is the function. The event is a new message of a chat, the whole flow of `handler`.

* Cold: a new process answers one event. Python: `import app` then `handler(event)` (what the Lambda runtime does on a
  cold start, without the runtime itself). Telvax: the binary starts, `/healthz` answers, and one `POST /events` (what
  the Lambda Web Adapter does). One discarded run, then the median of 5.
* Warm: events one after the other in a started function, as a Lambda instance takes them. Python: `handler(event)`
  in a loop in the same process (no HTTP at all, which favours Python). Telvax: `POST /events` over one connection.
"""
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
EVENT = {"arguments": {"chatId": "c1", "content": "Olá, tudo bem?"}, "identity": {"sub": "u1"}}
HISTORY = {"data": {"listMessages": {"items": [
    {"role": "user", "content": "Oi", "createdAt": "t1"}, {"role": "assistant", "content": "Olá!", "createdAt": "t2"}]}}}
SAVED = {"data": {"addAssistantMessage": {"id": "m1", "chatId": "c1", "userId": "u1", "role": "assistant",
                                          "content": "ok", "createdAt": "t3"}}}
NOVA = {"output": {"message": {"role": "assistant", "content": [{"text": "Tudo ótimo, e com você?"}]}},
        "stopReason": "end_turn"}


class StandIn(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("content-length", 0)))
        if self.path.startswith("/model/"):
            answer = NOVA
        else:
            answer = HISTORY if b"listMessages" in body else SAVED
        data = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


server = ThreadingHTTPServer(("127.0.0.1", 18290), StandIn)
threading.Thread(target=server.serve_forever, daemon=True).start()
env = dict(os.environ, APPSYNC_URL="http://127.0.0.1:18290/graphql", APPSYNC_API_KEY="bench-key",
           AWS_ENDPOINT_URL_BEDROCK_RUNTIME="http://127.0.0.1:18290", AWS_ACCESS_KEY_ID="AKIDBENCH",
           AWS_SECRET_ACCESS_KEY="bench-secret", AWS_REGION="us-east-1", AWS_EC2_METADATA_DISABLED="true",
           PYTHONPATH=os.path.join(py_repo, "infra/lambdas/orchestrator"))
PY = os.path.join(py_venv, "bin", "python")
PY_COLD = f"import app; r = app.handler({EVENT!r}, None); assert r['success'], r"
PY_WARM = (f"import app, time, json\nev={EVENT!r}\nfor _ in range(50): app.handler(ev, None)\nms=[]\nend=time.time()+10\n"
           "while time.time() < end:\n    t=time.perf_counter(); r=app.handler(ev, None); ms.append((time.perf_counter()-t)*1000)\n"
           "    assert r['success'], r\nms.sort()\nprint(json.dumps({'rps': round(len(ms)/10, 1), 'p50_ms': round(ms[len(ms)//2], 3),"
           " 'p99_ms': round(ms[int(len(ms)*0.99)], 3)}))")


def median_of(run):
    times = []
    for i in range(6):
        t = time.perf_counter()
        run()
        if i:
            times.append(time.perf_counter() - t)
    return round(statistics.median(times), 3)


def py_cold():
    subprocess.run([PY, "-c", PY_COLD], env=env, check=True, capture_output=True)


def post(port, data):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/events", data=data, method="POST",
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        answer = json.loads(r.read())
    assert answer["success"], answer


def start(port):
    p = subprocess.Popen([binary, "--port", str(port)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    while True:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1):
                return p
        except Exception:
            time.sleep(0.005)


def tvx_cold():
    p = start(18291)
    try:
        post(18291, json.dumps(EVENT).encode())
    finally:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait()


cold_py, cold_tvx = median_of(py_cold), median_of(tvx_cold)
warm_py = json.loads(subprocess.run([PY, "-c", PY_WARM], env=env, check=True, capture_output=True, text=True).stdout)
p = start(18292)
try:
    load = os.environ["HTTP_LOAD"]
    out = subprocess.run([load, "--port", "18292", "--path", "/events", "--body", json.dumps(EVENT), "--connections", "1",
                          "--duration", "10", "--warmup", "3"], capture_output=True, text=True, check=True).stdout
    warm_tvx = json.loads(out)
finally:
    os.killpg(p.pid, signal.SIGTERM)
    p.wait()
server.shutdown()
print(json.dumps({"label": "serverless-chatbot-aws cold python", "median_s": cold_py}))
print(json.dumps({"label": "serverless-chatbot-aws cold telvax", "median_s": cold_tvx}))
print(json.dumps({"label": "serverless-chatbot-aws warm python", **warm_py}))
print(json.dumps({"label": "serverless-chatbot-aws warm telvax", **warm_tvx}))
