"""A stand-in for the CKAN API of BNDES (dadosabertos.bndes.gov.br), for the benchmark of bndes-data-pipeline (#408).

    python bndes_api.py <cache dir> <port>

`package_show` and `datastore_search` answer what the real API answered for the same URL: the first time a URL is
asked, the real API is called and its answer is kept in the cache; after that the answer comes from the cache. Both
versions of the pipeline then read the same bytes from 127.0.0.1, so the benchmark times the programs and not the API.
"""
import hashlib
import sys
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REAL = "https://dadosabertos.bndes.gov.br/api/3/action"
cache = Path(sys.argv[1])
cache.mkdir(parents=True, exist_ok=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        path = self.path.split("/api/3/action", 1)[-1]
        key = cache / (hashlib.sha256(path.encode()).hexdigest() + ".json")
        if not key.exists():
            with urllib.request.urlopen(REAL + path, timeout=120) as r:
                key.write_bytes(r.read())
        body = key.read_bytes()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()
