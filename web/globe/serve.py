#!/usr/bin/env python3
"""Local development server for the Névé globe viewer.

    python web/globe/serve.py [--port 8765]

then open http://127.0.0.1:8765/globe/ .

It does two things:

1. serves the static pages under ``web/`` (so ``/globe/`` and ``/map/`` both work);
2. proxies read-only requests for the Névé datasets to Hugging Face, adding the access
   token stored on this machine (``huggingface_hub.get_token()``, i.e. what
   ``hf auth login`` saved, or ``HF_TOKEN``). A browser cannot send that token itself
   without having it in the page, so this is what lets the page read a dataset that is
   still private:

   ``/hf/_status``                      what the proxy offers (no secrets)
   ``/hf/resolve/<owner>/<name>/<path>``  a file, ``Range`` passed through
   ``/hf/tree/<owner>/<name>[/<dir>]``    a directory listing (all pages joined;
                                        ``?recursive=true`` for everything below it)

The token is sent to ``huggingface.co`` only (never to the CDN host a download
redirects to, which takes a signed URL instead), is never logged, and never reaches the
browser. The server listens on 127.0.0.1, answers only GET/HEAD, only for the
repositories listed with ``--repo`` (default: the two Névé datasets), and refuses
requests whose ``Host`` header is not this server's local address (so a web page on
another origin cannot use it through DNS tricks).

Standard library only, plus ``huggingface_hub`` for finding the token. Without a token
the proxy still works for public datasets.
"""
from __future__ import annotations

import argparse
import http.client
import json
import re
import threading
import time
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HUB = "huggingface.co"
DEFAULT_REPOS = ["pgodlews/neve-era5-land", "pgodlews/neve-era5"]
SAFE_PATH = re.compile(r"^[A-Za-z0-9._\-]+(/[A-Za-z0-9._\-]+)*$")
CDN_TTL = 240.0  # seconds a signed download URL is reused before asking the hub again
WEB_ROOT = Path(__file__).resolve().parent.parent

_local = threading.local()
_cdn: dict[str, tuple[float, str]] = {}
_cdn_lock = threading.Lock()


def get_token() -> str | None:
    try:
        import huggingface_hub

        return huggingface_hub.get_token()
    except Exception:  # not installed, or no token saved
        return None


def _conn(host: str) -> http.client.HTTPSConnection:
    """One keep-alive connection per upstream host and server thread."""
    pool = _local.__dict__.setdefault("pool", {})
    c = pool.get(host)
    if c is None:
        c = pool[host] = http.client.HTTPSConnection(host, timeout=60)
    return c


def _request(url: str, headers: dict[str, str]) -> tuple[int, dict[str, str], bytes]:
    """GET `url` without following redirects. Retries once on a dropped connection."""
    u = urllib.parse.urlsplit(url)
    if u.scheme != "https" or not u.hostname:
        raise OSError("refusing a non-https upstream URL")
    target = u.path + ("?" + u.query if u.query else "")
    for attempt in (0, 1):
        c = _conn(u.hostname)
        try:
            c.request("GET", target, headers={"User-Agent": "neve-globe-dev-server", **headers})
            r = c.getresponse()
            body = r.read()
            return r.status, {k.lower(): v for k, v in r.getheaders()}, body
        except (http.client.HTTPException, OSError):
            c.close()
            _local.pool.pop(u.hostname, None)
            if attempt:
                raise
    raise OSError("unreachable")


def hub_get(path: str, token: str | None, extra: dict[str, str] | None = None):
    """GET https://huggingface.co<path>, following redirects by hand: the Authorization
    header goes to huggingface.co only. Returns (status, headers, body, final_url, hops)."""
    url = f"https://{HUB}{path}"
    hops = 0
    while True:
        host = urllib.parse.urlsplit(url).hostname
        headers = dict(extra or {})
        if token and host == HUB:
            headers["Authorization"] = f"Bearer {token}"
        status, h, body = _request(url, headers)
        if status in (301, 302, 303, 307, 308) and "location" in h and hops < 5:
            url = urllib.parse.urljoin(url, h["location"])
            hops += 1
            continue
        return status, h, body, url, hops


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "neve-globe-dev"
    token: str | None = None
    repos: frozenset[str] = frozenset()
    quiet = False

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB_ROOT), **kw)

    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".js": "text/javascript", ".mjs": "text/javascript"}

    def log_message(self, fmt, *args):
        if not self.quiet:
            super().log_message(fmt, *args)

    def end_headers(self):
        # development server: always hand out the current files
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _send(self, status: int, body: bytes, ctype: str, headers: dict[str, str] | None = None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, obj):
        self._send(status, json.dumps(obj).encode(), "application/json")

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        return host in ("127.0.0.1", "localhost", "::1") or host.endswith(".localhost")

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == "/":
            self.send_response(302)
            self.send_header("Location", "/globe/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if path.startswith("/hf/"):
            if not self._host_ok():
                return self._json(403, {"error": "this development proxy answers on its local address only"})
            recursive = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query).get("recursive") == ["true"]
            try:
                return self._proxy(path[4:], recursive)
            except (OSError, http.client.HTTPException) as e:
                return self._json(502, {"error": f"upstream request failed ({type(e).__name__})"})
        return super().do_GET()

    do_HEAD = do_GET

    def _repo_path(self, rest: str) -> tuple[str, str] | None:
        parts = rest.split("/", 2)
        if len(parts) < 2:
            return None
        repo, sub = "/".join(parts[:2]), urllib.parse.unquote(parts[2]) if len(parts) > 2 else ""
        if repo not in self.repos or (sub and (not SAFE_PATH.match(sub) or ".." in sub.split("/"))):
            return None
        return repo, sub

    def _proxy(self, rest: str, recursive: bool = False):
        if rest == "_status":
            return self._json(200, {"proxy": True, "repos": sorted(self.repos), "token": bool(self.token)})
        kind, _, rest = rest.partition("/")
        rp = self._repo_path(rest)
        if kind not in ("resolve", "tree") or rp is None:
            return self._json(404, {"error": "unknown proxy path, or a repository this server was not started for"})
        repo, sub = rp
        if kind == "tree":
            return self._tree(repo, sub, recursive)
        rng = self.headers.get("Range")
        if not rng or not re.fullmatch(r"bytes=\d+-\d+", rng.strip()):
            return self._json(400, {"error": "this proxy serves explicit byte ranges only (Range: bytes=a-b)"})
        t0 = time.perf_counter()
        key = f"{repo}/{sub}"
        with _cdn_lock:
            hit = _cdn.get(key)
        status = 0
        upstream = "hub"
        if hit and time.monotonic() - hit[0] < CDN_TTL:
            status, h, body = _request(hit[1], {"Range": rng})
            upstream = "cdn"
        if status != 206:  # no remembered URL, or it has expired: ask the hub
            status, h, body, final, hops = hub_get(f"/datasets/{repo}/resolve/main/{urllib.parse.quote(sub)}", self.token, {"Range": rng})
            upstream = "hub+cdn" if hops else "hub"
            if status == 206 and hops:
                with _cdn_lock:
                    _cdn[key] = (time.monotonic(), final)
        extra = {"X-Neve-Upstream": upstream, "X-Neve-Upstream-Ms": f"{1000 * (time.perf_counter() - t0):.0f}"}
        if status == 206:
            extra["Content-Range"] = h.get("content-range", "")
            extra["Accept-Ranges"] = "bytes"
            return self._send(206, body, "application/octet-stream", extra)
        # 401/403/404 from the hub mean "not there, or not for this token": say which
        code = status if status in (401, 403, 404, 416) else 502
        return self._send(code, json.dumps({"error": f"Hugging Face answered {status}"}).encode(), "application/json", extra)

    def _tree(self, repo: str, sub: str, recursive: bool = False):
        path = f"/api/datasets/{repo}/tree/main" + (f"/{urllib.parse.quote(sub)}" if sub else "")
        if recursive:  # everything below the directory, not only its own entries
            path += "?recursive=true"
        out = []
        for _ in range(50):  # pages
            status, h, body, _, _ = hub_get(path, self.token)
            if status != 200:
                return self._json(status if status in (401, 403, 404) else 502, {"error": f"Hugging Face answered {status}"})
            out.extend(json.loads(body))
            m = re.search(r'<([^>]+)>;\s*rel="next"', h.get("link", ""))
            if not m:
                break
            nxt = urllib.parse.urlsplit(m.group(1))
            if nxt.hostname not in (None, HUB):
                break
            path = nxt.path + ("?" + nxt.query if nxt.query else "")
        return self._json(200, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--bind", default="127.0.0.1", help="address to listen on (default: this machine only)")
    ap.add_argument("--repo", action="append", help="dataset repository to proxy (repeatable); default: the Névé datasets")
    ap.add_argument("--no-token", action="store_true", help="do not use the stored Hugging Face token")
    ap.add_argument("--quiet", action="store_true", help="do not log requests")
    a = ap.parse_args()
    Handler.token = None if a.no_token else get_token()
    Handler.repos = frozenset(a.repo or DEFAULT_REPOS)
    Handler.quiet = a.quiet
    ThreadingHTTPServer.request_queue_size = 128  # a page opens several connections at once
    ThreadingHTTPServer.daemon_threads = True
    srv = ThreadingHTTPServer((a.bind, a.port), Handler)
    print(f"Névé globe: http://{a.bind}:{a.port}/globe/   (static files from {WEB_ROOT.name}/, "
          f"Hugging Face proxy for {', '.join(sorted(Handler.repos))}, "
          f"{'with' if Handler.token else 'WITHOUT'} a stored token)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
