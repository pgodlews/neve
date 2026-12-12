"""Measure what an answer costs: bytes and HTTP requests to Hugging Face, bytes read
from local files, wall time, and the time spent decoding.

HTTP is counted with httpx event hooks on the client huggingface_hub uses (its shared
session), so it works whatever transport the client routes through, a proxy included,
and it leaves the client, its factory and its settings alone. Every response counts as
a request (redirects included) and its body bytes as they arrive: folder listings and
every range read, not just the bytes the reader asked for. Request and response headers
and TLS overhead are not counted. Downloads that bypass that client (hf_xet) are not
seen; the reader does not use them.

Local reads and decoding are reported by neve.pack through its observer hook
(pack.add_observer): bytes read from local files, tile-days (blobs) decoded and the time
spent decoding, for both decoders and both Rust paths (local file and fetched bytes).
Network and decode times are summed over threads (the tools read up to 4 months at
once), so they can exceed the wall time.

    with Meter() as m:
        ds = neve.open_dataset(...); ds.load()
    m.cost()   # {"bytes_fetched": ..., "requests": ..., "wall_s": ..., ...}

The totals are process-wide: anything else in the process that talks to Hugging Face
through the same client while a Meter is open is counted too (the MCP server runs one
tool call at a time).
"""
import threading
import time
import weakref

_lock = threading.Lock()
_install_lock = threading.Lock()
_totals = {"bytes": 0, "requests": 0, "http_s": 0.0, "decode_s": 0.0, "blobs": 0,
           "local_bytes": 0, "local_reads": 0}
_installed = False
_hooked = weakref.WeakSet()          # httpx clients we added hooks to


def _add(**kw):
    with _lock:
        for k, v in kw.items():
            _totals[k] += v


def snapshot():
    with _lock:
        return dict(_totals)


# ---------------------------------------------------------------- HTTP (event hooks)

def _on_request(request):
    request.extensions["neve_t0"] = time.perf_counter()


def _on_response(response):
    import httpx2
    t0 = response.request.extensions.get("neve_t0")
    _add(requests=1, http_s=(time.perf_counter() - t0) if t0 else 0.0)
    if getattr(response, "_content", None) is not None:        # body already in memory
        _add(bytes=len(response._content))
        return
    inner = response.stream

    class Counting(httpx2.SyncByteStream):
        """Wraps a response body stream; counts the bytes as they arrive."""

        def __iter__(self):
            t = time.perf_counter()
            n = 0
            try:
                for chunk in inner:
                    n += len(chunk)
                    yield chunk
            finally:
                _add(bytes=n, http_s=time.perf_counter() - t)

        def close(self):
            inner.close()

    response.stream = Counting()


def _hook(client):
    """Add the counting hooks to an httpx client (idempotent)."""
    with _lock:
        if client in _hooked:
            return
        hooks = client.event_hooks
        hooks.setdefault("request", []).append(_on_request)
        hooks.setdefault("response", []).append(_on_response)
        client.event_hooks = hooks
        _hooked.add(client)


def _unhook(client):
    hooks = client.event_hooks
    for k, fn in (("request", _on_request), ("response", _on_response)):
        while fn in hooks.get(k, []):
            hooks[k].remove(fn)
    client.event_hooks = hooks


def _hook_session():
    """Hook huggingface_hub's current shared client (created by the application's own
    factory, if it set one). Called at install and at every Meter start, so a client
    replaced in between (set_client_factory, close_session) is hooked too."""
    try:
        from huggingface_hub.utils import _http
    except ImportError:                      # huggingface_hub missing: local trees only
        return
    _hook(_http.get_session())


# ---------------------------------------------------------------- local reads, decoding

def _on_pack(kind, **info):
    if kind == "decode":
        _add(decode_s=info.get("seconds", 0.0), blobs=info.get("blobs", 0))
    elif kind == "read" and info.get("local"):
        _add(local_bytes=info.get("bytes", 0), local_reads=info.get("requests", 0))


def install():
    """Start counting (idempotent, thread-safe). Undo with uninstall()."""
    global _installed
    from .. import pack
    with _install_lock:                  # a second thread waits until counting is on
        if not _installed:
            pack.add_observer(_on_pack)
            _installed = True
        _hook_session()


def uninstall():
    """Stop counting: remove the HTTP hooks from every client they were added to and the
    pack observer. Totals are kept."""
    global _installed
    from .. import pack
    with _install_lock:
        _installed = False
        pack.remove_observer(_on_pack)
        with _lock:
            clients = list(_hooked)
            _hooked.clear()
        for c in clients:
            _unhook(c)


class Meter:
    """Cost of the code inside the `with` block. Not separable between threads that run
    at the same time: the MCP server runs one tool call at a time."""

    def __enter__(self):
        install()
        self.a, self.t0, self.t1 = snapshot(), time.perf_counter(), None
        return self

    def __exit__(self, *exc):
        self.t1 = time.perf_counter()
        self.b = snapshot()

    def cost(self, cache_hit=False):
        b = self.b if self.t1 is not None else snapshot()
        wall = (self.t1 or time.perf_counter()) - self.t0
        d = {k: b[k] - self.a[k] for k in b}
        return {
            "bytes_fetched": d["bytes"],
            "mb_fetched": round(d["bytes"] / 1e6, 3),
            "requests": d["requests"],
            "local_bytes_read": d["local_bytes"],
            "wall_s": round(wall, 3),
            "network_s_summed": round(d["http_s"], 3),
            "decode_s_summed": round(d["decode_s"], 3),
            "blobs_decoded": d["blobs"],
            **({"cache_hit": True} if cache_hit else {}),
        }


def fmt(c):
    """One line for a human: '1.23 MB from Hugging Face in 14 requests, 2.1 s wall; ...'."""
    s = f"{c['mb_fetched']:.2f} MB from Hugging Face in {c['requests']} requests, " \
        f"{c['wall_s']:.1f} s wall; network {c['network_s_summed']:.1f} s and decode " \
        f"{c['decode_s_summed']:.2f} s summed over parallel reads; {c['blobs_decoded']} tile-days"
    if c.get("local_bytes_read"):
        s += f"; {c['local_bytes_read'] / 1e6:.2f} MB read from local files"
    return s + (", partly from the local climatology cache" if c.get("cache_hit") else "")
