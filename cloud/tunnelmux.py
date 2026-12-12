"""Spread connections to the dispatcher over several SSH tunnels.

One SSH connection over a long path (e.g. US -> Europe) tops out at roughly
window / round-trip time, about 10-30 MB/s, however many workers share it.
This relay listens where the workers expect the dispatcher (127.0.0.1:8765)
and hands each new connection to the backend tunnel with the fewest open
connections (127.0.0.1:18765, 18766, ...), so parallel uploads use separate
SSH connections.  Standard library only.

  python3 tunnelmux.py --listen 8765 --backends 18765 18766 18767 18768
"""
import argparse, socket, threading

active = {}
lock = threading.Lock()


def pipe(a, b):
    """Copy a -> b. When a's peer closes its sending side, pass on just that (half-close
    b for writing): the other direction keeps flowing, so a client that has sent its
    request and shut its side still gets the whole answer. A reset or broken socket
    ends both directions, so the other pipe stops as well."""
    try:
        while True:
            d = a.recv(1 << 20)
            if not d:
                break
            b.sendall(d)
    except OSError:
        for s in (a, b):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        return
    try:
        b.shutdown(socket.SHUT_WR)
    except OSError:
        pass


def handle(c, ports):
    with lock:
        order = sorted(ports, key=lambda p: active[p])
    for p in order:                       # least busy first; skip a tunnel that is down
        try:
            u = socket.create_connection(("127.0.0.1", p), timeout=10)
            u.settimeout(None)
            break
        except OSError:
            continue
    else:
        c.close(); return
    with lock:
        active[p] += 1
    try:
        t = threading.Thread(target=pipe, args=(u, c), daemon=True); t.start()
        pipe(c, u); t.join()
    finally:
        c.close(); u.close()
        with lock:
            active[p] -= 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", type=int, default=8765)
    ap.add_argument("--backends", type=int, nargs="+", required=True)
    a = ap.parse_args()
    for p in a.backends:
        active[p] = 0
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", a.listen)); s.listen(64)
    while True:
        c, _ = s.accept()
        threading.Thread(target=handle, args=(c, a.backends), daemon=True).start()


if __name__ == "__main__":
    main()
