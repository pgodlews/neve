"""cloud/: the VM runner script and the tunnel relay (no network beyond localhost)."""
import os, pathlib, shutil, socket, subprocess, sys, threading, time
import pytest

CLOUD = pathlib.Path(__file__).parents[1] / "cloud"


def test_tunnelmux_passes_a_half_close_on(tmp_path):
    sys.path.insert(0, str(CLOUD))
    import tunnelmux
    back = socket.socket(); back.bind(("127.0.0.1", 0)); back.listen(4)
    bport = back.getsockname()[1]

    def server():                         # answers only once the request is complete (EOF)
        c, _ = back.accept()
        req = b""
        while d := c.recv(4096):
            req += d
        time.sleep(0.2)
        c.sendall(b"answer:" + req * 1000)
        c.close()
    threading.Thread(target=server, daemon=True).start()
    tunnelmux.active[bport] = 0
    front = socket.socket(); front.bind(("127.0.0.1", 0)); front.listen(4)

    def relay():
        c, _ = front.accept()
        tunnelmux.handle(c, [bport])
    threading.Thread(target=relay, daemon=True).start()
    cl = socket.create_connection(front.getsockname(), timeout=10)
    cl.sendall(b"request"); cl.shutdown(socket.SHUT_WR)
    got = b""
    while d := cl.recv(65536):
        got += d
    assert got == b"answer:" + b"request" * 1000


def test_worker_vm_start_does_not_fix_processes(tmp_path):
    if not shutil.which("bash"):
        pytest.skip("no bash")
    home = tmp_path / "home"; (home / "neve/src").mkdir(parents=True); (home / "neve/token").write_text("t")
    bin_ = tmp_path / "bin"; bin_.mkdir()
    log = tmp_path / "calls"
    for name in ("nohup", "pgrep"):
        body = f'echo "$@" >> {log}\n' if name == "nohup" else "exit 1\n"
        (bin_ / name).write_text("#!/bin/sh\n" + body); (bin_ / name).chmod(0o755)
    (bin_ / "sleep").write_text("#!/bin/sh\n"); (bin_ / "sleep").chmod(0o755)
    script = CLOUD / "worker_vm.sh"
    env = dict(os.environ, HOME=str(home), PATH=f"{bin_}:{os.environ['PATH']}", NEVE_TUNNEL_HOST="u@h")

    def start(*args, n=1):
        log.unlink(missing_ok=True)
        subprocess.run(["bash", str(script), "start", *args], env=env, check=True, cwd=home)
        for _ in range(100):                  # the stub runs in the background (nohup ... &)
            w = [c for c in log.read_text().splitlines() if "neve.worker" in c] if log.exists() else []
            if len(w) == n:
                return w
            time.sleep(0.05)
        return w
    w = start("lbl")
    assert len(w) == 1 and "--workers" not in w[0] and "--label lbl" in w[0]
    assert "--workers 6" in start("lbl", "1", "6")[0]
    w = start("lbl", "2", n=2)
    assert len(w) == 2 and "--workers" not in w[0] and "--disk-budget" in w[0]
    if pathlib.Path("/proc/meminfo").exists():
        assert "--memory-budget" in w[0]
