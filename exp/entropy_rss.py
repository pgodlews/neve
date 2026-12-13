"""Measure one verified write per process with the OS peak resident set counter."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import sys


def measure(binary, inputs, *, pool=False, fast=False):
    mac = sys.platform == "darwin"
    modes = ("serial", "pool") if pool else ("range", "wide", "rans")
    if fast:
        modes = ("pool", "slab", "pipe")
    test = "adaptive::selection::workers::peak_write" if pool or fast else "memory_probe"
    size = "nbytes" if pool or fast else "event_bytes"
    for run in range(6):
        start = run % len(modes)
        for mode in modes[start:]+modes[:start]:
            timing = ["-l"] if mac else ["-f", "%M"]
            cmd = ["/usr/bin/time", *timing, str(binary.resolve()),
                   "hier::entropy::write::"+test, "--ignored", "--exact",
                   "--nocapture", "--test-threads=1"]
            env = dict(os.environ, NEVE_BUFFER=mode, NEVE_ENTROPY_ROOT=str(inputs.resolve()), LC_ALL="C")
            child = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if child.returncode:
                raise RuntimeError(child.stdout+child.stderr)
            probe = re.search(r"probe (\d+) ([a-f0-9]{64})", child.stdout)
            counter = re.search(r"(\d+)\s+maximum resident set size" if mac else r"(?m)^(\d+)$",
                                child.stderr)
            if not (counter and probe):
                raise ValueError("missing probe or RSS counter")
            yield {"mode": mode, "run": run+1, size: int(probe[1]), "trial_sha256": probe[2],
                   "rss_bytes": int(counter[1])*(1 if mac else 1024)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--fast", action="store_true")
    choice.add_argument("--pool", action="store_true")
    args = parser.parse_args()
    rows = list(measure(args.binary, args.inputs, pool=args.pool, fast=args.fast))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
