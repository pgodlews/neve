"""Measure one verified write per process with the OS peak resident set counter."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import sys


def measure(binary, inputs):
    mac = sys.platform == "darwin"
    modes = ("range", "wide", "rans")
    for run in range(6):
        for mode in modes[run % 3:]+modes[:run % 3]:
            timing = ["-l"] if mac else ["-f", "%M"]
            cmd = ["/usr/bin/time", *timing, str(binary.resolve()),
                   "hier::entropy::write::memory_probe", "--ignored", "--exact",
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
            yield dict(mode=mode, run=run+1, event_bytes=int(probe[1]),
                       trial_sha256=probe[2], rss_bytes=int(counter[1])*(1 if mac else 1024))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(measure(args.binary, args.inputs))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
