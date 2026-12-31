"""Linux per-process peak RSS and CPU time for the ignored planar scale test.

Run from the workspace root. Case setup and sampled references are outside
the Rust apply timer. Resource counters include the full test process.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

def binary():
    command = ["cargo", "test", "--locked", "--release", "-p", "kwavers-solver",
               "--test", "planar_wideband", "--no-run", "--message-format=json"]
    output = subprocess.check_output(command, text=True)
    for line in output.splitlines():
        record = json.loads(line)
        if record.get("executable") and record["target"]["name"] == "planar_wideband":
            return Path(record["executable"])
    raise RuntimeError("test binary missing")

def run(path, k, n, eta, case):
    env = os.environ.copy()
    env.update(BEM_N=str(n), BEM_K=str(k))
    env.pop("BEM_ETA", None)
    if eta is not None:
        env["BEM_ETA"] = str(eta)
    argv = [str(path), "--ignored", "--exact", case, "--nocapture"]
    pid = os.posix_spawn(str(path), argv, env)
    _, status, usage = os.wait4(pid, 0)
    print(f"k={k} n={n} eta={eta} user={usage.ru_utime:.6f} "
          f"sys={usage.ru_stime:.6f} maxrss_kib={usage.ru_maxrss}", flush=True)
    if status:
        raise SystemExit(os.waitstatus_to_exitcode(status))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--k", type=float, nargs="+", default=[10., 100., 200., 500.])
    parser.add_argument("--eta", type=float)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--impedance-throughput", action="store_true",
                        help="fixed k=10, eta=2. Omits reference rows for timing")
    args = parser.parse_args()
    case = "scale"
    if args.impedance_throughput:
        case = "impedance_scale"
        args.k = [10.]
        args.eta = 2.
    if not sys.platform.startswith("linux"):
        parser.error("RSS units and wait4 are for Linux")
    if args.repeat < 1:
        parser.error("repeat must be positive")
    exe = args.binary or binary()
    for _ in range(args.repeat):
        for k in args.k:
            for n in [100000, 200000, 400000, 800000, 1600000]:
                run(exe, k, n, args.eta, case)
