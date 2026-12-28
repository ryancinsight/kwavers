"""Compare release binaries on one host. Build in isolation from workspace dev features."""
import hashlib
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import tomllib

bins = []
for label in ("baseline", "candidate"):
    root = Path(label).resolve()
    work = Path("probe-" + label)
    work.mkdir()
    shutil.copy(root / "Cargo.lock", work)
    lock = tomllib.loads((work / "Cargo.lock").read_text())
    analysis, = [p for p in lock["package"] if p["name"] == "kwavers-analysis"]
    version = max(dep.split()[1] for dep in analysis["dependencies"]
                  if dep.startswith("tyche-core "))
    print(label, "tyche-core", version, flush=True)
    (work / "Cargo.toml").write_text(f"""[workspace]
[package]
name = "replay"
edition = "2024"
version = "0.0.0"
[[bin]]
name = "replay"
path = "main.rs"
[dependencies]
mnemosyne = {{ package = "mnemosyne-memory", version = "=0.12.0", default-features = false }}
kwavers-analysis = {{ path = "{root.as_posix()}/crates/kwavers-analysis" }}
leto = {{ version = "0.52.2", default-features = false, features = ["std"] }}
""")
    shutil.copy(Path(__file__).with_name("main.rs"), work)
    subprocess.run(["cargo", "build", "--release"], cwd=work, check=True)
    resolved = tomllib.loads((work / "Cargo.lock").read_text())
    assert any(p["name"] == "tyche-core" and p["version"] == version
               for p in resolved["package"])
    bins.append(work / "target/release" / ("replay.exe" if os.name == "nt" else "replay"))

payloads = [subprocess.check_output([exe, "samples"]) for exe in bins]
assert payloads[0] and payloads[0] == payloads[1], "seeded output changed"
print("replay bytes and SHA256", len(payloads[0]), hashlib.sha256(payloads[0]).hexdigest())
times = [[], []]
for i in range(22):
    rows = [None, None]
    for j in (i % 2, 1 - i % 2):
        rows[j] = list(map(int, subprocess.check_output([bins[j]]).split()))
        times[j].append(rows[j][0])
    assert all(b <= a for a, b in zip(rows[0][1:], rows[1][1:])), rows
    print("base, candidate (ns, allocations, reallocations, bytes)", *rows)
ratios = [b / a for a, b in zip(*times)]
print("median ns", *map(statistics.median, times), "median paired ratio", statistics.median(ratios))
# Require a consistent slowdown before failing on shared hosts.
if statistics.median(ratios) > 1.10 and sum(r > 1 for r in ratios) >= 18:
    raise SystemExit("sustained performance regression")
