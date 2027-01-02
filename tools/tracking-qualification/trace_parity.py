"""Replay the same variable-rate, variable-noise inputs against both complete probes."""

import numpy as np
import hashlib, io, subprocess, sys

rng = np.random.default_rng(2329)
t = np.cumsum(rng.choice([1e-4, 0.01, 0.03125, 0.12, 0.5], size=2048))
sigma = rng.choice([1e-6, 1e-4, 0.01, 0.35], size=t.size)
z = np.sin(t[:, None] * np.arange(1, 13)[None, :] * 0.07) + sigma[:, None] * rng.normal(
    size=(len(t), 12)
)
s = io.StringIO()
np.savetxt(s, np.column_stack([t, sigma, z]), fmt="%.17g")


def run(binary):
    out = subprocess.run(
        [binary, "trace"], input=s.getvalue().encode(), capture_output=True, check=True
    ).stdout
    assert np.loadtxt(io.BytesIO(out)).shape == (2048, 28)
    print(binary, hashlib.sha256(out).hexdigest())
    return out


assert run(sys.argv[1]) == run(sys.argv[2])
print("PASS byte equality for the complete traces, 2048 frames, 28 values per frame")
