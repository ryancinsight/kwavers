"""Check the exact Theia adapter against the Cargo artifacts used for tracking."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
with open(sys.argv[1]) as stream:
    artifacts = [
        a for a in map(json.loads, stream) if a["reason"] == "compiler-artifact"
    ]
theia = Path(sys.argv[2]).resolve()


def library(name, feature=None):
    # Select by Cargo provenance, never by the order of cached filenames.
    (path,) = [
        Path(f)
        for a in artifacts
        if a["target"]["name"] == name and (feature is None or feature in a["features"])
        for f in a["filenames"]
        if f.endswith(".rlib")
    ]
    return path


ty = library("tyche_core", "aequitas")
kw = library("kwavers_transducer")
hr = library("horae")
with tempfile.TemporaryDirectory() as tmp:
    th = Path(tmp) / "libtheia_features.rlib"
    exe = Path(tmp) / "cross"
    rustc = [
        "rustc",
        "--edition=2024",
        "-L",
        f"dependency={kw.parent}",
        "--extern",
        f"tyche_core={ty}",
        "--extern",
        f"horae={hr}",
        "-Copt-level=3",
        "-Ccodegen-units=1",
    ]
    subprocess.run(
        [
            *rustc,
            "--crate-name",
            "theia_features",
            "--crate-type=lib",
            "-Clinker-plugin-lto",
            theia,
            "-o",
            th,
        ],
        check=True,
    )
    subprocess.run(
        [sys.executable, here / "compile_probes.py", ty, kw, th, kw.parent, "--full"],
        cwd=tmp,
        check=True,
    )
    subprocess.run(
        [
            *rustc,
            "--extern",
            f"theia_features={th}",
            "--extern",
            f"kwavers_transducer={kw}",
            "-Clto",
            here / "cross.rs",
            "-o",
            exe,
        ],
        check=True,
    )
    subprocess.run([exe], check=True)
