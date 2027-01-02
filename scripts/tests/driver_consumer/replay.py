"""Run the independent Rust consumer on the registry baseline or a local release archive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import tomllib

from cohort import members

ROOT = Path(__file__).resolve().parent
CRATES_IO = "registry+https://github.com/rust-lang/crates.io-index"
DRIVER_PIN = tomllib.loads((ROOT / "Cargo.toml").read_text())["dependencies"]["kwavers-driver"]["version"]
assert DRIVER_PIN.startswith("=")
ELECTRA = {"electra-ac", "electra-circuit", "electra-board", "electra-board-field", "electra-network", "electra-schematic"}
ROWS = {
    "neither": (["--no-default-features"], []),
    "default": ([], ["default", "io"]),
    "transducer": (["--no-default-features", "--features", "kwavers"], ["kwavers"]),
    "both": (["--all-features"], ["default", "io", "kwavers"]),
}


def run(args, cwd, *, check=True):
    cmd = ["cargo", "+1.97.0", *args]
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=600)
    if check and result.returncode:
        raise RuntimeError(f"{cmd} failed\n{result.stdout}\n{result.stderr}")
    return result


def replay(options, stage):
    work = stage / "consumer"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("target", "__pycache__", ".git"))
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    version = DRIVER_PIN[1:]
    lockfile = work / "Cargo.lock"
    lockfile.unlink(missing_ok=True)
    candidates = {}
    if options.cohort:
        if not options.archive:
            raise ValueError("--cohort requires a Driver archive")
        records = members()
        version = records.pop("kwavers-driver")
        if version != DRIVER_PIN[1:]:
            raise ValueError("consumer must pin the exact Driver release")
        manifest = work / "Cargo.toml"
        patches = ["", "[patch.crates-io]"]
        for name, expected in sorted(records.items()):
            peer = options.archive.resolve().parent / f"{name}-{expected}.crate"
            folder = stage / "peers" / name
            with tarfile.open(peer, "r:gz") as contents:
                contents.extractall(folder, filter="data")
            source, = folder.glob("*/Cargo.toml")
            spec = tomllib.loads(source.read_text())["package"]
            if (spec["name"], spec["version"]) != (name, expected):
                raise ValueError(f"unexpected archive {peer}")
            candidates[name] = {"version": expected,
                                "sha256": hashlib.sha256(peer.read_bytes()).hexdigest()}
            patches.append(f"{name} = {{ path = {json.dumps(str(source.parent))} }}")
        manifest.write_text(manifest.read_text() + "\n".join(patches) + "\n")
    if options.archive:
        archive = options.archive.resolve()
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        with tarfile.open(archive, "r:gz") as contents:
            contents.extractall(stage / "archive", filter="data")
        crate, = (stage / "archive").glob("*/Cargo.toml")
        package = tomllib.loads(crate.read_text())["package"]
        assert (package["name"], package["version"]) == ("kwavers-driver", version)
        manifest = work / "Cargo.toml"
        pin = f'version = "{DRIVER_PIN}"'
        manifest.write_text(manifest.read_text().replace(
            pin, f'{pin}, path = {json.dumps(str(crate.parent))}'))
    # Resolve one fresh graph per replay. Every feature cell uses this exact graph.
    run(["generate-lockfile"], work)
    shutil.copyfile(lockfile, output / "Cargo.lock")
    lock = tomllib.loads(lockfile.read_text())
    tracked = ELECTRA | {"kwavers-driver", "kwavers-transducer", "aequitas", "eunomia"}
    providers = [p for p in lock["package"] if p["name"] in tracked]
    # Shared Board and Field types require one identity per provider.
    for provider in sorted(ELECTRA):
        entry, = (p for p in providers if p["name"] == provider)
        assert entry["source"] == CRATES_IO and entry["checksum"], entry
    for name, candidate in candidates.items():
        package, = (p for p in lock["package"] if p["name"] == name)
        assert package["version"] == candidate["version"] and "source" not in package, name
    driver_lock, = (p for p in providers if p["name"] == "kwavers-driver")
    assert driver_lock["version"] == version
    if not options.archive:
        assert driver_lock["source"] == CRATES_IO
        # Cargo verifies the downloaded .crate against the registry checksum.
        digest = driver_lock["checksum"]
    record = {"driver_version": version, "archive_sha256": digest,
              "origin": "unpacked local archive" if options.archive else "crates.io",
              "locked_providers": providers, "peer_archives": candidates, "rows": {}}
    all_pass = True
    for name, (flags, expected) in ROWS.items():
        metadata = json.loads(run(["metadata", "--format-version", "1", "--locked", *flags], work).stdout)
        packages = {p["id"]: p for p in metadata["packages"]}
        nodes = metadata["resolve"]["nodes"]
        driver, = (n for n in nodes if packages[n["id"]]["name"] == "kwavers-driver")
        assert sorted(driver["features"]) == expected
        local = sorted(p["name"] for p in packages.values() if p["source"] != CRATES_IO)
        expected_local = ["driver-qualification"]
        if options.archive:
            expected_local.append("kwavers-driver")
        if "kwavers" in expected:
            expected_local.extend(candidates)
        assert local == sorted(expected_local), local
        deps = sorted(packages[edge["pkg"]]["name"] for edge in driver["deps"])
        assert ELECTRA == {dep for dep in deps if dep.startswith("electra-")}, deps
        assert ("kwavers-transducer" in deps) == ("kwavers" in expected)
        assert any(packages[n["id"]]["name"] == "kwavers-transducer" for n in nodes) == ("kwavers" in expected)
        cmd = ["nextest", "run", "--locked", "--no-fail-fast", "--success-output", "immediate",
               "--hide-progress-bar", *flags]
        if options.cargo_test:
            cmd = ["test", "--locked", "--no-fail-fast", *flags]
        result = run(cmd, work, check=False)
        log = result.stdout + result.stderr
        (output / f"{name}.log").write_text(log)
        summary = next((line.strip() for line in reversed(log.splitlines()) if "tests run:" in line or "test result:" in line), "")
        record["rows"][name] = {"features": expected, "direct_dependencies": deps,
            "command": ["cargo", "+1.97.0", *cmd], "exit_code": result.returncode, "summary": summary}
        if result.returncode:
            print(log[-5000:], flush=True)
        print(f"{name}: {summary or log[-600:]}", flush=True)
        all_pass &= result.returncode == 0
    if options.bench:
        result = run(["bench", "--locked", "--bench", "representative"], work)
        record["benchmark"] = result.stdout.strip()
        print(record["benchmark"])
    (output / "results.json").write_text(json.dumps(record, indent=2) + "\n")
    return all_pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, help="Optional unpublished .crate to rehearse")
    parser.add_argument("--cohort", action="store_true", help="Require packaged workspace peers beside Driver")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--cargo-test", action="store_true", help="Use cargo test instead of nextest")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="driver-qualification-") as directory:
        stage = Path(directory)
        os.environ.setdefault("CARGO_TARGET_DIR", str(stage / "target"))
        raise SystemExit(0 if replay(args, stage) else 1)
