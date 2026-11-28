"""Pack original Stage 1 RF or verify and unpack a pinned triplet-pulse fixture."""

import argparse
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile, ZipFile, ZipInfo

import numpy as np


NAMES = tuple(
    f"rf_{tag}_ph{phase}.npy"
    for tag in ("a2", "a2b2", "a2b3", "a2b5")
    for phase in (0, 120, 240, 180)
)
MANIFEST = "manifest.json"


def inspect_rf(name, data):
    """Validate the layout consumed by load_phase and fingerprint the original bytes."""
    stream = io.BytesIO(data)
    version = np.lib.format.read_magic(stream)
    if version not in ((1, 0), (2, 0), (3, 0)):
        raise ValueError(f"{name}: unsupported NPY version {version}")
    width = 2 if version == (1, 0) else 4
    size = int.from_bytes(stream.read(width), "little")
    if size > 1 << 20 or size > len(data) - stream.tell():
        raise ValueError(f"{name}: invalid NPY header size")
    encoding = "utf-8" if version == (3, 0) else "latin-1"
    header = ast.literal_eval(stream.read(size).decode(encoding).strip())
    if not isinstance(header, dict) or set(header) != {"descr", "fortran_order", "shape"}:
        raise ValueError(f"{name}: invalid NPY header")
    # consus-npy 0.5.0 reads f64 payloads little-endian. The parity test
    # indexes values() as row-major regardless of the NPY storage-order flag.
    if header["descr"] not in ("<f8", "=f8") or header["fortran_order"] is not False:
        raise ValueError(f"{name}: parity loader requires little-endian row-major float64")
    shape = header["shape"]
    if not isinstance(shape, tuple) or len(shape) != 2 or any(type(n) is not int for n in shape):
        raise ValueError(f"{name}: expected a rank-two receiver-by-time array")
    rows, samples = shape
    if rows < 32 or samples != 1800 or len(data) - stream.tell() != rows * samples * 8:
        raise ValueError(f"{name}: invalid RF shape {shape} or payload length")
    aperture = np.frombuffer(data, dtype="<f8", count=32 * samples, offset=stream.tell())
    if not np.isfinite(aperture).all():
        raise ValueError(f"{name}: non-finite sample in the aperture")
    return {
        "name": name, "shape": list(shape), "dtype": header["descr"],
        "fortran_order": False, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
    }


def manifest(entries):
    return {
        "schema": "kwavers.triplet.stage2.rf/1",
        "sampling_interval_ns_required": 30,
        "files": entries,
    }


def write_member(archive, name, data):
    # Fixed DOS epoch, Unix permissions, and uncompressed bytes make a stable digest.
    info = ZipInfo(name)
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    archive.writestr(info, data)


def pack(source, output):
    missing = [name for name in NAMES if not (source / name).is_file()]
    if missing:
        raise ValueError("missing RF files: " + ", ".join(missing))
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "bundle.zip"
        with ZipFile(staged, "w") as archive:
            entries = []
            for name in NAMES:
                data = (source / name).read_bytes()
                entries.append(inspect_rf(name, data))
                write_member(archive, name, data)
            payload = json.dumps(manifest(entries), indent=2) + "\n"
            write_member(archive, MANIFEST, payload.encode("utf-8"))
        with staged.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        os.link(staged, output)  # install the complete archive without replacing another file
    return digest


def unpack(source, approved_digest, output):
    if output.exists():
        raise FileExistsError(output)
    with source.open("rb") as handle, tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        if hashlib.file_digest(handle, "sha256").hexdigest() != approved_digest.lower():
            raise ValueError("package SHA-256 mismatch")
        handle.seek(0)
        staged = Path(tmp) / "rf"
        staged.mkdir()
        with ZipFile(handle) as archive:
            if sorted(archive.namelist()) != sorted((*NAMES, MANIFEST)):
                raise ValueError("unexpected, duplicate or missing archive member")
            entries = []
            for name in NAMES:
                data = archive.read(name)
                entries.append(inspect_rf(name, data))
                (staged / name).write_bytes(data)
            if json.loads(archive.read(MANIFEST)) != manifest(entries):
                raise ValueError("RF files differ from the v1 manifest")
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    producer = commands.add_parser("pack")
    producer.add_argument("stage1_out", type=Path)
    producer.add_argument("archive", type=Path)
    consumer = commands.add_parser("unpack")
    consumer.add_argument("archive", type=Path)
    consumer.add_argument("approved_sha256")
    consumer.add_argument("new_directory", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "pack":
            print(f"{pack(args.stage1_out, args.archive)}  {args.archive.name}")
        else:
            unpack(args.archive, args.approved_sha256, args.new_directory)
    except (ValueError, OSError, SyntaxError, BadZipFile) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
