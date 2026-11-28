"""Transport-only checks. The numeric patterns carry no acoustic reference values."""

import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import triplet_fixture as fixture


class TripletFixtureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "original"
        self.source.mkdir()
        self.package = self.root / "fixture.zip"
        self.output = self.root / "extracted"

    def populate(self):
        for index, name in enumerate(fixture.NAMES):
            rows = 41 if name.startswith("rf_a2_") else 32
            array = np.full((rows, 1800), index, dtype="<f8")
            np.save(self.source / name, array)

    def test_reproducible_round_trip(self):
        self.populate()
        digest = fixture.pack(self.source, self.package)
        self.assertEqual(digest, fixture.pack(self.source, self.root / "second.zip"))
        fixture.unpack(self.package, digest, self.output)
        self.assertEqual(len(list(self.output.iterdir())), 16)
        for path in self.source.iterdir():
            self.assertEqual(path.read_bytes(), (self.output / path.name).read_bytes())
        with self.assertRaises(FileExistsError):
            fixture.pack(self.source, self.package)
        with self.assertRaises(FileExistsError):
            fixture.unpack(self.package, digest, self.output)

    def test_rejects_missing_phase(self):
        self.populate()
        (self.source / "rf_a2b5_ph180.npy").unlink()
        with self.assertRaisesRegex(ValueError, "rf_a2b5_ph180.npy"):
            fixture.pack(self.source, self.package)
        self.assertFalse(self.package.exists())

    def test_rejects_wrong_digest(self):
        self.populate()
        fixture.pack(self.source, self.package)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            fixture.unpack(self.package, "0" * 64, self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_stale_member_hash_and_wrong_inventory(self):
        self.populate()
        fixture.pack(self.source, self.package)
        with ZipFile(self.package) as original:
            for error in ("manifest", "member"):
                with self.subTest(error=error):
                    altered = self.root / f"{error}.zip"
                    with ZipFile(altered, "w") as target:
                        for name in original.namelist():
                            data = original.read(name)
                            if name == fixture.MANIFEST and error == "manifest":
                                record = json.loads(data)
                                record["files"][-1]["sha256"] = "0" * 64
                                data = json.dumps(record).encode()
                            if name == fixture.NAMES[-1] and error == "member":
                                continue
                            target.writestr(name, data)
                    digest = hashlib.sha256(altered.read_bytes()).hexdigest()
                    with self.assertRaisesRegex(ValueError, error):
                        fixture.unpack(altered, digest, self.output)
                    self.assertFalse(self.output.exists())

    def test_rejects_incompatible_arrays(self):
        for array in (
            np.zeros((32, 1800), dtype=">f8"), np.zeros((32, 1800), dtype="<f4"),
            np.zeros((32, 1800), order="F"), np.zeros((31, 1800)), np.zeros((32, 1799)),
            np.zeros((32, 1800, 1)), np.full((32, 1800), np.nan),
        ):
            with self.subTest(shape=array.shape, dtype=array.dtype, strides=array.strides):
                stream = io.BytesIO()
                np.save(stream, array)
                with self.assertRaises(ValueError):
                    fixture.inspect_rf("layout.npy", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
