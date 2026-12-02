"""Replay the generated conformance transforms and compare every output byte."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import unittest


class ConformanceTransforms(unittest.TestCase):
    def test_replay_matches_expected_bytes(self):
        root = Path(__file__).resolve().parents[2]
        expected = json.loads((root / "scripts" / "transforms" / "expected.json").read_text())
        with TemporaryDirectory() as tmp:
            archive = Path(tmp) / "base.tar"
            with archive.open("wb") as output:
                subprocess.run(
                    ["git", "archive", expected["base"]],
                    cwd=root,
                    stdout=output,
                    check=True,
                )
            content = Path(tmp) / "content"
            content.mkdir()
            with tarfile.open(archive) as source:
                source.extractall(content, filter="data")
            for name in ("module-splits", "contiguous-history"):
                patch = root / "scripts" / "transforms" / f"{name}.patch"
                subprocess.run(["git", "apply", "--check", str(patch)], cwd=content, check=True)
                subprocess.run(["git", "apply", str(patch)], cwd=content, check=True)
                for relative, wanted in expected[name].items():
                    raw = (content / relative).read_bytes().replace(b"\r\n", b"\n")
                    actual = hashlib.sha256(raw).hexdigest()
                    self.assertEqual(actual, wanted, relative)


if __name__ == "__main__":
    unittest.main()
