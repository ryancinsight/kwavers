"""A sound-speed volume as MATLAB saves it with `-v7.3`.

`matlab_v73_phantom.mat` is for the tests of the breast phantom loader. h5py writes
the HDF5 file, and this script the 512 bytes that MATLAB puts before it. In MATLAB,
`sos` is a 2 x 3 x 4 array of km/s with sos(i, j, k) = 1.45 + (i + 10 j + 100 k) / 1000
from i = j = k = 0, but 1.5 for k > 1: that chunk was never written and has the fill
value.

Regenerate with `uv run --script tests/data/generate_matlab_v73_phantom.py`.
"""

# /// script
# requires-python = ">=3.13"
# dependencies = ["h5py==3.16.0", "numpy==2.5.3"]
# ///
from pathlib import Path

import h5py
import numpy as np

HEADER = 512


def main():
    path = Path(__file__).with_name("matlab_v73_phantom.mat")
    k, j, i = np.meshgrid(range(4), range(3), range(2), indexing="ij")
    speed = 1.45 + (i + 10 * j + 100 * k) / 1000
    with h5py.File(path, "w", libver="earliest", userblock_size=HEADER) as file:
        dataset = file.create_dataset(
            "sos",
            speed.shape,
            "<f8",
            chunks=(2, 3, 2),
            compression="gzip",
            fillvalue=1.5,
        )
        dataset[:2] = speed[:2]
        dataset.attrs["MATLAB_class"] = np.bytes_("double")
        dataset.attrs["dx_mm"] = 0.8
    text = b"MATLAB 7.3 MAT-file, Platform: GLNXA64, Created on: Sat Dec 26 2026 HDF5 schema 1.00 ."
    with path.open("r+b") as file:
        # Version 0x0200, and "MI" as a little-endian number.
        file.write(text.ljust(124) + b"\x00\x02IM")

    with h5py.File(path) as file:
        speed[2:] = 1.5
        assert np.array_equal(file["sos"][:], speed)


if __name__ == "__main__":
    main()
