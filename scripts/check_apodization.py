"""Compare release-build aperture weights and pressures against independent references."""
import subprocess
import sys

import numpy as np
from scipy.signal.windows import kaiser


def check(binary):
    data = subprocess.check_output([binary, "weights"])
    weights = np.frombuffer(data, dtype="<f8")
    offset = 0
    worst = 0.0
    for n in [1, 2, 3, 8, 9, 31, 64, 127, 256, 1024, 4097, 65536]:
        for beta in [0.0, 5.0, 8.6, 14.0]:
            got = weights[offset:offset + n]
            offset += n
            ref = kaiser(n, beta, sym=True)
            np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12, equal_nan=False)
            np.testing.assert_array_equal(got, got[::-1])
            worst = max(worst, np.max(np.abs(got - ref)))
            if beta == 0:
                np.testing.assert_array_equal(got, np.ones(n))
            if n == 64:
                # Half-wavelength pitch, one-way pressure, visible positive direction cosines.
                expected = np.abs(np.fft.rfft(ref, 65536)) / ref.sum()
                actual = np.empty_like(expected)
                for j in range(0, actual.size, 1024):
                    u = np.arange(j, min(j + 1024, actual.size)) / 32768
                    phase = np.pi * u[:, None] * np.arange(n)
                    actual[j:j + u.size] = np.abs(np.exp(1j * phase) @ got) / got.sum()
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, equal_nan=False)
                null = np.flatnonzero(np.diff(actual) > 0)[0]
                peak_db = 20 * np.log10(actual[null:].max())
                print(f"beta={beta} peak_sidelobe_dB={peak_db:.6f}")
    if offset != weights.size:
        raise ValueError("unexpected trailing weight data")
    print(f"weights={offset} max_abs_error={worst:.4e}")


if __name__ == "__main__":
    check(sys.argv[1])
