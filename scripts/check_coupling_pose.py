"""Independent CW angular-spectrum check of tests/coupling_pose.rs.

Run with k-wave-python 0.7.2, NumPy and SciPy. In homogeneous water a
baffled aperture's outgoing pressure spectrum equals the spectrum of
rho*c*v_n multiplied by k/kz. Integrate each rectangular face analytically
(sinc), sample its spectrum and propagate the resulting pressure plane with
k-Wave. Translations and tilts are represented by inverse-transforming the
target before propagation. Normalization uses the full aligned aperture at
every resolution. This is a numerical check, without tissue or bubbles.
"""
from inspect import unwrap

import numpy as np
from kwave.utils.angular_spectrum_cw import angular_spectrum_cw

FREQ = 1_000_000
SPEED = 1480
K = 2 * np.pi * FREQ / SPEED
Z = 0.040
SIDE = 0.0009
CENTRES = (np.arange(24) - 11.5) * 0.001
POSES = [(0, 0), (0.001, 0), (0, 2), (0.001, 2)]
CONTACTS = [np.ones(24), abs(CENTRES) < 0.006, CENTRES < 0]
# 8 x 8 Gauss-Legendre Rayleigh pressure ratios in the Rust integration test.
REFERENCE = np.array([
    [1.0, 0.77319921, 0.58781007, 0.08187551],
    [0.51137468, 0.47897200, 0.44960307, 0.34232236],
    [0.5, 0.47332088, 0.44711449, 0.34713610],
])


def rayleigh():
    """Recompute the reference with a finite-face quadrature."""
    centre = np.stack(np.meshgrid(CENTRES, CENTRES), axis=-1).reshape(-1, 2)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    offsets = np.stack(np.meshgrid(nodes, nodes), axis=-1).reshape(-1, 2)
    surface = centre[:, None, :] + SIDE / 2 * offsets
    weights = np.outer(weights, weights).ravel()
    distance = np.sqrt((centre**2).sum(axis=1) + Z**2)
    values = np.empty_like(REFERENCE)
    for col, (offset, tilt) in enumerate(POSES):
        angle = np.deg2rad(tilt)
        x = -offset * np.cos(angle) - Z * np.sin(angle)
        z = -offset * np.sin(angle) + Z * np.cos(angle)
        r = np.sqrt(((surface - [x, 0])**2).sum(axis=-1) + z**2)
        field = (weights * np.exp(1j * K * (r - distance[:, None])) / r).sum(axis=1)
        for row, contact in enumerate(CONTACTS):
            values[row, col] = abs((field.reshape(24, 24) * contact).sum())
    return values / values[0, 0]


def evaluate(samples, dx):
    u = np.fft.fftfreq(samples, dx)
    radial = np.hypot(u[:, None], u) * (2 * np.pi / K)
    # Taper grazing waves smoothly before k/kz becomes singular. The
    # 40 mm range and 24 mm aperture limit direct ray angles to < 30 deg.
    window = np.cos(np.pi / 2 * np.clip((radial - 0.70) / 0.22, 0, 1)) ** 2
    impedance = np.where(radial < 0.92, window / np.sqrt(np.maximum(
        1.0 - radial**2, 0.01)), 0.0)
    face = np.exp(-2j * np.pi * np.outer(u, CENTRES))
    face *= (SIDE / dx * np.sinc(SIDE * u))[:, None]
    # k-Wave's CW propagator has the opposite phase sign to Kwavers.
    phases = np.exp(1j * K * np.sqrt(
        CENTRES[:, None] ** 2 + CENTRES**2 + Z**2))
    ratios = np.empty_like(REFERENCE)
    for row, contact in enumerate(CONTACTS):
        spectrum = (face @ (contact[:, None] * phases) @ face.T) * impedance
        for col, (offset, tilt) in enumerate(POSES):
            angle = np.deg2rad(tilt)
            x = -offset * np.cos(angle) - Z * np.sin(angle)
            z = -offset * np.sin(angle) + Z * np.cos(angle)
            plane = np.fft.ifft2(spectrum * np.exp(2j * np.pi * u * x)[:, None])
            # 0.7.2's runtime annotations reject complex planes and integer
            # FFT lengths despite the implementation supporting both.
            result = unwrap(angular_spectrum_cw)(
                plane, dx, float(z), FREQ, SPEED,
                angular_restriction=False, fft_length=samples)
            ratios[row, col] = abs(result[0, 0, 0])
    return ratios / ratios[0, 0]


if __name__ == "__main__":
    np.testing.assert_allclose(rayleigh(), REFERENCE, atol=5e-9, rtol=0)
    for size, spacing in [(256, 0.0005), (512, 0.0005), (1024, 0.00025)]:
        found = evaluate(size, spacing)
        print(size, spacing, found, "max abs error", abs(found - REFERENCE).max())
    np.testing.assert_allclose(found, REFERENCE, atol=0.0002, rtol=0)
