"""Independent Rayleigh reference for symphony.rs. Lengths in mm.
Run with NumPy and SciPy. No table measurements enter this calculation.
"""
import numpy as np
from scipy.optimize import minimize, brentq

K = 2 * np.pi * 524 / 1480
TARGETS = [(0, 0, 40), (0, -80, 40), (0, 0, 100), (0, 0, 170), (-80, -80, 170)]


def reference(target, pitch, order=3):
    tiles = [(i - 3.5, j - 3.5) for i in range(8) for j in range(8)]
    for radius, n in ((4.5, 2), (5.5, 1)):
        for sign in (-1, 1):
            for u in range(-n, n+1):
                tiles.extend([(sign * radius, u), (u, sign * radius)])
    offsets = np.indices((8, 8)).reshape(2, -1).T - 3.5
    centers = (pitch * np.array(tiles)[:, None] + 1.5 * offsets).reshape(-1, 2)
    r = np.sqrt(((centers - target[:2])**2).sum(axis=1) + target[2]**2)
    nodes, w = np.polynomial.legendre.leggauss(order)
    x, y = (centers[:, None] + 0.6 * np.array(np.meshgrid(nodes, nodes)).reshape(2, -1).T).reshape(-1, 2).T
    drive = (np.exp(-1j*K*r[:, None]) * np.outer(w, w).ravel()).ravel()

    def pressure(p):
        d = np.sqrt((x-p[0])**2 + (y-p[1])**2 + p[2]**2)
        return abs(np.sum(drive * np.exp(1j*K*d) / d))

    result = minimize(lambda p: -pressure(p), target, method='Nelder-Mead',
                      options={'xatol': 1e-6, 'initial_simplex': target + np.vstack((np.zeros(3), np.eye(3)*0.2))})
    assert result.success
    peak = result.x
    axis = target / np.linalg.norm(target)
    lateral = np.array([1., 0., 0.]) if target[0] == 0 else np.array([1., -1., 0.])/np.sqrt(2)
    widths = []
    for direction in [lateral, np.cross(axis, lateral), axis]:
        def residual(t):
            return pressure(peak + t * direction) + result.fun/2
        widths.append(sum(brentq(lambda t: residual(sign*t), 0, 60) for sign in (-1, 1)))
    return peak, np.array(widths), -result.fun


if __name__ == '__main__':
    for pitch in (14, 13, 12):
        for target in TARGETS:
            peak, widths, amplitude = reference(np.array(target, dtype=float), pitch)
            if target == TARGETS[0]:
                baseline = amplitude
            print(pitch, target, peak, widths, 20*np.log10(amplitude/baseline), flush=True)
