"""Check binary32 Mie components against independent half-integer Bessel values."""

import math
import struct
import subprocess
import sys

from mpmath import mp


def f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def unit_radius_cases():
    for x in (1e-35, 1e-30, 1e-26, 1e-12, 1e-9, 1e-6, 1e-4, 0.01, 0.1, 0.5,
              1, 1.99999, 2, 2.00001, 3.1415927, 4.4934096, 6, 8, 10, 20, 30,
              42.75, 80, 117, 118):
        for scale, density in ((4.3, 1.2), (2, 1000), (1.0001, 1000),
                               (0.99, 999.99), (0.5, 1200), (1, 1000)):
            yield f32(x), f32(f32(x) * f32(scale)), f32(density)
    for triple in (
        (1e-6, 4.3e-6, 1.2), (0.01, 0.043, 1.2), (0.4, 1.72, 1.2),
        (1, 4.3, 1.2), (2, 8.6, 1.2), (7, 3, 998), (16, 61, 1.2),
        (32, 121, 1.2), (50, 40, 850), (95, 340, 1.2), (117, 400, 1.2),
        (118, 420, 1.2), (0.1, 0.1, 1000), (7, 7, 1000), (1, 1.001, 1000),
        (118, 0.1, 1.2), (200, 1, 1.2), (400, 10, 1000), (100, 1e-8, 1000),
        (1e-35, 5, 1.2), (10, 1e-30, 1.2), (100, 0.01, 1.2),
        (1e-38, 42, 998), (10, 1e-35, 1.2), (1e-7, 1e-30, 1000),
        (1e-12, 4e-12, 1.2), (1e-26, 4e-26, 1.2),
    ):
        yield tuple(map(f32, triple))


def step(value, count):
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return struct.unpack("<f", struct.pack("<I", bits + count))[0]


def physical_cases():
    # Directly exercise the physical arguments, including the 2i/k_l factor.
    for frequency in (180_000, 220_000, 1_000_000, 2_000_000, 7_500_000):
        omega = 2 * math.pi * frequency
        for radius in (0.25e-6, 1e-6, 5e-6, 0.000125, 0.002, 0.004):
            for c_l, c_b, rho_l, rho_b in ((1500, 343, 998.2, 1.204),
                                           (1540, 1550, 1025, 1020)):
                yield tuple(map(f32, (omega/c_l, omega/c_b, rho_l, rho_b, radius)))


def cases():
    for x, y, d in unit_radius_cases():
        yield x, y, 1000.0, d, 1.0
    yield from physical_cases()
    for x in (0.001, 0.5, 1, 1.5, 2, 4, 5, 10, 20, 40, 60, 80, 95, 96, 99, 117, 118, 125, 200, 400):
        k = f32(x)
        next_k = step(k, 1)
        next_rho = step(1000.0, 1)
        for y, d in ((next_k, 1000), (k, next_rho), (next_k, next_rho)):
            yield k, y, 1000.0, d, 1.0
    for x in (40., 60., 80., 117., 118., 125., 200., 400.):
        for y, density in ((4.3*x, 1.2), (0.99*x, 999.99)):
            yield x, f32(y), 1000.0, f32(density), 1.0
    # Short and long cache limits, cube-root margin and weak-contrast switch.
    for x in (1.953125, 8.0, 12.0, 27.0, 64.0, 91.0, 92.0, 125.0):
        for offset in (-1, 0, 1):
            k = step(x, offset)
            yield k, f32(4.3*k), 1000.0, f32(1.2), 1.0
    # Test the nearest binary32 values on both sides of the expansion
    # boundary, including the switch to reusing the exterior sequence.
    for k in (0.125, 1., 1.953125, 2., 10., 40., 91., 92., 117., 118., 125., 200., 400.):
        last = math.ceil(k) + max(10, math.ceil(8 * mp.cbrt(k)))
        for sign in (-1, 1):
            y = f32(k * (1 + sign * 0.04 / (last + 1)))
            for offset in (-1, 0, 1):
                yield k, step(y, offset), 1000.0, step(1000.0, sign), 1.0
    for k in (17.0, 91.0, 117.0):
        last = math.ceil(k) + math.ceil(8 * mp.cbrt(k))
        for sign in (-1, 1):
            y = f32(k * (1 + sign * 1e-2 / (last + 1)))
            for offset in (-1, 0, 1):
                yield k, step(y, offset), 1000.0, step(1000.0, sign), 1.0
    # Keep the original fixed-order boundary cases as well.
    for width in (1e-3, 1e-2):
        for k in (0.25, 2.0, 17.0, 117.0):
            for sign in (-1, 1):
                y = f32(k * (1 + sign * width / (math.ceil(k) + 11)))
                for offset in (-1, 0, 1):
                    yield k, step(y, offset), 1000.0, step(1000.0, sign), 1.0


def reference(k_l, k_b, rho_l, density, radius):
    # Use more orders than the solver and check convergence after ten
    # additional terms. Differentiate using the next order and divide
    # complex values directly at 100 digits.
    k_l, k_b, rho_l, density, radius = map(mp.mpf, (k_l, k_b, rho_l, density, radius))
    x, y = k_l * radius, k_b * radius
    last = math.ceil(x) + max(20, math.ceil(10 * mp.cbrt(x))) + 10

    def orders(arg, func):
        scale = mp.sqrt(mp.pi / (2 * arg))
        return [scale * func(n + 0.5, arg) for n in range(last + 2)]

    def derivative(seq, n, arg):
        return (n + 1) * seq[n] - arg * seq[n + 1]

    j = orders(x, mp.besselj)
    h = orders(x, mp.hankel1)
    u = orders(y, mp.besselj)
    total = 0
    for n in range(last + 1):
        a = density * u[n]
        b = rho_l * derivative(u, n, y)
        numerator = a * derivative(j, n, x) - b * j[n]
        denominator = a * derivative(h, n, x) - b * h[n]
        total -= (-1)**n * (2*n + 1) * numerator / denominator
        if n == last - 10:
            earlier = 2j * total / k_l
    result = 2j * total / k_l
    rounded = f32(result.real), f32(result.imag)
    if rounded != (f32(earlier.real), f32(earlier.imag)):
        raise AssertionError(f"reference has not converged at {x}, {y}")
    return rounded


def check_spherical(exe):
    # Include (26, 1e-6), transition orders, and the cancellation at (39, 42.75).
    xs = sorted({i / 4 for i in range(1, 241)} | {10**(-i / 10) for i in range(61)})
    rows = subprocess.run(
        [exe, "--spherical"], input="".join(f"{x}\n" for x in xs),
        text=True, capture_output=True, timeout=60, check=True,
    ).stdout.splitlines()
    peaks = [0.0, 0.0, 0.0]
    points = ((x, n) for x in xs for n in range(41))
    for (x, n), row in zip(points, rows, strict=True):
        scale = mp.sqrt(mp.pi / (2 * mp.mpf(x)))
        j = float(scale * mp.besselj(n + 0.5, x))
        y = float(scale * mp.bessely(n + 0.5, x))
        for i, (got, ref) in enumerate(zip(map(float, row.split()), (j, y, j), strict=True)):
            if not math.isfinite(ref) or abs(ref) < sys.float_info.min:
                raise AssertionError(f"reference outside normal range at {n=} {x=}")
            error = abs((got - ref) / ref)
            if not math.isfinite(got) or error > 1e-12:
                raise AssertionError(f"column {i} at {n=} {x=} got {got}, expected {ref}")
            peaks[i] = max(peaks[i], error)
    print(f"Spherical: {len(rows)} points, peak relative errors (j, y, sequence) {peaks}")


def main():
    mp.dps = 100
    check_spherical(sys.argv[1])
    physical = "".join(" ".join(map(str, row)) + "\n" for row in physical_cases())
    subprocess.run([sys.argv[1], "--physical"], input=physical, text=True, check=True, timeout=120)
    inputs = list(dict.fromkeys(cases()))
    data = "".join(" ".join(map(str, row)) + "\n" for row in inputs)

    def evaluate(mode):
        output = subprocess.run(
            [sys.argv[1], mode], input=data, text=True, capture_output=True,
            timeout=60, check=True,
        ).stdout.splitlines()
        return [tuple(map(int, row.split())) for row in output]

    base = evaluate("--oracle-base")
    head = evaluate("--oracle")
    exact = old_failures = old_nonfinite = 0
    for args, old, new in zip(inputs, base, head, strict=True):
        expected = reference(*args)
        for want, prior, raw in zip(expected, old, new, strict=True):
            previous = struct.unpack("<f", struct.pack("<I", prior))[0]
            got = struct.unpack("<f", struct.pack("<I", raw))[0]
            want_bits = struct.unpack("<I", struct.pack("<f", want))[0]
            if not math.isfinite(previous):
                old_nonfinite += 1
            elif previous != want and (want == 0 or abs(want_bits - prior) > 1):
                old_failures += 1
            if want == got:
                exact += 1
            elif not math.isfinite(got) or want == 0 or abs(want_bits - raw) > 1:
                raise AssertionError(f"{args} got {got}, expected {want}")
    print(f"Base components: {old_nonfinite} nonfinite, {old_failures} finite outside tolerance")
    print(f"Candidate: {len(inputs)} unique cases, {exact}/{2 * len(inputs)} components exact")


if __name__ == "__main__":
    main()
