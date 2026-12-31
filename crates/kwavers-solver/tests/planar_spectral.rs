use kwavers_solver::forward::bem::planar::{Medium, Segment};
use std::f64::consts::PI;
#[test]
fn check_images() {
    let mut worst = 0f64;
    let mut trace = 0f64;
    for k in [0.2 * PI, 2., 10., 40. * PI] {
        for eta in [0.5, 2., 10.] {
            let m = Medium::new(k, Some(eta)).unwrap();
            for (x, h) in [(0.03, 0.08), (0.23, 0.7), (0., 0.1)] {
                for s in -8..=8 {
                    let v = m.reaction(x, h, s).unwrap();
                    let r = m.quadrature(x, h, s, 256).unwrap();
                    let err = (v - r).norm() / r.norm();
                    worst = worst.max(err);
                    assert!(err < 1e-9, "{k} {eta} {x} {h} {s} {v} {r} {err:e}");
                    if eta == 2. && s == 0 {
                        assert!(err < 6e-11)
                    }
                }
                let g = m.green([x, 0.], [0., h]).unwrap();
                let z = complex_bessel::Complex::new(0., eta);
                let e = (g.target[1] + z * g.value).norm() / ((k + eta) * g.value.norm());
                trace = trace.max(e);
                assert!(e < 1e-10, "{e:e}");
            }
        }
        let rigid = Medium::new(k, Some(0.))
            .unwrap()
            .reaction(0.37, 0.08, 0)
            .unwrap();
        let image = Medium::new(k, None)
            .unwrap()
            .green([0.37, 0.08], [0., 0.])
            .unwrap()
            .value;
        assert!((rigid - image).norm() < 1.5e-12 * image.norm());
        let soft = |e| {
            (Medium::new(k, Some(e))
                .unwrap()
                .reaction(0.37, 0.08, 0)
                .unwrap()
                + image)
                .norm()
        };
        assert!((soft(1e6) / soft(2e6) - 2.).abs() < 0.002);
    }
    eprintln!("612 signed orders max_relative={worst:e} max_trace={trace:e}");
}
#[test]
fn panel_and_derivatives() {
    let m = Medium::new(2., Some(2.)).unwrap();
    let a = Segment::new([0.2, 0.3], [0.22, 0.3]).unwrap();
    assert!(a.entry(m, a).unwrap().is_finite());
    let x = [0.1, 0.4];
    let y = a.midpoint();
    let g = m.green(x, y).unwrap();
    for j in 0..2 {
        let mut p = y;
        let mut q = y;
        p[j] += 1e-6;
        q[j] -= 1e-6;
        let d = (m.green(x, p).unwrap().value - m.green(x, q).unwrap().value) / 2e-6;
        assert!((g.source[j] - d).norm() < 2e-9);
    }
    assert!(m.green(x, x).is_err());
    assert!(Medium::new(2., Some(-1.)).is_err());
    assert!(m.reaction(0., 0., 0).is_err());
}
/// Controls obtained from scripts/check_sommerfeld.py, independently
/// integrating the rotated line image, not the spectral density fit.
#[test]
fn line_images() {
    for (k, x, h, re, im) in [
        (
            6.28318530717958623e-01,
            2.99999999999999989e-02,
            8.00000000000000017e-02,
            -5.89205981751175709e-02,
            1.30114769231222921e-01,
        ),
        (
            6.28318530717958623e-01,
            2.30000000000000010e-01,
            6.99999999999999956e-01,
            -9.80164640485154670e-02,
            -6.57046584576348319e-02,
        ),
        (
            6.28318530717958623e-01,
            0.00000000000000000e+00,
            1.00000000000000006e-01,
            -7.00403644793944347e-02,
            1.16248967717690374e-01,
        ),
        (
            6.28318530717958623e-01,
            3.69999999999999996e-01,
            8.00000000000000017e-02,
            -2.10038138385781309e-01,
            -1.52462675138297435e-02,
        ),
        (
            2.00000000000000000e+00,
            2.99999999999999989e-02,
            8.00000000000000017e-02,
            4.87179759094672829e-02,
            1.40802536677594153e-01,
        ),
        (
            2.00000000000000000e+00,
            2.30000000000000010e-01,
            6.99999999999999956e-01,
            -2.10941611624754603e-02,
            -6.27627690181787722e-03,
        ),
        (
            2.00000000000000000e+00,
            0.00000000000000000e+00,
            1.00000000000000006e-01,
            3.68963290058017396e-02,
            1.29445627558759047e-01,
        ),
        (
            2.00000000000000000e+00,
            3.69999999999999996e-01,
            8.00000000000000017e-02,
            -9.02980808173960287e-02,
            -9.82438215216898704e-03,
        ),
        (
            1.00000000000000000e+01,
            2.99999999999999989e-02,
            8.00000000000000017e-02,
            -8.24984371125068831e-03,
            1.49901585273990556e-01,
        ),
        (
            1.00000000000000000e+01,
            2.30000000000000010e-01,
            6.99999999999999956e-01,
            -1.49569422725565771e-02,
            4.58706887861101489e-02,
        ),
        (
            1.00000000000000000e+01,
            0.00000000000000000e+00,
            1.00000000000000006e-01,
            -2.77490681681511649e-02,
            1.36514533431240453e-01,
        ),
        (
            1.00000000000000000e+01,
            3.69999999999999996e-01,
            8.00000000000000017e-02,
            1.79263028683273318e-02,
            -4.75743257079685386e-02,
        ),
        (
            1.25663706143591725e+02,
            2.99999999999999989e-02,
            8.00000000000000017e-02,
            2.90710990187068898e-02,
            -5.11472935448755647e-02,
        ),
        (
            1.25663706143591725e+02,
            2.30000000000000010e-01,
            6.99999999999999956e-01,
            1.28913851534515917e-02,
            -1.53518823858204111e-02,
        ),
        (
            1.25663706143591725e+02,
            0.00000000000000000e+00,
            1.00000000000000006e-01,
            3.88664393229228508e-02,
            3.81973347565432997e-02,
        ),
        (
            1.25663706143591725e+02,
            3.69999999999999996e-01,
            8.00000000000000017e-02,
            -7.73938380943740324e-03,
            -2.43041093383381118e-02,
        ),
    ] {
        let r = complex_bessel::Complex::new(re, im);
        let m = Medium::new(k, Some(2.)).unwrap();
        for z in [
            m.reaction(x, h, 0).unwrap(),
            m.quadrature(x, h, 0, 512).unwrap(),
        ] {
            assert!((z - r).norm() < 6e-11 * r.norm());
        }
    }
}
#[test]
#[ignore = "wall time comparison in release mode"]
fn cost() {
    let m = Medium::new(10., Some(2.)).unwrap();
    for n in [0, 128, 512, 2048] {
        let start = std::time::Instant::now();
        for j in 0..128 {
            let x = std::hint::black_box(0.03 + 1e-5 * f64::from(j));
            let z = if n == 0 {
                m.reaction(x, 0.08, 8)
            } else {
                m.quadrature(x, 0.08, 8, n)
            };
            std::hint::black_box(z.unwrap());
        }
        eprintln!(
            "panels={n} ns_per_value={}",
            start.elapsed().as_nanos() / 128
        );
    }
}

/// Constant density on a circle. Graf's addition theorem leaves only mode
/// zero. Take the exterior limit after differentiating the source radius.
#[test]
fn circle_refinement() {
    let m = Medium::new(8., None).unwrap();
    let r = 0.25;
    let z = 8. * r;
    let exact = complex_bessel::Complex::new(libm::j0(z), libm::y0(z))
        * complex_bessel::Complex::new(libm::j0(z), -libm::j1(z))
        * (0.5 * PI * z);
    let mut previous = 1.;
    for n in [32, 64, 128, 256] {
        let point = |j: usize| {
            let t = 2. * PI * j as f64 / n as f64;
            [0.5 + r * t.cos(), 0.5 + r * t.sin()]
        };
        let edge = |j| Segment::new(point(j), point((j + 1) % n)).unwrap();
        let value = (0..n)
            .map(|j| edge(0).entry(m, edge(j)).unwrap())
            .sum::<complex_bessel::Complex<f64>>();
        let error = (value - exact).norm() / exact.norm();
        eprintln!("circle n={n} relative={error:e}");
        assert!(error < 0.4 * previous);
        previous = error;
    }
}
