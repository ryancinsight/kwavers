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
            0.6283185307179586,
            0.03,
            0.08,
            -0.05892059817511757,
            0.13011476923122292,
        ),
        (
            0.6283185307179586,
            0.23,
            0.7,
            -0.09801646404851547,
            -0.06570465845763483,
        ),
        (
            0.6283185307179586,
            0.0,
            0.1,
            -0.07004036447939443,
            0.11624896771769037,
        ),
        (
            0.6283185307179586,
            0.37,
            0.08,
            -0.2100381383857813,
            -0.015246267513829743,
        ),
        (2.0, 0.03, 0.08, 0.04871797590946728, 0.14080253667759415),
        (2.0, 0.23, 0.7, -0.02109416116247546, -0.006276276901817877),
        (2.0, 0.0, 0.1, 0.03689632900580174, 0.12944562755875905),
        (2.0, 0.37, 0.08, -0.09029808081739603, -0.009824382152168987),
        (10.0, 0.03, 0.08, -0.008249843711250688, 0.14990158527399056),
        (10.0, 0.23, 0.7, -0.014956942272556577, 0.04587068878611015),
        (10.0, 0.0, 0.1, -0.027749068168151165, 0.13651453343124045),
        (10.0, 0.37, 0.08, 0.017926302868327332, -0.04757432570796854),
        (
            125.66370614359172,
            0.03,
            0.08,
            0.02907109901870689,
            -0.051147293544875565,
        ),
        (
            125.66370614359172,
            0.23,
            0.7,
            0.012891385153451592,
            -0.015351882385820411,
        ),
        (
            125.66370614359172,
            0.0,
            0.1,
            0.03886643932292285,
            0.0381973347565433,
        ),
        (
            125.66370614359172,
            0.37,
            0.08,
            -0.007739383809437403,
            -0.024304109338338112,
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
