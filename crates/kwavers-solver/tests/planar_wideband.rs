//! Deterministic direct comparisons and an opt-in release scaling driver.
use athena_core_complex::{
    AbsoluteTolerance, Complex64 as C, ComplexGmresWorkspace, ComplexIdentity,
    ComplexLinearOperator, ConvergencePolicy, RelativeTolerance,
};
use kwavers_solver::forward::bem::planar::{Medium, Point, Segment, Wideband};
use std::time::Instant;

fn cloud(n: usize) -> (Vec<Point>, Vec<C>) {
    let mut state = 592641u64;
    let mut rnd = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 + 0.5) / 9007199254740992.
    };
    (
        (0..n).map(|_| [rnd(), rnd()]).collect(),
        (0..n).map(|_| C::new(rnd() - 0.5, rnd() - 0.5)).collect(),
    )
}
fn relative(x: &[C], r: &[C]) -> f64 {
    let d: f64 = x.iter().zip(r).map(|(&a, &b)| (a - b).norm_sqr()).sum();
    (d / r.iter().map(|z| z.norm_sqr()).sum::<f64>()).sqrt()
}
fn direct(m: Medium, x: &[Point], q: &[C], image: bool, rows: &[usize]) -> Vec<C> {
    rows.iter()
        .map(|&i| {
            let mut sum = C::ZERO;
            for (j, &p) in x.iter().enumerate() {
                let z = if i == j {
                    if !image {
                        continue;
                    }
                    m.reaction(0., 2. * p[1], 0).unwrap()
                } else {
                    m.green(x[i], p).unwrap().value
                };
                sum += q[j] * C::new(z.re, z.im);
            }
            sum
        })
        .collect()
}
#[test]
fn square() {
    for eta in [None, Some(2.)] {
        let n = if eta.is_some() { 64 } else { 641 };
        let (x, q) = cloud(n);
        for k in [10., 100., 200., 500.] {
            let m = Medium::new(k, eta).unwrap();
            let reference = direct(m, &x, &q, eta.is_some(), &(0..n).collect::<Vec<_>>());
            for tol in [1e-6, 1e-10] {
                let a = Wideband::points(m, x.clone(), 1., tol).unwrap();
                let mut out = vec![C::ZERO; n];
                a.apply(&q, &mut out).unwrap();
                let err = relative(&out, &reference);
                eprintln!("n={n} eta={eta:?} k={k} tol={tol:e} relative={err:e}");
                assert!(err < tol);
                assert!(a.apply(&q[1..], &mut out).is_err());
                a.apply(&vec![C::ZERO; n], &mut out).unwrap();
                assert!(out.iter().all(|z| *z == C::ZERO));
            }
        }
    }
}
#[test]
fn order_sweep() {
    let (x, q) = cloud(64);
    for eta in [None, Some(2.)] {
        let m = Medium::new(10., eta).unwrap();
        let r = direct(m, &x, &q, eta.is_some(), &(0..64).collect::<Vec<_>>());
        let mut prev = 1.;
        for p in [6, 10, 14, 18, 22, 26] {
            let a = Wideband::fixed_order(m, x.clone(), 1., p).unwrap();
            let mut y = vec![C::ZERO; 64];
            a.apply(&q, &mut y).unwrap();
            let err = relative(&y, &r);
            eprintln!("eta={eta:?} p={p} relative={err:e}");
            assert!(err < 0.5 * prev || err < 1e-12);
            prev = err;
        }
    }
}
#[test]
fn panel_solve() {
    use kwavers_math::fft::Complex64 as Legacy;
    use kwavers_solver::forward::bem::gmres::{solve_complex, ComplexSolve};
    use leto::{Array1, Array2};
    for (eta, n, radius) in [(None, 64, 0.31), (Some(2.), 16, 0.09)] {
        let m = Medium::new(10., eta).unwrap();
        let pt = |i: usize| {
            let t = std::f64::consts::TAU * i as f64 / n as f64;
            [0.5 + radius * t.cos(), 0.5 + radius * t.sin()]
        };
        let edges: Vec<_> = (0..n)
            .map(|i| Segment::new(pt(i), pt((i + 1) % n)).unwrap())
            .collect();
        let a = Wideband::panels(m, edges.clone(), 1., 1e-10).unwrap();
        let (_, x) = cloud(n);
        let mut matrix = Array2::from_elem([n, n], Legacy::ZERO);
        let mut b = vec![C::ZERO; n];
        for i in 0..n {
            for j in 0..n {
                let z = edges[i].entry(m, edges[j]).unwrap();
                matrix[[i, j]] = Legacy::new(z.re, z.im);
                b[i] += x[j] * C::new(z.re, z.im);
            }
        }
        let mut y = vec![C::ZERO; n];
        a.apply(&x, &mut y).unwrap();
        let product = relative(&y, &b);
        eprintln!("combined field relative={product:e}");
        assert!(product < 1e-10);
        y.fill(C::ZERO);
        let mut krylov = ComplexGmresWorkspace::new(30, n).unwrap();
        let policy = ConvergencePolicy::new(
            AbsoluteTolerance::from_residual_units(0.),
            RelativeTolerance::from_ratio(1e-10),
            150,
        )
        .unwrap();
        let report = kwavers_solver::forward::bem::gmres::solve_operator(
            &mut krylov,
            &a,
            &ComplexIdentity,
            &b,
            &mut y,
            policy,
        )
        .unwrap();
        let err = relative(&y, &x);
        eprintln!(
            "fgmres iterations={} final_residual={:e} relative_solution={err:e}",
            report.iterations, report.final_residual_norm
        );
        assert!(report.converged() && err < 1e-8);
        let rhs = Array1::from_shape_fn([n], |[j]| Legacy::new(b[j].re, b[j].im));
        let dense = solve_complex(
            &matrix,
            &rhs,
            ComplexSolve::Gmres {
                tolerance: 1e-10,
                max_iterations: 150,
            },
        )
        .unwrap();
        let reference: Vec<_> = dense.iter().map(|z| C::new(z.re, z.im)).collect();
        let delta = relative(&y, &reference);
        eprintln!("n={n} eta={eta:?} vs_dense_gmres={delta:e}");
        assert!(delta < 1e-8);
    }
}
#[test]
#[ignore = "run release binary separately per N for peak RSS"]
fn scale() {
    let n = std::env::var("BEM_N").unwrap().parse().unwrap();
    let k = std::env::var("BEM_K")
        .unwrap_or_else(|_| "10".into())
        .parse()
        .unwrap();
    let eta = std::env::var("BEM_ETA").ok().map(|v| v.parse().unwrap());
    let (x, q) = cloud(n);
    let m = Medium::new(k, eta).unwrap();
    let rows: Vec<_> = (0..8).map(|j| j * n / 8).collect();
    let r = direct(m, &x, &q, eta.is_some(), &rows);
    let mut out = vec![C::ZERO; n];
    let t = Instant::now();
    let plan = Wideband::points(m, x, 1., 1e-5).unwrap();
    let setup = t.elapsed().as_secs_f64();
    let t = Instant::now();
    plan.apply(&q, &mut out).unwrap();
    let secs = t.elapsed().as_secs_f64();
    let err = relative(&rows.iter().map(|&i| out[i]).collect::<Vec<_>>(), &r);
    eprintln!("n={n} k={k} eta={eta:?} setup={setup:.6} apply={secs:.6} relative8={err:e}");
    assert!(err < 1e-5);
}
#[test]
#[ignore = "dense reference allocates up to 256 MiB"]
fn direct_comparison() {
    for n in [512, 2048, 4096] {
        let (x, q) = cloud(n);
        let m = Medium::new(10., None).unwrap();
        let start = Instant::now();
        let a = Wideband::points(m, x.clone(), 1., 1e-5).unwrap();
        let setup = start.elapsed().as_secs_f64();
        let mut y = vec![C::ZERO; n];
        a.apply(&q, &mut y).unwrap();
        let mut times = [0.; 3];
        for time in &mut times {
            let t = Instant::now();
            a.apply(&q, &mut y).unwrap();
            *time = t.elapsed().as_secs_f64();
        }
        times.sort_by(f64::total_cmp);
        // Only the scalar fundamental solution is evaluated by the dense
        // reference. Reuse the reciprocity Gij=Gji at assembly.
        let start = Instant::now();
        let mut matrix = vec![C::ZERO; n * n];
        for i in 0..n {
            for j in 0..i {
                let z = 10. * (x[i][0] - x[j][0]).hypot(x[i][1] - x[j][1]);
                let v = C::new(-libm::y0(z) * 0.25, libm::j0(z) * 0.25);
                matrix[i * n + j] = v;
                matrix[j * n + i] = v;
            }
        }
        let assembly = start.elapsed().as_secs_f64();
        let mut r = vec![C::ZERO; n];
        let mut dense = [0.; 3];
        for time in &mut dense {
            let t = Instant::now();
            for (out, row) in r.iter_mut().zip(matrix.chunks_exact(n)) {
                *out = C::ZERO;
                for (&z, &v) in row.iter().zip(&q) {
                    *out += z * v;
                }
            }
            std::hint::black_box(&r);
            *time = t.elapsed().as_secs_f64();
        }
        dense.sort_by(f64::total_cmp);
        let err = relative(&y, &r);
        eprintln!("n={n} plan={setup:.6} fmm3={times:?} assembly={assembly:.6} dense3={dense:?} relative={err:e}");
        assert!(err < 1e-5);
    }
}
#[test]
#[ignore = "large half-plane throughput, separate from accuracy checks"]
fn impedance_scale() {
    let n = std::env::var("BEM_N").unwrap().parse().unwrap();
    let (x, q) = cloud(n);
    let m = Medium::new(10., Some(2.)).unwrap();
    let mut out = vec![C::ZERO; n];
    let t = Instant::now();
    let plan = Wideband::points(m, x, 1., 1e-5).unwrap();
    let setup = t.elapsed().as_secs_f64();
    let t = Instant::now();
    plan.apply(&q, &mut out).unwrap();
    let secs = t.elapsed().as_secs_f64();
    let norm = out.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    assert!(norm.is_finite() && norm > 0.);
    eprintln!("n={n} k=10 eta=2 setup={setup:.6} apply={secs:.6} norm={norm:e}");
}

#[test]
fn cache_budget_and_orientation() {
    // Include first and last cells, empty cells and a nonsymmetric panel trace.
    let m = Medium::new(10., Some(2.)).unwrap();
    let edges: Vec<_> = [0.04, 0.12, 0.26, 0.79, 0.96]
        .into_iter()
        .enumerate()
        .map(|(j, x)| Segment::new([x, 0.15], [x + 0.01, 0.15 + 0.002 * j as f64]).unwrap())
        .collect();
    let plan = Wideband::panels(m, edges, 1., 1e-6)
        .unwrap()
        .with_image_cache(1)
        .unwrap();
    assert_eq!(plan.image_bytes(), 0);
    let (_, q) = cloud(5);
    let mut expected = vec![C::ZERO; 5];
    plan.apply(&q, &mut expected).unwrap();
    let plan = plan.with_image_cache(1024).unwrap();
    assert!((1..=1024).contains(&plan.image_bytes()));
    let mut actual = vec![C::ZERO; 5];
    plan.apply(&q, &mut actual).unwrap();
    assert!(relative(&actual, &expected) < 1e-13);
}

#[test]
#[ignore = "streamed versus reusable near-image coefficients"]
fn cache_cost() {
    let n = 4096;
    let (points, q) = cloud(n);
    let m = Medium::new(10., Some(2.)).unwrap();
    let plan = Wideband::points(m, points, 1., 1e-5).unwrap();
    let mut expected = vec![C::ZERO; n];
    let mut actual = vec![C::ZERO; n];
    let t = Instant::now();
    plan.apply(&q, &mut expected).unwrap();
    let streamed = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let plan = plan.with_image_cache(n * 128).unwrap();
    let setup = t.elapsed().as_secs_f64();
    assert!((1..=n * 128).contains(&plan.image_bytes()));
    let mut times = [0.; 3];
    for dt in &mut times {
        let t = Instant::now();
        plan.apply(&q, &mut actual).unwrap();
        *dt = t.elapsed().as_secs_f64();
    }
    let err = relative(&actual, &expected);
    eprintln!("cache n={n} streamed={streamed:.6} setup={setup:.6} cached={times:?} bytes={} relative={err:e}",plan.image_bytes());
    assert!(err < 1e-11);
    let q: Vec<_> = q.iter().map(|&z| -z).collect();
    plan.apply(&q, &mut actual).unwrap();
    for z in &mut actual {
        *z = -*z;
    }
    assert!(relative(&actual, &expected) < 1e-11);
}
