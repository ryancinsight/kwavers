use mnemosyne::counting::measure;

#[test]
fn planar_matvec_reuses_storage() {
    use athena_core_complex::{Complex64, ComplexLinearOperator};
    use kwavers_solver::forward::bem::planar::{Medium, Wideband};
    let points: Vec<_> = (0..256)
        .map(|i| {
            [
                (f64::from(i % 16) + 0.5) / 16.,
                (f64::from(i / 16) + 0.5) / 16.,
            ]
        })
        .collect();
    let input = vec![Complex64::new(1., -0.25); 256];
    let mut output = vec![Complex64::ZERO; 256];
    for k in [10., 500.] {
        let plan =
            Wideband::points(Medium::new(k, None).unwrap(), points.clone(), 1., 1e-6).unwrap();
        plan.apply(&input, &mut output).unwrap();
        let (result, delta) = measure(|| plan.apply(&input, &mut output));
        result.unwrap();
        eprintln!(
            "k={k} allocations={} reallocations={}",
            delta.allocations, delta.reallocations
        );
        assert_eq!(delta.allocations, 0);
        assert_eq!(delta.reallocations, 0);
    }
}
