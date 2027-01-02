use kwavers_grid::geometry::RectangularDomain;
use kwavers_solver::inverse::pinn::{CollocationSampler, CollocationSamplingStrategy};
use mnemosyne::counting::measure;
use tyche_core::Seed;

#[test]
fn tyche_designs_allocate_only_their_output_matrix() {
    let domain = RectangularDomain::new_3d(-1.0, 2.0, 3.0, 5.0, -4.0, -2.0).expect("valid cuboid");
    for strategy in [
        CollocationSamplingStrategy::LatinHypercube,
        CollocationSamplingStrategy::Sobol,
    ] {
        let sampler = CollocationSampler::new(domain, strategy, Seed::new(17));
        let (points, change) = measure(|| {
            sampler
                .sample_interior(257)
                .expect("addressable collocation output")
        });
        assert_eq!(change.allocations, 1);
        assert_eq!(change.reallocations, 0);
        std::hint::black_box(points);
    }
}
