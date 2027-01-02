use kwavers_core::error::{KwaversError, SystemError};
use kwavers_solver::forward::viscoacoustic::{ViscoacousticGrid, ViscoacousticMemorySolver};
use leto::Array3;
use mnemosyne::counting::measure;

fn viscoacoustic_sensor_solver() -> (ViscoacousticMemorySolver, [usize; 2], Array3<f64>) {
    let initial_pressure =
        Array3::from_shape_fn((8, 1, 1), |[i, _, _]| if i == 1 { 1.0 } else { 0.0 });
    let mut solver = ViscoacousticMemorySolver::new_1d(8, 1.0e-4, 1.0e-8, 1_000.0, 2.25e9, &[])
        .expect("valid viscoacoustic solver");
    solver.step();
    solver
        .set_pressure(&initial_pressure)
        .expect("matching pressure shape");
    let near = solver
        .add_pressure_sensor((2, 0, 0))
        .expect("valid near sensor index");
    let far = solver
        .add_pressure_sensor((5, 0, 0))
        .expect("valid far sensor index");
    (solver, [near, far], initial_pressure)
}

fn step_viscoacoustic(solver: &mut ViscoacousticMemorySolver, samples: usize) {
    for _ in 0..samples {
        solver.step();
    }
}

fn assert_sensor_bits_eq(
    actual: &ViscoacousticMemorySolver,
    actual_sensors: [usize; 2],
    expected: &ViscoacousticMemorySolver,
    expected_sensors: [usize; 2],
) {
    for (actual_sensor, expected_sensor) in actual_sensors.into_iter().zip(expected_sensors) {
        let actual_trace = actual.sensor_trace(actual_sensor);
        let expected_trace = expected.sensor_trace(expected_sensor);
        assert_eq!(actual_trace.len(), expected_trace.len());
        assert!(actual_trace
            .iter()
            .zip(expected_trace)
            .all(|(&actual, &expected)| actual.to_bits() == expected.to_bits()));
    }
}

#[test]
fn reserved_viscoacoustic_sensor_traces_do_not_allocate_during_stepping() {
    const SAMPLES: usize = 65;
    let (mut reference, reference_sensors, _) = viscoacoustic_sensor_solver();
    let (mut reserved, reserved_sensors, initial_pressure) = viscoacoustic_sensor_solver();
    reserved
        .reserve_sensor_samples(SAMPLES)
        .expect("addressable sensor history");

    let ((), first_change) = measure(|| step_viscoacoustic(&mut reserved, SAMPLES));

    let ((), unreserved_change) = measure(|| step_viscoacoustic(&mut reference, SAMPLES));

    assert_eq!(first_change.allocations, 0);
    assert_eq!(first_change.reallocations, 0);
    assert_eq!(unreserved_change.allocations, 2);
    assert_eq!(unreserved_change.reallocations, 10);
    assert_sensor_bits_eq(&reserved, reserved_sensors, &reference, reference_sensors);
    let first_traces = reserved_sensors.map(|sensor| reserved.sensor_trace(sensor).to_vec());

    reserved
        .set_pressure(&initial_pressure)
        .expect("matching pressure shape");
    let ((), repeated_change) = measure(|| step_viscoacoustic(&mut reserved, SAMPLES));

    assert_eq!(repeated_change.allocations, 0);
    assert_eq!(repeated_change.reallocations, 0);
    for (sensor, expected) in reserved_sensors.into_iter().zip(first_traces) {
        let actual = reserved.sensor_trace(sensor);
        assert_eq!(actual.len(), expected.len());
        assert!(actual
            .iter()
            .zip(expected)
            .all(|(&actual, expected)| actual.to_bits() == expected.to_bits()));
    }
}

/// Warm construction must measure exactly the KW-VISCOACOUSTIC-DIMENSIONAL-STATE
/// acceptance oracle — as further reduced by the stacked
/// KW-VISCOACOUSTIC-UNIFORM-COEFFICIENTS item: an armless homogeneous medium
/// carries `inv_rho`, `M_∞`, and `M_U` as scalars, so each 4,096-cell shape
/// drops exactly the three modulus-grid events and bytes (−3 events,
/// −98,304 B) from the dimensional-state figures (10/12/15 events and
/// 327,680/328,704/393,600 B → 7/9/12 and 229,376/230,400/295,296 B), with
/// warm stepping allocation-free.
///
/// The byte figures are absolute (the probe counts requested bytes minus
/// released bytes over the construction window, and a warm window sees no
/// intermediate releases and no cached-FFT event).
#[test]
fn warm_construction_matches_inactive_axis_storage_oracle() {
    /// (shape, expected warm allocations, expected retained bytes).
    const CASES: [([usize; 3], usize, isize); 3] = [
        ([4096, 1, 1], 7, 229_376),
        ([64, 64, 1], 9, 230_400),
        ([16, 16, 16], 12, 295_296),
    ];
    const DT: f64 = 1.0e-8;

    for &(shape, allocations, retained) in &CASES {
        let [nx, ny, nz] = shape;
        let build = || {
            ViscoacousticMemorySolver::new(
                ViscoacousticGrid::new(nx, ny, nz, 1.0e-4, 1.0e-4, 1.0e-4, DT),
                1_000.0,
                2.25e9,
                &[],
            )
            .expect("valid oracle solver parameters")
        };

        // Warm every shape-keyed cache (FFT plan, wavenumber-independent
        // allocation paths) so the window isolates the constructor itself.
        drop(build());

        let (mut solver, change) = measure(build);

        assert_eq!(
            change.allocations, allocations,
            "warm construction allocation count at {shape:?}"
        );
        assert_eq!(change.reallocations, 0, "warm construction at {shape:?}");
        assert_eq!(
            change.bytes_retained(),
            retained,
            "warm construction retained bytes at {shape:?}"
        );

        let initial = Array3::<f64>::zeros(shape);
        solver.set_pressure(&initial).expect("matching shape");

        // Warm the step path itself: the per-size FFT work buffers allocate
        // lazily on first transform, so the measurement window must open on
        // an already-exercised step ("warm stepping" in the oracle).
        for _ in 0..4 {
            solver.step();
        }

        let ((), stepping) = measure(|| {
            for _ in 0..64 {
                solver.step();
            }
        });

        assert_eq!(
            stepping.allocations, 0,
            "warm stepping must stay allocation-free at {shape:?}"
        );
        assert_eq!(
            stepping.reallocations, 0,
            "warm stepping must stay reallocation-free at {shape:?}"
        );
        std::hint::black_box(solver.pressure());
    }
}

/// The KW-VISCOACOUSTIC-UNIFORM-COEFFICIENTS acceptance oracle: a three-arm
/// homogeneous medium retains scalar coefficients, so warm construction drops
/// from 29 events / 721,856 B (the dimensional-state delivery measured with
/// the same probe) to 11 events / 328,640 B — removing exactly the 393,216 B
/// of constant medium and arm grids the entry evidence named (inv_rho, M_∞,
/// M_U, and three coefficient fields per arm). The 11th event is the σ vector
/// backing (192 B of `Vec<Array3>` headers): the memory fields are true
/// per-voxel state — `D(x)` varies across voxels — and legitimately remain.
///
/// The heterogeneous control carries the same spectrum in per-voxel fields
/// and must remain bit-identical to its pre-change ledger (23 events /
/// 721,856 B): the scalar path exists only for the homogeneous constructors.
/// Both paths step allocation-free, and at the uniform-field boundary the
/// two produce bitwise-equal pressure traces.
#[test]
fn warm_homogeneous_construction_matches_uniform_coefficient_oracle() {
    const N: usize = 4_096;
    const DT: f64 = 1.0e-8;
    const ARMS: [(f64, f64); 3] = [(1.5e8, 3.2e-7), (8.0e7, 8.0e-8), (2.2e8, 1.3e-6)];
    const HOMO_EVENTS: usize = 11;
    const HOMO_RETAINED: isize = 328_640;
    const HETERO_EVENTS: usize = 23;
    const HETERO_RETAINED: isize = 721_856;

    let build_homogeneous = || {
        ViscoacousticMemorySolver::new_1d(N, 1.0e-4, DT, 1_000.0, 2.25e9, &ARMS)
            .expect("valid homogeneous solver parameters")
    };

    // Warm caches, then measure the homogeneous constructor.
    drop(build_homogeneous());
    let (mut homogeneous, homo) = measure(build_homogeneous);
    assert_eq!(homo.allocations, HOMO_EVENTS, "homogeneous warm events");
    assert_eq!(homo.reallocations, 0);
    assert_eq!(
        homo.bytes_retained(),
        HOMO_RETAINED,
        "homogeneous warm bytes"
    );

    // Heterogeneous control: uniform fields (the boundary case), measured
    // identically.
    let shape = (N, 1, 1);
    let rho = Array3::from_elem(shape, 1_000.0);
    let m_inf = Array3::from_elem(shape, 2.25e9);
    let arm_fields: Vec<(Array3<f64>, Array3<f64>)> = ARMS
        .iter()
        .map(|&(dm, tau)| (Array3::from_elem(shape, dm), Array3::from_elem(shape, tau)))
        .collect();
    let build_heterogeneous = || {
        ViscoacousticMemorySolver::new_heterogeneous(
            ViscoacousticGrid::new(N, 1, 1, 1.0e-4, 1.0, 1.0, DT),
            &rho,
            &m_inf,
            &arm_fields,
        )
        .expect("valid heterogeneous solver parameters")
    };
    drop(build_heterogeneous());
    let (mut heterogeneous, hetero) = measure(build_heterogeneous);
    assert_eq!(
        hetero.allocations, HETERO_EVENTS,
        "heterogeneous warm events must remain unchanged"
    );
    assert_eq!(hetero.reallocations, 0);
    assert_eq!(
        hetero.bytes_retained(),
        HETERO_RETAINED,
        "heterogeneous warm bytes must remain unchanged"
    );

    // Repeated stepping is allocation-free on both paths.
    let initial = Array3::<f64>::zeros(shape);
    homogeneous.set_pressure(&initial).expect("matching shape");
    heterogeneous
        .set_pressure(&initial)
        .expect("matching shape");
    for solver in [&mut homogeneous, &mut heterogeneous] {
        for _ in 0..4 {
            solver.step();
        }
        let ((), steps) = measure(|| {
            for _ in 0..32 {
                solver.step();
            }
        });
        assert_eq!(steps.allocations, 0, "warm stepping events");
        assert_eq!(steps.reallocations, 0, "warm stepping reallocs");
    }

    // At the uniform-field boundary the two representations agree bitwise:
    // identical constructor values, identical float-op order per voxel.
    let sample_points = [0, 1, N / 3, N / 2, N - 2];
    for _ in 0..16 {
        homogeneous.step();
        heterogeneous.step();
        for &i in &sample_points {
            assert_eq!(
                homogeneous.pressure()[[i, 0, 0]].to_bits(),
                heterogeneous.pressure()[[i, 0, 0]].to_bits(),
                "uniform-field boundary must be bitwise equal at voxel {i}"
            );
        }
    }
    let homo_energy = homogeneous.energy().to_bits();
    let hetero_energy = heterogeneous.energy().to_bits();
    assert_eq!(homo_energy, hetero_energy, "uniform-field boundary energy");
    std::hint::black_box((homogeneous.pressure(), heterogeneous.pressure()));
}

#[test]
fn viscoacoustic_sensor_reservation_rejects_unrepresentable_history() {
    let (mut solver, sensors, _) = viscoacoustic_sensor_solver();
    step_viscoacoustic(&mut solver, 3);
    let traces_before = sensors.map(|sensor| solver.sensor_trace(sensor).to_vec());
    let error = solver
        .reserve_sensor_samples(usize::MAX)
        .expect_err("unrepresentable sensor history must fail before stepping");

    match error {
        KwaversError::System(SystemError::MemoryAllocation {
            requested_bytes,
            reason,
        }) => {
            assert_eq!(requested_bytes, usize::MAX);
            assert!(reason.starts_with("sensor 0 trace reservation failed:"));
        }
        other => panic!("unexpected reservation error: {other:?}"),
    }
    for (sensor, expected) in sensors.into_iter().zip(traces_before) {
        let actual = solver.sensor_trace(sensor);
        assert_eq!(actual.len(), expected.len());
        assert!(actual
            .iter()
            .zip(expected)
            .all(|(&actual, expected)| actual.to_bits() == expected.to_bits()));
    }
}

/// A rejected (non-finite) constructor input must be detected before any
/// solver state is allocated (ADR 129's "before allocation" clause). The
/// rejection itself may own the diagnostic message (one small `String`), but
/// nothing grid-sized — velocity, pressure, staging, or wavenumber storage —
/// may be retained: the 1-D warm construction alone retains 327,680 bytes.
#[test]
fn viscoacoustic_rejected_construction_allocates_no_solver_state() {
    let (r, change) =
        measure(|| ViscoacousticMemorySolver::new_1d(8, 1.0e-4, f64::NAN, 1_000.0, 2.25e9, &[]));
    assert!(
        matches!(r, Err(KwaversError::InvalidInput(_))),
        "NaN dt must be rejected as InvalidInput"
    );
    assert_eq!(change.reallocations, 0);
    assert!(
        change.bytes_retained() < 1_024,
        "rejection must not retain solver state, got {} bytes",
        change.bytes_retained()
    );
}
