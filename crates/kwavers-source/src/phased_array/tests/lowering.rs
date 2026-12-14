//! Lowering to the solver: Fortran point order, normal splitting, cell
//! sharing, validation, and the piston directivity paths.

use super::*;

fn small_grid() -> Grid {
    Grid::new(4, 4, 4, 1.0e-3, 1.0e-3, 1.0e-3).unwrap()
}

#[test]
fn lowering_orders_slots_in_solver_fortran_order() {
    // Elements deliberately listed out of order: A at cell (2,0,0),
    // B at cell (0,0,1), C at cell (1,1,0). Fortran order (k, j, i)
    // sorts A (k=0,j=0), C (k=0,j=1), B (k=1). Distinct phase offsets
    // make each slot identifiable from its t = 0 sample.
    let elements = vec![
        ArrayElement::new([2.0e-3, 0.0, 0.0]).with_phase_offset(0.3), // A
        ArrayElement::new([0.0, 0.0, 1.0e-3]).with_phase_offset(1.1), // B
        ArrayElement::new([1.0e-3, 1.0e-3, 0.0]).with_phase_offset(2.0), // C
    ];
    let array = PhasedArray::new(elements, PhaseLaw::new(), DriveWaveform::new(1.0e6, 2.0));
    let grid = small_grid();

    let slots = array.slots(&grid).unwrap();
    let cells: Vec<(usize, usize, usize)> = slots.iter().map(|slot| slot.cell).collect();
    assert_eq!(cells, vec![(2, 0, 0), (1, 1, 0), (0, 0, 1)]);

    let source = array.to_grid_source(&grid, 1.0e-8, 4).unwrap();
    let signal = source.u_signal.unwrap();
    assert_eq!(signal.shape(), [3, 3, 4]);
    // t = 0 sample of slot s is amplitude * sin(phase of its element).
    assert_close(signal[[2, 0, 0]], 2.0 * 0.3_f64.sin(), 1e-12, "slot 0 = A");
    assert_close(signal[[2, 1, 0]], 2.0 * 2.0_f64.sin(), 1e-12, "slot 1 = C");
    assert_close(signal[[2, 2, 0]], 2.0 * 1.1_f64.sin(), 1e-12, "slot 2 = B");
    // Default normals are +z: x/y components carry nothing.
    assert_close(signal[[0, 0, 0]], 0.0, 1e-15, "x component");
    assert_close(signal[[1, 0, 0]], 0.0, 1e-15, "y component");
    let mask = source.u_mask.unwrap();
    assert_eq!(mask[[2, 0, 0]], 1.0);
    assert_eq!(mask[[1, 1, 0]], 1.0);
    assert_eq!(mask[[0, 0, 1]], 1.0);
    assert_eq!(mask[[0, 0, 0]], 0.0);
}

#[test]
fn lowering_splits_the_signal_along_the_element_normal() {
    let elements = vec![ArrayElement::new([1.0e-3, 1.0e-3, 1.0e-3]).with_normal([0.0, 0.6, 0.8])];
    let array = PhasedArray::new(elements, PhaseLaw::new(), DriveWaveform::new(1.0e6, 1.0));
    // With dt = 0.25 us, sample 1 sits at the sinusoid's peak (1.0).
    let source = array.to_grid_source(&small_grid(), 0.25e-6, 2).unwrap();
    let signal = source.u_signal.unwrap();
    assert_close(signal[[0, 0, 1]], 0.0, 1e-12, "x split");
    assert_close(signal[[1, 0, 1]], 0.6, 1e-12, "y split");
    assert_close(signal[[2, 0, 1]], 0.8, 1e-12, "z split");
}

#[test]
fn lowering_sums_elements_that_share_a_cell() {
    let elements = vec![
        ArrayElement::new([1.0e-3, 0.0, 0.0]),
        ArrayElement::new([1.0e-3, 0.0, 0.0]).with_amplitude(2.0),
    ];
    let array = PhasedArray::new(elements, PhaseLaw::new(), DriveWaveform::new(1.0e6, 1.0));
    let source = array.to_grid_source(&small_grid(), 0.25e-6, 2).unwrap();
    let signal = source.u_signal.unwrap();
    assert_eq!(signal.shape(), [3, 1, 2]);
    // Peak sample: (1 + 2) * 1.0 into the shared slot.
    assert_close(signal[[2, 0, 1]], 3.0, 1e-12, "summed slot");
}

#[test]
fn pressure_lowering_uses_the_same_point_order() {
    let elements = vec![
        ArrayElement::new([0.0, 0.0, 1.0e-3]).with_phase_offset(1.1),
        ArrayElement::new([2.0e-3, 0.0, 0.0]).with_phase_offset(0.3),
    ];
    let array = PhasedArray::new(elements, PhaseLaw::new(), DriveWaveform::new(1.0e6, 2.0));
    let source = array
        .to_pressure_grid_source(&small_grid(), 1.0e-8, 2)
        .unwrap();
    let signal = source.p_signal.unwrap();
    assert_eq!(signal.shape(), [2, 2]);
    // (2,0,0) has k = 0 and precedes (0,0,1) with k = 1.
    assert_close(
        signal[[0, 0]],
        2.0 * 0.3_f64.sin(),
        1e-12,
        "pressure slot 0",
    );
    assert_close(
        signal[[1, 0]],
        2.0 * 1.1_f64.sin(),
        1e-12,
        "pressure slot 1",
    );
}

#[test]
fn lowering_rejects_empty_out_of_grid_and_bad_timing() {
    let grid = small_grid();
    let empty = PhasedArray::new(Vec::new(), PhaseLaw::new(), DriveWaveform::new(1.0e6, 1.0));
    assert!(empty.to_grid_source(&grid, 1.0e-8, 4).is_err());

    let outside = PhasedArray::from_positions(
        [[10.0e-3, 0.0, 0.0]],
        PhaseLaw::new(),
        DriveWaveform::new(1.0e6, 1.0),
    );
    assert!(outside.to_grid_source(&grid, 1.0e-8, 4).is_err());

    let ok = PhasedArray::from_positions(
        [[1.0e-3, 0.0, 0.0]],
        PhaseLaw::new(),
        DriveWaveform::new(1.0e6, 1.0),
    );
    assert!(ok.to_grid_source(&grid, 0.0, 4).is_err());
    assert!(ok.to_grid_source(&grid, 1.0e-8, 0).is_err());
    assert!(ok.to_grid_source(&grid, 1.0e-8, 4).is_ok());
}

#[test]
fn piston_preserves_signed_sidelobes_through_both_grid_paths() {
    let piston = Directivity::Piston {
        ka: 5.135_622_301_840_683,
    };
    let peak = -0.132_279_487_396_100_04;
    assert_eq!(piston.weight(1.0), 1.0);
    assert_eq!(piston.weight(-0.1), 0.0);
    assert_close(piston.weight(0.0), peak, 1e-8, "first sidelobe");
    let array =
        PhasedArray::from_positions([[0.0; 3]], PhaseLaw::new(), DriveWaveform::new(1.0e6, 2.0))
            .with_directivity_target([0.01, 0.0, 0.0])
            .with_directivity(piston);
    let pressure = array
        .to_pressure_grid_source(&small_grid(), 0.25e-6, 2)
        .unwrap();
    let velocity = array.to_grid_source(&small_grid(), 0.25e-6, 2).unwrap();
    assert_close(
        pressure.p_signal.unwrap()[[0, 1]],
        2.0 * peak,
        1e-8,
        "signed pressure",
    );
    assert_close(
        velocity.u_signal.unwrap()[[2, 0, 1]],
        2.0 * peak,
        1e-8,
        "signed normal velocity",
    );
}

#[test]
fn piston_uses_the_focusing_target_and_element_radius() {
    let array = PhasedArray::from_positions(
        [[0.0; 3]],
        PhaseLaw::new().focusing([3.0, 0.0, 4.0], K),
        DriveWaveform::new(1e6, 1.0),
    )
    .with_directivity(Directivity::Piston { ka: 5.0 / 3.0 });
    assert_close(
        array.effective_amplitude(0),
        0.880_101_171_489_867,
        1e-9,
        "2 J1(1)",
    );
}

#[test]
fn invalid_piston_is_rejected_before_grid_lowering() {
    for ka in [-1.0, f64::NAN, f64::INFINITY] {
        let array =
            PhasedArray::from_positions([[0.0; 3]], PhaseLaw::new(), DriveWaveform::new(1e6, 1.0))
                .with_directivity(Directivity::Piston { ka });
        assert!(array.to_grid_source(&small_grid(), 0.25e-6, 2).is_err());
        assert!(array
            .to_pressure_grid_source(&small_grid(), 0.25e-6, 2)
            .is_err());
    }
}
