//! Differential validation of the kwavers pseudospectral solver against k-Wave.
//!
//! This is the in-repository oracle behind the README's k-Wave parity claim.
//! The reference fields under `tests/reference/kwave/` were produced by
//! `k-wave-python` driving the reference `kspaceFirstOrder-OMP` binary, and are
//! committed with a manifest recording their provenance and the exact
//! discretization used. For the driven 2D case, the pinned NumPy k-Wave backend
//! also supplies signed receiver traces. `scripts/generate_kwave_reference.py`
//! regenerates the reference data.
//!
//! # Why this is a differential oracle and not a coincidence
//!
//! * The manifest carries the `dt` and step count k-Wave chose, so the kwavers
//!   run advances the same number of steps of the same size across the same
//!   grid. The initial condition is recomputed from the same closed form and
//!   cross-checked against the stored `p0`, so the two codes are given the same
//!   problem rather than a similar one.
//! * `compare_radius_cells` bounds the comparison to a centred window that the
//!   wavefront has entered but the absorbing layer has not reached, so a
//!   divergence inside the window is a divergence of the propagation scheme and
//!   not of the two codes' different boundary treatments. The kwavers run is
//!   therefore driven with a transparent boundary: nothing needs to absorb
//!   because nothing has arrived at the edge.
//! * Both anti-aliasing and reference-side `p0` smoothing are off. Each is a
//!   filter applied by one code and not the other; leaving either enabled would
//!   compare two different initial-value problems.
//!
//! # Metrics
//!
//! Agreement is reported as relative L2 error, relative L-infinity error, and
//! the Pearson correlation coefficient, each over the comparison window. The
//! acceptance bounds are stated at their assertion sites together with the
//! discretization difference that produces them.

use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use consus_npy::NpzReader;
use kwavers_boundary::Boundary;
use kwavers_core::error::KwaversResult;
use kwavers_grid::Grid;
use kwavers_medium::HomogeneousMedium;
use kwavers_physics::acoustics::mechanics::absorption::AbsorptionMode;
use kwavers_solver::fdtd::{FdtdConfig, FdtdPlugin};
use kwavers_solver::plugin::PluginManager;
use kwavers_solver::pstd::numerics::spectral_correction::SpectralCorrectionMethod;
use kwavers_solver::pstd::{PSTDConfig, PSTDPlugin, PSTDSolver};
use kwavers_source::{GridSource, Source, SourceMode};
use leto::{Array2, Array3, Array4};
use serde::Deserialize;

/// Water at 20 degrees Celsius, matching `generate_kwave_reference.py`.
const SOUND_SPEED_M_S: f64 = 1500.0;
const DENSITY_KG_M3: f64 = 1000.0;

/// Gaussian seed width in cells, matching `generate_kwave_reference.py`.
const SIGMA_CELLS: f64 = 3.0;

/// Peak initial pressure in pascals, matching `generate_kwave_reference.py`.
const P0_PEAK_PA: f64 = 1.0;

/// The reference and the recomputed seed must agree to within the round trip of
/// a `f64` exponential through NPZ storage, which is exact for these values;
/// the bound leaves room only for the last-bit difference of the two `exp`
/// implementations.
const SEED_AGREEMENT_ABS: f64 = 1e-12;

// ─── Reference manifest ──────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct Manifest {
    cases: std::collections::BTreeMap<String, CaseRecord>,
}

#[derive(Debug, Clone, Deserialize)]
struct CaseRecord {
    archive: String,
    sha256: String,
    shape: Vec<usize>,
    dx_m: f64,
    dt_s: f64,
    steps: usize,
    compare_radius_cells: usize,
    /// Power-law absorption coefficient in k-Wave's own units,
    /// `dB/(MHz^alpha_power cm)`. Absent for a lossless case.
    #[serde(default)]
    alpha_coeff_db: Option<f64>,
    #[serde(default)]
    alpha_power: Option<f64>,
    /// A layered medium steps sound speed and density from their water values
    /// to these across a smoothed interface. Absent for a uniform medium.
    #[serde(default)]
    layer_sound_speed_m_s: Option<f64>,
    #[serde(default)]
    layer_density_kg_m3: Option<f64>,
    #[serde(default)]
    layer_interface_cell: Option<usize>,
    #[serde(default)]
    layer_transition_cells: Option<f64>,
    /// A driven case injects a time-varying pressure at this cell instead of
    /// seeding an initial pressure. Absent for an initial-value case.
    #[serde(default)]
    source_cell: Option<Vec<usize>>,
    #[serde(default)]
    source_mode: Option<String>,
    /// Peak source pressure in pascals; absent means the unit default.
    #[serde(default)]
    source_amplitude_pa: Option<f64>,
    /// Nonlinearity parameter B/A. Absent leaves the medium linear.
    #[serde(default)]
    bona: Option<f64>,
    /// A distributed source's cells, recorded in the order k-Wave consumes
    /// them: by column-major linear index, first axis varying fastest. The
    /// order is the point of the record, not incidental to it — the signal's
    /// rows are written to match, so a reader that sorts them differently
    /// drives the wrong cells.
    #[serde(default)]
    source_cells: Option<Vec<Vec<usize>>>,
}

impl CaseRecord {
    /// The cells this case drives, single or distributed.
    fn driven_cells(&self) -> Vec<Vec<usize>> {
        if let Some(cells) = &self.source_cells {
            return cells.clone();
        }
        self.source_cell.iter().cloned().collect()
    }
}

impl CaseRecord {
    /// The absorption model this case's reference was produced with.
    ///
    /// `AbsorptionMode::PowerLaw` takes the coefficient in k-Wave's units
    /// unconverted, so the manifest value passes through unchanged and the two
    /// codes cannot disagree about units.
    fn absorption(&self) -> AbsorptionMode {
        match (self.alpha_coeff_db, self.alpha_power) {
            (Some(alpha_coeff), Some(alpha_power)) => AbsorptionMode::PowerLaw {
                alpha_coeff: Some(alpha_coeff),
                alpha_power,
            },
            _ => AbsorptionMode::Lossless,
        }
    }
}

fn reference_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("reference")
        .join("kwave")
}

fn load_manifest() -> Manifest {
    let path = reference_dir().join("manifest.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|error| panic!("parse {}: {error}", path.display()))
}

/// Load one stored array from a case archive as a flat row-major buffer.
fn load_reference_array(archive: &str, member: &str) -> Vec<f64> {
    let path = reference_dir().join(archive);
    let file = File::open(&path).unwrap_or_else(|error| panic!("open {}: {error}", path.display()));
    let mut reader = NpzReader::new(BufReader::new(file))
        .unwrap_or_else(|error| panic!("open npz {}: {error}", path.display()));
    let array = reader
        .by_name::<f64>(member)
        .unwrap_or_else(|error| panic!("read {member} from {}: {error}", path.display()));
    // The NPY header records the writer's memory order, and a transposed array
    // is Fortran-contiguous. The generator forces C order for exactly this
    // reason; asserting it here keeps a future regeneration from silently
    // handing back a buffer this reader would index the wrong way round.
    assert!(
        !array.is_fortran_order(),
        "{}: {member} is stored in Fortran order; regenerate with the current          generator, which writes C order",
        path.display()
    );
    array.into_values().into_vec()
}

/// Load a stored reference field into a grid-shaped array.
///
/// Elements are placed by index rather than by copying into the backing slice.
/// The stored buffer is row-major over the case's shape, and an array's slice
/// order is its own business; on a square case the two happen to agree, so a
/// slice copy passes there and silently scrambles the moment the axes differ in
/// length. Indexing states the mapping instead of assuming it.
fn load_reference_field(case: &CaseRecord, member: &str) -> Array3<f64> {
    let (nx, ny, nz) = padded_shape(&case.shape);
    let flat = load_reference_array(&case.archive, member);
    assert_eq!(
        flat.len(),
        nx * ny * nz,
        "{}: stored {member} has {} values, expected {}",
        case.archive,
        flat.len(),
        nx * ny * nz
    );
    let mut field = Array3::zeros((nx, ny, nz));
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                field[[i, j, k]] = flat[(i * ny + j) * nz + k];
            }
        }
    }
    field
}

/// Load the stored source signal as a `[1, steps]` row.
///
/// The archive carries one column per time step k-Wave took, which is one more
/// than the propagation intervals the manifest records; the extra column is
/// passed through rather than trimmed, so the two codes index the same array
/// and any disagreement about which column a step consumes shows up as a
/// measurable shift rather than as a silently different signal.
fn load_reference_signal(case: &CaseRecord) -> Array2<f64> {
    let flat = load_reference_array(&case.archive, "p_signal");

    // Cross-check the stored samples against the amplitude the manifest claims
    // for them. The manifest is provenance and the archive is data; nothing
    // else makes them disagree loudly, and a case regenerated at one amplitude
    // against a manifest describing another would otherwise pass every metric
    // while documenting the wrong experiment. The burst's Gaussian envelope
    // peaks slightly below its nominal amplitude because the samples land
    // either side of the envelope's centre, so the check is one-sided with a
    // margin for that discretization.
    if let Some(nominal) = case.source_amplitude_pa {
        let peak = flat.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(
            peak <= nominal && peak >= 0.5 * nominal,
            "{}: stored signal peaks at {peak:e} against a recorded amplitude of              {nominal:e}; the manifest and the archive describe different runs",
            case.archive
        );
    }

    // The archive stores `[rows, steps]` row-major, and the row count is the
    // number of cells the case drives. Deriving it from the manifest rather
    // than assuming one row is what lets a distributed source through.
    let rows = case.driven_cells().len().max(1);
    assert_eq!(
        flat.len() % rows,
        0,
        "{}: stored signal has {} values, not divisible by {rows} rows",
        case.archive,
        flat.len()
    );
    let steps = flat.len() / rows;
    let mut signal = Array2::zeros((rows, steps));
    for row in 0..rows {
        for column in 0..steps {
            signal[[row, column]] = flat[row * steps + column];
        }
    }
    signal
}

// ─── Case geometry ───────────────────────────────────────────────────────────

/// A case's grid shape padded to the three axes kwavers always carries. A
/// two-dimensional k-Wave case becomes an `(nx, ny, 1)` kwavers grid, which
/// `Grid::new` classifies as two-dimensional and whose singleton axis
/// contributes no wavenumber.
fn padded_shape(shape: &[usize]) -> (usize, usize, usize) {
    let axis = |index: usize| shape.get(index).copied().unwrap_or(1);
    (axis(0), axis(1), axis(2))
}

/// The isotropic Gaussian seed, recomputed from the same closed form the
/// generator used so the two codes start from the same field rather than from a
/// stored approximation of it.
fn gaussian_seed(shape: &[usize]) -> Array3<f64> {
    let (nx, ny, nz) = padded_shape(shape);
    let centre = |n: usize| (n / 2) as f64;
    let (cx, cy, cz) = (centre(nx), centre(ny), centre(nz));
    let two_sigma_squared = 2.0 * SIGMA_CELLS * SIGMA_CELLS;

    let mut seed = Array3::zeros((nx, ny, nz));
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                // A singleton axis contributes no offset, so the same expression
                // serves every dimensionality.
                let dx = if nx > 1 { i as f64 - cx } else { 0.0 };
                let dy = if ny > 1 { j as f64 - cy } else { 0.0 };
                let dz = if nz > 1 { k as f64 - cz } else { 0.0 };
                let radius_squared = dx * dx + dy * dy + dz * dz;
                seed[[i, j, k]] = P0_PEAK_PA * (-radius_squared / two_sigma_squared).exp();
            }
        }
    }
    seed
}

// ─── Transparent boundary ────────────────────────────────────────────────────

/// A boundary that leaves the field untouched.
///
/// The comparison window is chosen so the wavefront never reaches the domain
/// edge within the reference's step count, so no absorption is required inside
/// the window and adding one would introduce a parameter the reference does not
/// share. The PML-specific trait methods default to `apply_acoustic`, so a
/// no-op `apply_acoustic` makes every variant transparent.
#[derive(Debug)]
struct TransparentBoundary;

impl Boundary for TransparentBoundary {
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn apply_acoustic(
        &mut self,
        _field: leto::ArrayViewMut3<f64>,
        _grid: &Grid,
        _time_step: usize,
    ) -> KwaversResult<()> {
        Ok(())
    }

    fn apply_acoustic_freq(
        &mut self,
        _field: &mut Array3<kwavers_math::fft::Complex64>,
        _grid: &Grid,
        _time_step: usize,
    ) -> KwaversResult<()> {
        Ok(())
    }

    fn apply_light(&mut self, _field: leto::ArrayViewMut3<f64>, _grid: &Grid, _time_step: usize) {}
}

// ─── kwavers run ─────────────────────────────────────────────────────────────

/// The solver configuration every reference comparison runs at.
///
/// One definition rather than one per runner: a comparison whose two entry
/// points had drifted apart in anti-aliasing or spectral correction would be
/// measuring the drift.
fn reference_pstd_config(dt: f64) -> PSTDConfig {
    let mut config = PSTDConfig::default();

    // Treeby & Cox (2010) kappa = sinc(c dt |k| / 2) is the k-space temporal
    // dispersion correction the reference solver applies; selecting it is what
    // makes the two schemes the same scheme rather than two neighbours.
    config.spectral_correction.enabled = true;
    config.spectral_correction.method = SpectralCorrectionMethod::Treeby2010;

    // The reference applies no anti-aliasing filter. Every case's excitation is
    // band-limited by construction, so filtering here would remove content the
    // reference retained and turn a scheme comparison into a filter comparison.
    config.anti_aliasing.enabled = false;

    config.absorption_mode = AbsorptionMode::Lossless;

    // The solver's internal PML is disabled for the same reason the external
    // boundary is transparent: the comparison window never sees the edge.
    config.boundary = kwavers_solver::pstd::config::BoundaryConfig::None;

    // The solver advances by `config.dt`, not by the argument passed to
    // `execute`, so the reference time step has to be installed here as well.
    config.dt = dt;
    config
}

/// Build the medium the reference was run against.
///
/// Absorption is deliberately *not* set here. The coefficient travels in
/// `PSTDConfig::absorption_mode` alone, and the medium keeps the water value
/// `HomogeneousMedium::new` seeds, so the absorbing case doubles as the
/// regression test for ADR 120: before that change the medium's defaulted
/// coefficient silently outranked the config's, the solver ran at water's
/// `0.0022` instead of the requested `40`, and the result was
/// indistinguishable from a lossless run. If the precedence regresses, the
/// absorbing case fails rather than quietly measuring the wrong medium.
///
/// Nonlinearity is left at the constructor's value because
/// `PSTDConfig::nonlinearity` is false on this path, so the medium's B/A never
/// enters the pressure update.
fn reference_medium(
    grid: &Grid,
    case: &CaseRecord,
    _absorption: AbsorptionMode,
) -> KwaversResult<Box<dyn kwavers_medium::Medium>> {
    let mut base = HomogeneousMedium::new(DENSITY_KG_M3, SOUND_SPEED_M_S, 0.0, 0.0, grid);
    if let Some(bona) = case.bona {
        // Nonlinearity has no config equivalent to carry it -- `PSTDConfig`
        // holds only the boolean that switches the term on -- so B/A travels on
        // the medium, which is also where k-Wave puts it. Absorption is left at
        // the constructor's value; a nonlinear case is otherwise lossless, and
        // `AbsorptionMode::Lossless` short-circuits before it is read.
        base.set_acoustic_properties(0.0, 1.5, bona)?;
    }

    let Some(interface) = case.layer_interface_cell else {
        return Ok(Box::new(base));
    };

    // Expand the uniform medium across the grid, then overwrite the two fields
    // the case varies. Expanding first keeps every property the case does not
    // vary identical to the uniform runs, so the pair isolates heterogeneity.
    let mut layered =
        kwavers_medium::heterogeneous::HeterogeneousMedium::from_homogeneous(&base, grid)
            .expect("expand the reference medium across the grid");
    let layer_c = case
        .layer_sound_speed_m_s
        .expect("a layered case records its layer sound speed");
    let layer_rho = case
        .layer_density_kg_m3
        .expect("a layered case records its layer density");
    let transition = case
        .layer_transition_cells
        .expect("a layered case records its transition width");

    for i in 0..grid.nx {
        // The same hyperbolic tangent the generator used, so the two codes see
        // the same medium rather than two roundings of the same intent.
        let blend = 0.5 * (1.0 + ((i as f64 - interface as f64) / transition).tanh());
        for j in 0..grid.ny {
            for k in 0..grid.nz {
                layered.sound_speed[[i, j, k]] =
                    SOUND_SPEED_M_S + (layer_c - SOUND_SPEED_M_S) * blend;
                layered.density[[i, j, k]] = DENSITY_KG_M3 + (layer_rho - DENSITY_KG_M3) * blend;
            }
        }
    }
    Ok(Box::new(layered))
}

/// Propagate `seed` for `steps` steps of `dt` through the kwavers k-space
/// pseudospectral solver and return the final pressure field.
fn run_pstd(
    grid: &Grid,
    case: &CaseRecord,
    seed: &Array3<f64>,
    dt: f64,
    steps: usize,
    absorption: AbsorptionMode,
) -> KwaversResult<Array3<f64>> {
    let mut config = reference_pstd_config(dt);
    config.absorption_mode = absorption.clone();

    let mut plugin_manager = PluginManager::new();
    plugin_manager.add_plugin(Box::new(PSTDPlugin::new(config, grid)?))?;

    let medium = reference_medium(grid, case, absorption)?;

    // Pressure occupies axis-0 index 0 of the unified field array.
    let mut fields = Array4::zeros((17, grid.nx, grid.ny, grid.nz));
    fields
        .index_axis_mut::<3>(0, 0)
        .expect("pressure field slot")
        .assign(seed);

    plugin_manager.initialize(grid, medium.as_ref())?;

    let sources = Vec::new();
    let mut boundary = TransparentBoundary;

    for step in 0..steps {
        let t = step as f64 * dt;
        plugin_manager.execute(
            &mut fields,
            grid,
            medium.as_ref(),
            &sources,
            &mut boundary,
            dt,
            t,
        )?;
    }

    Ok(fields
        .index_axis::<3>(0, 0)
        .expect("pressure field slot")
        .to_contiguous())
}

/// Propagate `seed` through the kwavers finite-difference solver on the
/// reference's own discretization and return the final pressure field.
///
/// This is a cross-scheme comparison rather than a like-for-like one: k-Wave is
/// exact in space, and this solver is fourth-order in space and second-order in
/// time, so the two are expected to separate by that scheme's dispersion error
/// and not to agree to storage precision. It is included because it measures
/// that separation against a real reference instead of against the
/// pseudospectral solver, which shares its k-space machinery and cannot act as
/// an independent oracle for it.
fn run_fdtd(grid: &Grid, seed: &Array3<f64>, dt: f64, steps: usize) -> KwaversResult<Array3<f64>> {
    let config = FdtdConfig {
        spatial_order: 4,
        staggered_grid: true,
        // The time step comes from the reference, so the Courant factor here is
        // only the config's own stability guard and never selects `dt`.
        cfl_factor: 0.95,
        subgridding: false,
        subgrid_factor: 2,
        enable_gpu_acceleration: false,
        nt: steps,
        dt,
        sensor_mask: None,
        ..Default::default()
    };

    let mut plugin_manager = PluginManager::new();
    plugin_manager.add_plugin(Box::new(FdtdPlugin::new(config, grid)?))?;

    let medium = HomogeneousMedium::new(DENSITY_KG_M3, SOUND_SPEED_M_S, 0.0, 0.0, grid);

    let mut fields = Array4::zeros((17, grid.nx, grid.ny, grid.nz));
    fields
        .index_axis_mut::<3>(0, 0)
        .expect("pressure field slot")
        .assign(seed);

    plugin_manager.initialize(grid, &medium)?;

    let sources = Vec::new();
    let mut boundary = TransparentBoundary;

    for step in 0..steps {
        let t = step as f64 * dt;
        plugin_manager.execute(&mut fields, grid, &medium, &sources, &mut boundary, dt, t)?;
    }

    Ok(fields
        .index_axis::<3>(0, 0)
        .expect("pressure field slot")
        .to_contiguous())
}

/// Configure the native PSTD solver with the source samples from the archive.
fn driven_pstd_solver(
    grid: &Grid,
    case: &CaseRecord,
    mut config: PSTDConfig,
) -> KwaversResult<PSTDSolver> {
    let cells = case.driven_cells();
    assert!(
        !cells.is_empty(),
        "a driven case records at least one source cell"
    );
    let (nx, ny, nz) = padded_shape(&case.shape);

    let mut mask = Array3::zeros((nx, ny, nz));
    for cell in &cells {
        let axis = |index: usize| cell.get(index).copied().unwrap_or(0);
        mask[[axis(0), axis(1), axis(2)]] = 1.0;
    }

    match case.source_mode.as_deref() {
        Some("additive") => {}
        other => panic!("unsupported reference source mode {other:?}"),
    }

    let source = GridSource {
        p_mask: Some(mask),
        p_signal: Some(load_reference_signal(case)),
        p_mode: SourceMode::Additive,
        ..GridSource::new_empty()
    };

    config.nonlinearity = case.bona.is_some();
    let medium = reference_medium(grid, case, config.absorption_mode.clone())?;
    PSTDSolver::new(config, grid.clone(), medium.as_ref(), source)
}

/// Propagate the case's driven point source and return the final pressure.
fn run_pstd_driven(
    grid: &Grid,
    case: &CaseRecord,
    dt: f64,
    steps: usize,
) -> KwaversResult<Array3<f64>> {
    let mut config = reference_pstd_config(dt);
    config.nt = steps;
    let mut solver = driven_pstd_solver(grid, case, config)?;
    solver.run_orchestrated(steps)?;
    Ok(solver.fields.p.to_contiguous())
}

/// The reference tone burst, presented as a `Source` for the plugin path.
///
/// The plugin path receives sources as `dyn Source` and asks them for a scalar
/// amplitude per step, where the solver path takes a `GridSource` carrying the
/// signal as an array. Wrapping the same stored samples in both shapes is what
/// makes the two paths comparable against one reference: any difference is in
/// how the paths inject, not in what they inject.
#[derive(Debug)]
struct StoredBurstSource {
    cell: (usize, usize, usize),
    samples: Vec<f64>,
    dt: f64,
    signal: kwavers_signal::SineWave,
}

impl StoredBurstSource {
    fn new(case: &CaseRecord) -> Self {
        let cell = case
            .source_cell
            .as_ref()
            .expect("a driven case records its source cell");
        let axis = |index: usize| cell.get(index).copied().unwrap_or(0);
        let signal = load_reference_signal(case);
        let samples = (0..signal.shape()[1]).map(|c| signal[[0, c]]).collect();
        Self {
            cell: (axis(0), axis(1), axis(2)),
            samples,
            dt: case.dt_s,
            // The stepper asks for `amplitude(t)` directly and never consults
            // `signal()`, which the trait requires but this source does not use.
            signal: kwavers_signal::SineWave::new(1.0, 1.0, 0.0),
        }
    }
}

impl Source for StoredBurstSource {
    fn create_mask(&self, grid: &Grid) -> Array3<f64> {
        let mut mask = Array3::zeros((grid.nx, grid.ny, grid.nz));
        mask[[self.cell.0, self.cell.1, self.cell.2]] = 1.0;
        mask
    }

    /// Return the stored sample for the step containing `t`.
    ///
    /// Nearest-step lookup rather than interpolation: the reference signal is
    /// defined at step boundaries and the solver only ever asks at them, so
    /// interpolating would invent values between samples that the reference
    /// solver never saw.
    fn amplitude(&self, t: f64) -> f64 {
        let step = (t / self.dt).round();
        if step < 0.0 {
            return 0.0;
        }
        self.samples.get(step as usize).copied().unwrap_or(0.0)
    }

    fn positions(&self) -> Vec<(f64, f64, f64)> {
        vec![(self.cell.0 as f64, self.cell.1 as f64, self.cell.2 as f64)]
    }

    fn signal(&self) -> &dyn kwavers_signal::Signal {
        &self.signal
    }
}

/// Propagate the case's driven source through the plugin path.
///
/// The solver path (`run_pstd_driven`) hands the solver a `GridSource` at
/// construction. This one hands the same excitation to `PluginManager::execute`
/// as a `dyn Source`, which is the route a multi-physics composition takes.
/// Both are compared against the same stored k-Wave field.
fn run_pstd_driven_via_plugin(
    grid: &Grid,
    case: &CaseRecord,
    dt: f64,
    steps: usize,
) -> KwaversResult<Array3<f64>> {
    let mut config = reference_pstd_config(dt);
    config.nt = steps;

    let mut plugin_manager = PluginManager::new();
    plugin_manager.add_plugin(Box::new(PSTDPlugin::new(config.clone(), grid)?))?;

    let medium = reference_medium(grid, case, config.absorption_mode.clone())?;
    let sources: Vec<std::sync::Arc<dyn Source>> =
        vec![std::sync::Arc::new(StoredBurstSource::new(case))];

    let mut fields = Array4::zeros((17, grid.nx, grid.ny, grid.nz));
    plugin_manager.initialize(grid, medium.as_ref())?;
    let mut boundary = TransparentBoundary;

    for step in 0..steps {
        let t = step as f64 * dt;
        plugin_manager.execute(
            &mut fields,
            grid,
            medium.as_ref(),
            &sources,
            &mut boundary,
            dt,
            t,
        )?;
    }

    Ok(fields
        .index_axis::<3>(0, 0)
        .expect("pressure field slot")
        .to_contiguous())
}

// ─── Metrics ─────────────────────────────────────────────────────────────────

/// Agreement of two fields over the comparison window.
#[derive(Debug)]
struct Agreement {
    /// Relative L2 error, normalized by the reference's L2 norm.
    relative_l2: f64,
    /// Relative L-infinity error, normalized by the reference's peak magnitude.
    relative_linf: f64,
    /// Pearson correlation coefficient of the two windows.
    correlation: f64,
    /// Number of cells compared.
    cells: usize,
}

/// Collect the cells of `field` whose Chebyshev distance from the grid centre
/// is at most `radius`, in a fixed traversal order.
///
/// The window is a cube rather than a ball so the selection is exactly the set
/// of cells that the manifest's clearance argument covers on every axis.
fn window(field: &Array3<f64>, shape: &[usize], radius: usize) -> Vec<f64> {
    let (nx, ny, nz) = padded_shape(shape);
    let span = |n: usize| {
        if n > 1 {
            let centre = n / 2;
            centre.saturating_sub(radius)..(centre + radius + 1).min(n)
        } else {
            0..1
        }
    };

    let mut values = Vec::new();
    for i in span(nx) {
        for j in span(ny) {
            for k in span(nz) {
                values.push(field[[i, j, k]]);
            }
        }
    }
    values
}

fn agreement(candidate: &[f64], reference: &[f64]) -> Agreement {
    assert_eq!(
        candidate.len(),
        reference.len(),
        "windows must have equal extent"
    );

    let mut error_squared = 0.0;
    let mut reference_squared = 0.0;
    let mut max_error = 0.0_f64;
    let mut max_reference = 0.0_f64;
    for (&got, &want) in candidate.iter().zip(reference) {
        let error = got - want;
        error_squared += error * error;
        reference_squared += want * want;
        max_error = max_error.max(error.abs());
        max_reference = max_reference.max(want.abs());
    }

    let n = candidate.len() as f64;
    let candidate_mean = candidate.iter().sum::<f64>() / n;
    let reference_mean = reference.iter().sum::<f64>() / n;
    let mut covariance = 0.0;
    let mut candidate_variance = 0.0;
    let mut reference_variance = 0.0;
    for (&got, &want) in candidate.iter().zip(reference) {
        let a = got - candidate_mean;
        let b = want - reference_mean;
        covariance += a * b;
        candidate_variance += a * a;
        reference_variance += b * b;
    }

    Agreement {
        relative_l2: (error_squared / reference_squared).sqrt(),
        relative_linf: max_error / max_reference,
        correlation: covariance / (candidate_variance * reference_variance).sqrt(),
        cells: candidate.len(),
    }
}

// ─── Case driver ─────────────────────────────────────────────────────────────

/// Report one case's measured agreement.
///
/// These metrics are the tests' evidence: the numbers ADR 119 and the README
/// cite come from this line, and a run that reports only pass or fail cannot
/// show that the agreement sits orders of magnitude inside its bound. Stdout is
/// where the test harness captures that.
fn report(name: &str, steps: usize, dt: f64, measured: &Agreement) {
    eprintln!(
        "{name}: steps={steps} dt={dt:e}s window={} cells rel_l2={:.6e} rel_linf={:.6e} r={:.9}",
        measured.cells, measured.relative_l2, measured.relative_linf, measured.correlation
    );
}

/// Run one manifest case and return its agreement with the stored k-Wave field.
fn compare_case(name: &str) -> Agreement {
    let manifest = load_manifest();
    let case = manifest
        .cases
        .get(name)
        .unwrap_or_else(|| panic!("manifest has no case {name}"));

    let (nx, ny, nz) = padded_shape(&case.shape);
    let grid = Grid::new(nx, ny, nz, case.dx_m, case.dx_m, case.dx_m).expect("reference grid");

    // The stored seed is the generator's own record of the initial condition.
    // Checking the recomputed seed against it proves the two codes were handed
    // the same problem; without this the comparison could silently drift.
    let stored_seed = load_reference_field(case, "p0");
    let seed = gaussian_seed(&case.shape);
    let (nx_s, ny_s, nz_s) = padded_shape(&case.shape);
    let mut seed_deviation = 0.0_f64;
    for i in 0..nx_s {
        for j in 0..ny_s {
            for k in 0..nz_s {
                seed_deviation =
                    seed_deviation.max((seed[[i, j, k]] - stored_seed[[i, j, k]]).abs());
            }
        }
    }
    assert!(
        seed_deviation <= SEED_AGREEMENT_ABS,
        "{name}: recomputed seed deviates from the stored reference seed by          {seed_deviation:e}, above the {SEED_AGREEMENT_ABS:e} storage round-trip bound"
    );

    let final_pressure = run_pstd(&grid, case, &seed, case.dt_s, case.steps, case.absorption())
        .expect("kwavers pseudospectral run");
    let reference = load_reference_field(case, "p_final");

    let radius = case.compare_radius_cells;
    let measured = agreement(
        &window(&final_pressure, &case.shape, radius),
        &window(&reference, &case.shape, radius),
    );
    report(name, case.steps, case.dt_s, &measured);
    measured
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[test]
fn pstd_matches_kwave_on_the_two_dimensional_homogeneous_ivp() {
    let measured = compare_case("ivp_homogeneous_2d");
    assert_parity("ivp_homogeneous_2d", &measured, PARITY_RELATIVE_L2_MAX);
}

#[test]
fn pstd_matches_kwave_on_the_three_dimensional_homogeneous_ivp() {
    let measured = compare_case("ivp_homogeneous_3d");
    assert_parity("ivp_homogeneous_3d", &measured, PARITY_RELATIVE_L2_MAX);
}

/// Acceptance bounds shared by every case, with the residual they admit.
///
/// Both codes integrate the same lossless first-order system with the same
/// Treeby-Cox corrected k-space leapfrog over the same grid, time step, and step
/// count, so the residual is not a truncation error that shrinks with
/// resolution. Two identified sources set its floor:
///
/// * The reference field is produced and stored in single precision
///   (`data_cast="single"`), contributing about `1.2e-7` relative per value and,
///   accumulated over the case's hundred-odd steps, about `1e-6` relative in
///   total. This dominates the two-dimensional case, which measures `5e-7`.
/// * The comparison window sits four cells from the domain edge in the
///   three-dimensional case, where the reference absorbs into a perfectly
///   matched layer and kwavers is periodic. The pseudospectral operator has
///   global support, so a small fraction of the outgoing field re-enters the
///   window. This dominates the three-dimensional case, which measures `1e-4`.
///
/// `1e-3` clears the larger of the two by an order of magnitude and sits an
/// order inside the `1e-2` figure the k-Wave comparison module states as its own
/// acceptance threshold. A bound tighter than this would be fitted to the two
/// measurements rather than derived from the sources above.
const PARITY_RELATIVE_L2_MAX: f64 = 1.0e-3;

/// L-infinity concentrates the same residual into the single worst cell rather
/// than averaging it. Across every case measured here the pointwise error runs
/// about twice the L2 error, so each case's L-infinity bound is derived from its
/// own L2 bound at five times that ratio rather than being stated independently.
const PARITY_LINF_TO_L2_RATIO: f64 = 5.0;

/// The absorbing case's bound.
///
/// Its residual is not the lossless case's storage-precision floor: the two
/// codes implement the fractional-Laplacian absorption operator and its
/// Kramers-Kronig dispersion partner `eta tan(pi y / 2)` with different
/// discretizations, and that difference does not shrink with resolution. The
/// measurement is `8.1e-3`; `2e-2` clears it with margin while staying far below
/// the `0.32` attenuation the case is testing, so the bound cannot be met by a
/// solver that has mismodelled the absorption it is meant to reproduce.
const ABSORBING_RELATIVE_L2_MAX: f64 = 2.0e-2;

/// The layered case's bound.
///
/// Heterogeneity moves the residual for reasons the uniform cases do not have:
/// the density gradient enters the momentum update through a term the two codes
/// discretize differently, and the reflected and transmitted amplitudes depend
/// on the interface profile as each code samples it. Neither shrinks with
/// resolution at fixed profile width, so the bound is stated at the level those
/// choices produce rather than as a convergence rate. The measurement is
/// `7.97e-3`, close to the absorbing case's `8.1e-3` and for the same kind of
/// reason; `2e-2` clears it with margin while staying an order below the `0.27`
/// separation from a uniform run that the case is testing.
const LAYERED_RELATIVE_L2_MAX: f64 = 2.0e-2;

/// The correlation floor is the published k-Wave parity standard the README
/// cites. It is the shape oracle: invariant to a pure scale error, so it
/// isolates a genuine difference in the propagated waveform.
const PARITY_CORRELATION_MIN: f64 = 0.9999;

fn assert_parity(name: &str, measured: &Agreement, relative_l2_max: f64) {
    assert!(
        measured.correlation >= PARITY_CORRELATION_MIN,
        "{name}: correlation {:.9} below the {PARITY_CORRELATION_MIN} k-Wave parity standard (rel_l2 {:.6e}, rel_linf {:.6e})",
        measured.correlation,
        measured.relative_l2,
        measured.relative_linf
    );
    assert!(
        measured.relative_l2 <= relative_l2_max,
        "{name}: relative L2 {:.6e} above the {relative_l2_max:e} bound          (r {:.9})",
        measured.relative_l2,
        measured.correlation
    );
    assert!(
        measured.relative_linf <= relative_l2_max * PARITY_LINF_TO_L2_RATIO,
        "{name}: relative L-infinity {:.6e} above the {:e} bound (r {:.9})",
        measured.relative_linf,
        relative_l2_max * PARITY_LINF_TO_L2_RATIO,
        measured.correlation
    );
}

/// A single step of over- or under-propagation must be visible to the oracle.
///
/// Without this, the parity bounds above could be met by a comparison that had
/// stopped depending on the solver at all: any window loose enough to accept a
/// wrong final time is not measuring propagation. At CFL 0.15 one step moves the
/// field 0.15 cells against a seed of width 3 cells, which is the smallest
/// perturbation the reference data can express, and it must cost at least two
/// orders of magnitude of relative L2 error.
///
/// This also pins the step-count convention. `kgrid.Nt` counts k-Wave's time
/// *points*, so the manifest's `steps` is `Nt - 1` propagation intervals;
/// recording `Nt` instead lands exactly on the `+1` case measured here.
const TIME_DISCRIMINATION_FACTOR: f64 = 100.0;

#[test]
fn parity_degrades_when_the_step_count_is_wrong() {
    for name in [
        "ivp_homogeneous_2d",
        "ivp_homogeneous_3d",
        "src_tone_burst_2d",
    ] {
        let manifest = load_manifest();
        let case = manifest
            .cases
            .get(name)
            .unwrap_or_else(|| panic!("manifest has no case {name}"));
        let (nx, ny, nz) = padded_shape(&case.shape);
        let grid = Grid::new(nx, ny, nz, case.dx_m, case.dx_m, case.dx_m).expect("reference grid");
        let seed = gaussian_seed(&case.shape);

        let reference = load_reference_field(case, "p_final");
        let reference_window = window(&reference, &case.shape, case.compare_radius_cells);

        let measure = |steps: usize| {
            let field = if case.source_cell.is_some() {
                run_pstd_driven(&grid, case, case.dt_s, steps).expect("kwavers driven run")
            } else {
                run_pstd(&grid, case, &seed, case.dt_s, steps, case.absorption())
                    .expect("kwavers run")
            };
            agreement(
                &window(&field, &case.shape, case.compare_radius_cells),
                &reference_window,
            )
        };

        let exact = measure(case.steps);
        for wrong in [case.steps - 1, case.steps + 1] {
            let perturbed = measure(wrong);
            assert!(
                perturbed.relative_l2 >= exact.relative_l2 * TIME_DISCRIMINATION_FACTOR,
                "{name}: {wrong} steps gives relative L2 {:.6e}, less than                  {TIME_DISCRIMINATION_FACTOR}x the {:.6e} at the correct {} steps;                  the comparison is not resolving propagation time",
                perturbed.relative_l2,
                exact.relative_l2,
                case.steps
            );
        }
    }
}

/// Measure the finite-difference solver against the same k-Wave reference.
///
/// Reported, not asserted at the pseudospectral bound: the two schemes differ by
/// construction, and the point of the measurement is the size of that
/// difference against an independent reference.
#[test]
fn fdtd_separates_from_kwave_by_its_dispersion_error() {
    let name = "ivp_homogeneous_2d";
    let manifest = load_manifest();
    let case = manifest
        .cases
        .get(name)
        .unwrap_or_else(|| panic!("manifest has no case {name}"));
    let (nx, ny, nz) = padded_shape(&case.shape);
    let grid = Grid::new(nx, ny, nz, case.dx_m, case.dx_m, case.dx_m).expect("reference grid");
    let seed = gaussian_seed(&case.shape);

    let reference = load_reference_field(case, "p_final");

    let field =
        run_fdtd(&grid, &seed, case.dt_s, case.steps).expect("kwavers finite-difference run");
    let measured = agreement(
        &window(&field, &case.shape, case.compare_radius_cells),
        &window(&reference, &case.shape, case.compare_radius_cells),
    );

    report("ivp_homogeneous_2d/fdtd", case.steps, case.dt_s, &measured);

    // A fourth-order-in-space staggered scheme carries a relative phase error of
    // order `(k dx)^4 / 30` per wavelength travelled. Because that error is
    // quartic in the wavenumber it is set by the highest resolved content, not
    // the dominant content: a `sigma = 3 dx` Gaussian has a spectral width of
    // `1/3` rad per cell, so its three-sigma edge sits near `k dx ~ 1`, giving
    // `1/30 ~ 3e-2`. The measured `2.5e-2` is that number. `5e-2` bounds it with
    // margin for the second-order temporal term, and is loose enough that this
    // test reports a scheme difference rather than policing one.
    assert!(
        measured.relative_l2 <= 5.0e-2,
        "{name}: finite-difference relative L2 {:.6e} exceeds the dispersion-error          band this scheme is expected to occupy (r {:.9})",
        measured.relative_l2,
        measured.correlation
    );

    // The waveform must still be the same waveform: a dispersion error shifts
    // phase, it does not decorrelate. Falling below this means the scheme is
    // wrong, not merely dispersive.
    assert!(
        measured.correlation >= 0.99,
        "{name}: finite-difference correlation {:.9} is too low to be dispersion          alone (rel_l2 {:.6e})",
        measured.correlation,
        measured.relative_l2
    );
}

/// The absorbing case must match k-Wave, and must differ from the lossless one.
///
/// Matching alone would not establish that the absorption model runs: a solver
/// that silently ignored `PowerLaw` would produce the lossless field, and if the
/// coefficient were small enough that field would still sit inside the parity
/// bound. The reference pair is therefore generated with identical grid, seed,
/// time step, and step count, one variable changed, and this test asserts both
/// halves — agreement with the absorbing reference, and separation from the
/// lossless one.
#[test]
fn pstd_matches_kwave_with_power_law_absorption() {
    let measured = compare_case("ivp_absorbing_2d");
    assert_parity("ivp_absorbing_2d", &measured, ABSORBING_RELATIVE_L2_MAX);

    let manifest = load_manifest();
    let absorbing = manifest
        .cases
        .get("ivp_absorbing_2d")
        .expect("manifest has the absorbing case");
    assert!(
        matches!(absorbing.absorption(), AbsorptionMode::PowerLaw { .. }),
        "the absorbing case's manifest record carries no power-law coefficient,          so this test would silently reduce to the lossless one"
    );

    // The two references share every parameter but absorption, so comparing the
    // stored fields measures the model's effect in the reference solver and
    // needs no kwavers run of its own.
    let lossless = manifest
        .cases
        .get("ivp_homogeneous_2d")
        .expect("manifest has the lossless case");
    assert_eq!(
        (absorbing.shape.clone(), absorbing.steps, absorbing.dt_s),
        (lossless.shape.clone(), lossless.steps, lossless.dt_s),
        "the absorbing and lossless cases must differ only in absorption"
    );

    let read = |case: &CaseRecord| {
        window(
            &load_reference_field(case, "p_final"),
            &case.shape,
            case.compare_radius_cells,
        )
    };
    let separation = agreement(&read(absorbing), &read(lossless));

    // At 40 dB/(MHz^1.5 cm) over the 1.5 mm this wave travels, with the seed's
    // dominant content near 0.8 MHz, the expected attenuation is
    // 40 * 0.8^1.5 * 0.15 cm ~ 4 dB, an amplitude factor near 0.6. The measured
    // separation is 0.53 relative L2. Requiring 0.2 keeps the guard far above
    // the parity bound it is protecting (1e-3) while staying well clear of the
    // measurement, so it fails on absorption being absent rather than on
    // absorption being slightly mismodelled — which the parity assertion above
    // already covers.
    assert!(
        separation.relative_l2 >= 0.2,
        "the absorbing and lossless reference fields differ by only {:.6e}          relative L2; the absorbing case cannot discriminate an absent          absorption model from a correct one",
        separation.relative_l2
    );
}

/// The layered case must match k-Wave, and must differ from the uniform one.
///
/// Same structure as the absorbing case and for the same reason: a solver that
/// ignored the medium arrays would reproduce the uniform field, so agreement
/// alone proves nothing. The reference pair shares grid, seed, and interface-free
/// physics; only sound speed and density vary.
#[test]
fn pstd_matches_kwave_on_a_layered_medium() {
    let measured = compare_case("ivp_layered_2d");

    let manifest = load_manifest();
    let layered = manifest
        .cases
        .get("ivp_layered_2d")
        .expect("manifest has the layered case");
    // The medium builder treats a missing interface as uniform, so a record
    // without one would silently shrink this test to the uniform case; unwrap
    // the value here instead of asserting its existence.
    let Some(_interface_cell) = layered.layer_interface_cell else {
        panic!(
            "the layered case's manifest record carries no interface, so this test \
             would silently reduce to a uniform one"
        );
    };

    // The uniform case runs a different time step, so the two stored fields are
    // not directly comparable. Comparing the layered reference against a kwavers
    // run on a *uniform* medium at the layered case's own discretization keeps
    // every other variable fixed and isolates the medium.
    let (nx, ny, nz) = padded_shape(&layered.shape);
    let grid = Grid::new(nx, ny, nz, layered.dx_m, layered.dx_m, layered.dx_m).expect("grid");
    let seed = gaussian_seed(&layered.shape);
    let uniform_record = CaseRecord {
        layer_sound_speed_m_s: None,
        layer_density_kg_m3: None,
        layer_interface_cell: None,
        layer_transition_cells: None,
        ..layered.clone()
    };
    let uniform = run_pstd(
        &grid,
        &uniform_record,
        &seed,
        layered.dt_s,
        layered.steps,
        AbsorptionMode::Lossless,
    )
    .expect("uniform-medium run at the layered case's discretization");

    let reference = load_reference_field(layered, "p_final");

    let radius = layered.compare_radius_cells;
    let separation = agreement(
        &window(&uniform, &layered.shape, radius),
        &window(&reference, &layered.shape, radius),
    );

    // The interface sits 8 cells from the seed and the wavefront reaches it
    // around step 53 of 120, so by the final step the reference carries a
    // transmitted wave, a reflection back through the seed, and a refracted
    // front, none of which the uniform run produces. Requiring 0.2 relative L2
    // keeps the guard far above the parity bound it protects while staying well
    // clear of the measurement, so it fails on the medium being ignored rather
    // than on it being slightly mismodelled.
    report(
        "ivp_layered_2d/uniform-vs-layered-reference",
        layered.steps,
        layered.dt_s,
        &separation,
    );
    assert_parity("ivp_layered_2d", &measured, LAYERED_RELATIVE_L2_MAX);
    assert!(
        separation.relative_l2 >= 0.2,
        "a uniform-medium run differs from the layered reference by only          {:.6e} relative L2; the layered case cannot discriminate a solver that          ignores the medium arrays from one that reads them",
        separation.relative_l2
    );
}

/// The driven case's bound.
///
/// A driven run exercises machinery no initial-value case touches -- the source
/// mask's cell lookup, the per-step signal indexing, k-Wave's scaling of the
/// source term, and the k-space source correction applied to it -- so its
/// residual carries every difference in those conventions on top of the
/// propagation difference the other cases measure. It lands at `2.58e-3`;
/// `1e-2` clears that with margin and remains two orders below the `0.26`
/// separation a single wrong step produces.
const DRIVEN_RELATIVE_L2_MAX: f64 = 1.0e-2;

/// A time-varying point source must reproduce k-Wave's driven field.
///
/// Every other case seeds an initial pressure and lets it evolve, which never
/// reaches the source injection path. That path is the one a real driven
/// simulation runs on, and it carries four conventions the initial-value cases
/// cannot check: where the mask's cell sits, which signal column a step
/// consumes, how the source term is scaled, and whether the k-space source
/// correction is applied. All four have to be right at once for this to pass.
#[test]
fn pstd_matches_kwave_on_a_driven_point_source() {
    let manifest = load_manifest();
    let case = manifest
        .cases
        .get("src_tone_burst_2d")
        .expect("manifest has the driven case");
    // run_pstd_driven and window_peak_radius each unwrap the source cell at the
    // point of use; extract it here too so a missing cell fails before the run
    // rather than being asserted away.
    let Some(_source_cell) = case.source_cell.as_ref() else {
        panic!(
            "the driven case's manifest record carries no source cell, so this test \
             would silently run an undriven simulation"
        );
    };

    let (nx, ny, nz) = padded_shape(&case.shape);
    let grid = Grid::new(nx, ny, nz, case.dx_m, case.dx_m, case.dx_m).expect("reference grid");
    let field = run_pstd_driven(&grid, case, case.dt_s, case.steps).expect("driven run");
    let reference = load_reference_field(case, "p_final");

    let radius = case.compare_radius_cells;
    let reference_window = window(&reference, &case.shape, radius);
    let measured = agreement(&window(&field, &case.shape, radius), &reference_window);
    report("src_tone_burst_2d", case.steps, case.dt_s, &measured);
    assert_parity("src_tone_burst_2d", &measured, DRIVEN_RELATIVE_L2_MAX);

    // A correct-looking ring alone is insufficient: preserve both location
    // and pressure amplitude, and reject a drive that deposits no pressure.
    let amplified: Vec<_> = reference_window.iter().map(|p| p * 1.1).collect();
    let one_cell_off =
        Array3::from_shape_fn((nx, ny, nz), |[i, j, k]| reference[[(i + 1) % nx, j, k]]);
    for (fault, candidate) in [
        ("no pressure", vec![0.0; reference_window.len()]),
        ("10% gain error", amplified),
        (
            "one-cell spatial shift",
            window(&one_cell_off, &case.shape, radius),
        ),
    ] {
        let rejected = agreement(&candidate, &reference_window);
        assert!(
            rejected.relative_l2 > DRIVEN_RELATIVE_L2_MAX,
            "the driven reference does not distinguish {fault}: relative L2 {}",
            rejected.relative_l2
        );
    }

    // The burst has ended by the final step, so the field is an outgoing ring
    // rather than a source still ringing. Requiring the peak to sit away from
    // the source cell is what distinguishes a propagating solution from one
    // that merely deposited energy where the mask is.
    let (peak_value, peak_radius) = window_peak_radius(&field, case);
    assert!(
        peak_radius >= 8.0,
        "the driven field peaks {peak_radius:.1} cells from the source at          {peak_value:.6}; a propagating burst should have left the source cell"
    );
}

#[derive(Deserialize)]
struct ReceiverReference {
    base_archive_sha256: String,
    dt_s: f64,
    probe_xy: Vec<[usize; 2]>,
    pressure_pa: Vec<Vec<f64>>,
}

#[test]
fn pstd_matches_kwave_driven_receiver_traces() {
    const RELATIVE_LINF_MAX: f64 = 0.05;

    let manifest = load_manifest();
    let case = &manifest.cases["src_tone_burst_2d"];
    let reference: ReceiverReference = serde_json::from_str(include_str!(
        "reference/kwave/src_tone_burst_2d_probes.json"
    ))
    .expect("parse the k-Wave receiver fixture");
    assert_eq!(reference.base_archive_sha256, case.sha256);
    assert_eq!(reference.dt_s, case.dt_s);
    assert_eq!(reference.probe_xy.len(), 4);
    assert_eq!(reference.pressure_pa.len(), reference.probe_xy.len());

    let (nx, ny, nz) = padded_shape(&case.shape);
    let grid = Grid::new(nx, ny, nz, case.dx_m, case.dx_m, case.dx_m).expect("reference grid");
    let mut sensor_mask = Array3::from_elem((nx, ny, nz), false);
    for &[x, y] in &reference.probe_xy {
        assert!(
            !sensor_mask[[x, y, 0]],
            "duplicate reference probe ({x}, {y})"
        );
        sensor_mask[[x, y, 0]] = true;
    }

    let mut config = reference_pstd_config(case.dt_s);
    config.nt = case.steps;
    config.sensor_mask = Some(sensor_mask);
    let mut solver = driven_pstd_solver(&grid, case, config).expect("driven PSTD solver");
    solver
        .run_orchestrated(case.steps)
        .expect("driven receiver run");
    // The recorder also allocates space for an IVP initial-condition sample.
    // The recorded view counts actual samples rather than that capacity.
    let recorded = solver
        .recorded_pressure_view()
        .expect("recorded sensor pressure");
    assert_eq!(recorded.shape(), [reference.probe_xy.len(), case.steps]);
    assert_eq!(solver.sensor_indices().len(), reference.probe_xy.len());

    for (&[x, y], expected) in reference.probe_xy.iter().zip(&reference.pressure_pa) {
        let row = solver
            .sensor_indices()
            .iter()
            .position(|&cell| cell == (x, y, 0))
            .expect("reference probe corresponds to a recorded sensor");
        let actual: Vec<_> = (0..case.steps).map(|step| recorded[[row, step]]).collect();
        assert_eq!(expected.len(), case.steps);
        assert!(actual.iter().chain(expected).all(|p| p.is_finite()));

        let measured = agreement(&actual, expected);
        eprintln!(
            "src_tone_burst_2d receiver ({x}, {y}): {} samples at dt={:e} s, rel_l2={:.6e}, rel_linf={:.6e}",
            case.steps, case.dt_s, measured.relative_l2, measured.relative_linf
        );
        assert!(
            measured.relative_l2 < DRIVEN_RELATIVE_L2_MAX
                && measured.relative_linf < RELATIVE_LINF_MAX,
            "receiver ({x}, {y}): L2 = {}, L∞ = {}",
            measured.relative_l2,
            measured.relative_linf
        );

        // An unintended zero initial sample delays a driven trace by one update.
        let delayed: Vec<_> = std::iter::once(0.0)
            .chain(actual.iter().copied())
            .take(case.steps)
            .collect();
        let shifted = agreement(&delayed, expected);
        assert!(
            shifted.relative_l2 >= DRIVEN_RELATIVE_L2_MAX
                || shifted.relative_linf >= RELATIVE_LINF_MAX,
            "receiver ({x}, {y}) did not distinguish a one-step delay"
        );
    }
}

/// Return the magnitude and source-relative radius of the field's largest cell.
fn window_peak_radius(field: &Array3<f64>, case: &CaseRecord) -> (f64, f64) {
    let (nx, ny, nz) = padded_shape(&case.shape);
    let cell = case.source_cell.as_ref().expect("driven case");
    let axis = |index: usize| cell.get(index).copied().unwrap_or(0) as f64;
    let (sx, sy) = (axis(0), axis(1));
    let mut best = (0.0_f64, 0.0_f64);
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nz {
                let value = field[[i, j, k]].abs();
                if value > best.0 {
                    let dx = i as f64 - sx;
                    let dy = j as f64 - sy;
                    best = (value, dx.hypot(dy));
                }
            }
        }
    }
    best
}

/// The two injection routes are the same computation, so they agree to
/// round-off rather than to the parity bound.
///
/// The measurement is `4.0e-13` relative L2 over a field of order `0.09`, which
/// is the accumulated difference of a few reordered floating-point operations
/// across 151 steps. `1e-10` clears that by two hundred times while staying
/// seven orders below the `2.58e-3` at which either route differs from k-Wave,
/// so this cannot be satisfied by two routes that merely both happen to be
/// close to the reference.
const INJECTION_ROUTE_AGREEMENT_MAX: f64 = 1.0e-10;

/// The plugin path must drive the simulation, and reach the same answer.
///
/// `PSTDPlugin` constructs its solver in `initialize`, which is not given the
/// sources: they arrive through `PluginContext`, which only `update` receives.
/// Until they were registered there, the solver kept the empty `GridSource` it
/// was built with, and a caller who supplied sources through
/// `PluginManager::execute` got a simulation that ran, reported success, and was
/// never driven. Nothing failed, so nothing said so.
///
/// This asserts three things, because the parity bound alone would not have
/// caught the defect had the field merely been attenuated rather than absent:
/// the plugin path matches k-Wave at the driven case's own bound; it agrees with
/// the solver path to round-off; and its field carries the reference's
/// amplitude, which is what an undriven run cannot fake.
#[test]
fn the_plugin_path_drives_the_solver_it_was_given_sources_for() {
    let manifest = load_manifest();
    let case = manifest
        .cases
        .get("src_tone_burst_2d")
        .expect("manifest has the driven case");
    let (nx, ny, nz) = padded_shape(&case.shape);
    let grid = Grid::new(nx, ny, nz, case.dx_m, case.dx_m, case.dx_m).expect("reference grid");
    let radius = case.compare_radius_cells;

    let reference = load_reference_field(case, "p_final");
    let reference_window = window(&reference, &case.shape, radius);

    let via_plugin = run_pstd_driven_via_plugin(&grid, case, case.dt_s, case.steps)
        .expect("driven run through the plugin path");
    let plugin_window = window(&via_plugin, &case.shape, radius);
    let measured = agreement(&plugin_window, &reference_window);
    report("src_tone_burst_2d/plugin", case.steps, case.dt_s, &measured);
    assert_parity(
        "src_tone_burst_2d/plugin",
        &measured,
        DRIVEN_RELATIVE_L2_MAX,
    );

    let via_solver =
        run_pstd_driven(&grid, case, case.dt_s, case.steps).expect("driven run, solver path");
    let cross = agreement(&plugin_window, &window(&via_solver, &case.shape, radius));
    assert!(
        cross.relative_l2 <= INJECTION_ROUTE_AGREEMENT_MAX,
        "the plugin and solver injection routes differ by {:.6e} relative L2,          above the {INJECTION_ROUTE_AGREEMENT_MAX:e} round-off bound; they are          no longer the same computation",
        cross.relative_l2
    );

    let peak = |values: &[f64]| values.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let plugin_peak = peak(&plugin_window);
    let reference_peak = peak(&reference_window);
    assert!(
        plugin_peak >= 0.5 * reference_peak,
        "the plugin path's field peaks at {plugin_peak:.6} against the          reference's {reference_peak:.6}; a run whose sources were discarded          would sit near zero here"
    );
}

/// The nonlinear case's bound.
///
/// Its residual carries everything the driven case's does, plus the two codes'
/// differing evaluation of the nonlinear equation of state at each step. It
/// measures `3.30e-3`, barely above the driven case's `2.58e-3`, which says the
/// nonlinear term itself is where the two agree most closely. `1e-2` clears it
/// with margin while staying a factor of four below the `4.6e-2` separation
/// from a linear run that the case is testing, so it cannot be met by a solver
/// that has dropped the nonlinear term.
const NONLINEAR_RELATIVE_L2_MAX: f64 = 1.0e-2;

/// Finite-amplitude propagation must match k-Wave, and must differ from linear.
///
/// The reference pair shares grid, seed, source, and discretization; only B/A
/// changes. Agreement alone would not establish that the nonlinear term ran,
/// because a solver that ignored it would produce the linear field, and at a
/// realistic B/A that field sits `1.5e-2` away — close enough to the parity
/// bound to be ambiguous. The case therefore runs at `B/A = 20`, where the
/// separation is `4.58e-2`, and asserts it.
#[test]
fn pstd_matches_kwave_with_finite_amplitude_propagation() {
    let manifest = load_manifest();
    let case = manifest
        .cases
        .get("src_nonlinear_2d")
        .expect("manifest has the nonlinear case");
    // The driver maps a missing B/A to linear propagation, so a record without
    // one would silently shrink this test to the linear case; unwrap the value
    // here instead of asserting its existence.
    let Some(_bona) = case.bona else {
        panic!(
            "the nonlinear case's manifest record carries no B/A, so this test would \
             silently reduce to the linear one"
        );
    };

    let (nx, ny, nz) = padded_shape(&case.shape);
    let grid = Grid::new(nx, ny, nz, case.dx_m, case.dx_m, case.dx_m).expect("reference grid");
    let radius = case.compare_radius_cells;

    let reference = load_reference_field(case, "p_final");
    let reference_window = window(&reference, &case.shape, radius);

    let field = run_pstd_driven(&grid, case, case.dt_s, case.steps).expect("nonlinear run");
    let measured = agreement(&window(&field, &case.shape, radius), &reference_window);
    report("src_nonlinear_2d", case.steps, case.dt_s, &measured);
    assert_parity("src_nonlinear_2d", &measured, NONLINEAR_RELATIVE_L2_MAX);

    // The same case with the nonlinear term switched off. Every other input is
    // identical, so the separation measures the term and nothing else.
    let linear_record = CaseRecord {
        bona: None,
        ..case.clone()
    };
    let linear = run_pstd_driven(&grid, &linear_record, case.dt_s, case.steps)
        .expect("linear run at the nonlinear case's amplitude");
    let separation = agreement(&window(&linear, &case.shape, radius), &reference_window);
    report(
        "src_nonlinear_2d/linear-vs-nonlinear-reference",
        case.steps,
        case.dt_s,
        &separation,
    );
    assert!(
        separation.relative_l2 >= 2.0e-2,
        "a linear run differs from the nonlinear reference by only {:.6e} \
         relative L2; the case cannot discriminate a solver that drops the \
         nonlinear term from one that evaluates it",
        separation.relative_l2
    );
}

/// The distributed case's bound.
///
/// Its residual is the driven case's, four sources over. Nothing new enters
/// except superposition, which both codes perform in the same linear medium, so
/// it lands beside the single-cell case rather than above it.
const DISTRIBUTED_RELATIVE_L2_MAX: f64 = 1.0e-2;

/// How far a permuted mask-to-signal mapping must move the field.
///
/// Reversing the signal rows sends each cell its neighbour's amplitude. The
/// four scales are distinct, so a solver that honours the ordering produces a
/// materially different field and one that ignores it produces the same field
/// twice. `0.1` is two orders above the parity residual and an order below the
/// measured separation, so it distinguishes those two cases and not much else.
const ORDERING_SENSITIVITY_MIN: f64 = 0.1;

/// A distributed source must match k-Wave, cell for cell.
///
/// Every other driven case uses one masked cell, where there is exactly one
/// signal row and the mapping between mask and signal is unobservable. k-Wave
/// orders a mask's points by column-major linear index; kwavers claims to match
/// that in `collect_pressure_indices_fortran`, and until this case nothing
/// tested the claim.
///
/// The four cells are placed so column-major and row-major orderings differ,
/// and each drives the same burst at a distinct amplitude, which makes any
/// permutation of the mapping a different field rather than the same field
/// relabelled. The reference's own ordering was verified independently before
/// this comparison existed: a probe driving only the last cell in column-major
/// order produced a field symmetric about `(40, 34)` to `6e-5`, against `1.41`
/// for every other candidate (ADR 119).
#[test]
fn pstd_matches_kwave_on_a_distributed_source() {
    let manifest = load_manifest();
    let case = manifest
        .cases
        .get("src_distributed_2d")
        .expect("manifest has the distributed case");
    let cells = case.driven_cells();
    assert!(
        cells.len() > 1,
        "the distributed case records {} cell(s); with one cell the mask-to-signal \
         mapping is unobservable and this test reduces to the single-cell one",
        cells.len()
    );

    let (nx, ny, nz) = padded_shape(&case.shape);
    let grid = Grid::new(nx, ny, nz, case.dx_m, case.dx_m, case.dx_m).expect("reference grid");
    let radius = case.compare_radius_cells;

    let reference = load_reference_field(case, "p_final");
    let reference_window = window(&reference, &case.shape, radius);

    let field = run_pstd_driven(&grid, case, case.dt_s, case.steps).expect("distributed run");
    let measured = agreement(&window(&field, &case.shape, radius), &reference_window);
    report("src_distributed_2d", case.steps, case.dt_s, &measured);
    assert_parity("src_distributed_2d", &measured, DISTRIBUTED_RELATIVE_L2_MAX);

    // Reverse the mapping and require the field to move. Without this the case
    // would pass for a solver that drove the right cells with the wrong
    // signals, or ignored the ordering entirely — which is the only thing the
    // single-cell cases cannot rule out.
    let permuted = run_pstd_driven_with_reversed_signal(&grid, case, case.dt_s, case.steps)
        .expect("distributed run with reversed signal rows");
    let separation = agreement(&window(&permuted, &case.shape, radius), &reference_window);
    report(
        "src_distributed_2d/reversed-mapping",
        case.steps,
        case.dt_s,
        &separation,
    );
    assert!(
        separation.relative_l2 >= ORDERING_SENSITIVITY_MIN,
        "reversing the mask-to-signal mapping moved the field by only {:.6e} \
         relative L2; the case cannot tell a solver that honours k-Wave's \
         column-major cell ordering from one that does not",
        separation.relative_l2
    );
}

/// Drive the case with its signal rows reversed, leaving everything else alone.
///
/// This exists only to prove the mapping is load-bearing. It is a deliberate
/// mis-assignment, not an alternative convention.
fn run_pstd_driven_with_reversed_signal(
    grid: &Grid,
    case: &CaseRecord,
    dt: f64,
    steps: usize,
) -> KwaversResult<Array3<f64>> {
    let cells = case.driven_cells();
    let (nx, ny, nz) = padded_shape(&case.shape);

    let mut mask = Array3::zeros((nx, ny, nz));
    for cell in &cells {
        let axis = |index: usize| cell.get(index).copied().unwrap_or(0);
        mask[[axis(0), axis(1), axis(2)]] = 1.0;
    }

    let ordered = load_reference_signal(case);
    let (rows, columns) = (ordered.shape()[0], ordered.shape()[1]);
    let mut reversed = Array2::zeros((rows, columns));
    for row in 0..rows {
        for column in 0..columns {
            reversed[[row, column]] = ordered[[rows - 1 - row, column]];
        }
    }

    let source = GridSource {
        p_mask: Some(mask),
        p_signal: Some(reversed),
        p_mode: SourceMode::Additive,
        ..GridSource::new_empty()
    };

    let mut config = reference_pstd_config(dt);
    config.nt = steps;
    config.nonlinearity = case.bona.is_some();

    let medium = reference_medium(grid, case, config.absorption_mode.clone())?;
    let mut solver = PSTDSolver::new(config, grid.clone(), medium.as_ref(), source)?;
    solver.run_orchestrated(steps)?;
    Ok(solver.fields.p.to_contiguous())
}
