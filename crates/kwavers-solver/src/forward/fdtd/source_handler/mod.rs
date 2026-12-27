use kwavers_core::error::{KwaversError, KwaversResult, ValidationError};
use kwavers_grid::Grid;
use kwavers_source::{collect_grid_source_points, GridSource, SourceMode};

mod inject;
mod registration;
mod scaling;

#[derive(Debug)]
pub struct SourceHandler {
    pub(super) source: GridSource,
    pub(super) p_indices: Vec<(usize, usize, usize, f64)>,
    pub(super) u_indices: Vec<(usize, usize, usize, f64)>,
    pub(super) p_scale_rho: Vec<f64>,
    pub(super) p_scale_p: Vec<f64>,
    /// Per-source-point additive velocity source scale factor `2·c₀·Δt/Δα`
    /// for axis α ∈ {x, y, z} (Cox et al. IEEE IUS 2018; k-wave-python
    /// `kspace_solver.py:533`). Applied multiplicatively in
    /// [`Self::inject_force_source`] for `Additive` and
    /// `AdditiveNoCorrection` modes; ignored for `Dirichlet`. Empty when
    /// no velocity source is registered or [`Self::prepare_velocity_source_scaling`]
    /// has not yet been called.
    pub(super) u_scale_x: Vec<f64>,
    pub(super) u_scale_y: Vec<f64>,
    pub(super) u_scale_z: Vec<f64>,
    /// Per-axis activity flags `[ux, uy, uz]`. In `Dirichlet` mode only active
    /// components overwrite the velocity field; inactive components evolve
    /// freely, matching k-Wave's `ux_source_flag`/`uy_source_flag`/`uz_source_flag`
    /// semantics.
    pub(super) u_active_components: [bool; 3],
    pub(super) velocity_scale_dt: Option<f64>,
}

/// Infer which velocity axes carry a nonzero signal sample.
fn active_velocity_components(signal: &leto::Array3<f64>) -> [bool; 3] {
    let [_, n_sources, nt] = signal.shape();
    let mut active = [false; 3];
    for (axis, flag) in active.iter_mut().enumerate() {
        'search: for row in 0..n_sources {
            for t in 0..nt {
                if signal[[axis, row, t]] != 0.0 {
                    *flag = true;
                    break 'search;
                }
            }
        }
    }
    active
}

impl SourceHandler {
    /// New.
    /// # Errors
    /// - Returns [`crate::KwaversError::Validation`] if the precondition for a Validation-class constraint is violated.
    /// - Propagates any [`crate::KwaversError`] returned by called functions.
    ///
    pub fn new(source: GridSource, grid: &Grid) -> KwaversResult<Self> {
        let shape = [grid.nx, grid.ny, grid.nz];

        if source.p_signal.is_some() && source.p_mask.is_none() {
            return Err(KwaversError::Validation(
                ValidationError::ConstraintViolation {
                    message: "Pressure source signal provided without pressure source mask"
                        .to_owned(),
                },
            ));
        }

        if let Some(tone) = &source.u_tone {
            if tone.shape() != shape || source.u_mask.is_some() || source.u_signal.is_some() {
                return Err(KwaversError::InvalidInput(
                    "velocity tone must match the grid and cannot be combined with a dense velocity source"
                        .to_owned(),
                ));
            }
        }

        if source.u_signal.is_some() && source.u_mask.is_none() {
            return Err(KwaversError::Validation(
                ValidationError::ConstraintViolation {
                    message: "Velocity source signal provided without velocity source mask"
                        .to_owned(),
                },
            ));
        }

        let mut p_indices = Vec::new();
        if let Some(mask) = &source.p_mask {
            if mask.shape() != shape {
                return Err(KwaversError::Validation(
                    ValidationError::ConstraintViolation {
                        message: format!(
                            "Pressure source mask shape mismatch: expected {:?}, got {:?}",
                            shape,
                            mask.shape()
                        ),
                    },
                ));
            }
            p_indices = collect_grid_source_points(mask);
        }

        let mut u_indices = Vec::new();
        if let Some(mask) = &source.u_mask {
            if mask.shape() != shape {
                return Err(KwaversError::Validation(
                    ValidationError::ConstraintViolation {
                        message: format!(
                            "Velocity source mask shape mismatch: expected {:?}, got {:?}",
                            shape,
                            mask.shape()
                        ),
                    },
                ));
            }
            // Use the same Fortran (k-Wave) active-point order as pressure.
            // leto indexed_iter is row-major (k fastest); multi-row u_signal
            // rows follow the Fortran order, so enumerate explicitly here.
            u_indices = collect_grid_source_points(mask);
        }

        if source.p_mask.is_some() {
            let signal = source.p_signal.as_ref().ok_or_else(|| {
                KwaversError::Validation(ValidationError::ConstraintViolation {
                    message: "Pressure source mask provided without pressure source signal"
                        .to_owned(),
                })
            })?;

            if p_indices.is_empty() {
                return Err(KwaversError::Validation(
                    ValidationError::ConstraintViolation {
                        message: "Pressure source mask contains no active source points".to_owned(),
                    },
                ));
            }

            let num_sources_signal = signal.shape()[0];
            if num_sources_signal != 1 && num_sources_signal != (p_indices.len()) {
                return Err(KwaversError::Validation(
                    ValidationError::ConstraintViolation {
                        message: format!(
                            "Pressure source signal shape mismatch: expected [1|{}, time], got [{}, time]",
                            (p_indices.len()),
                            num_sources_signal
                        ),
                    },
                ));
            }
        }

        if source.u_mask.is_some() {
            let signal = source.u_signal.as_ref().ok_or_else(|| {
                KwaversError::Validation(ValidationError::ConstraintViolation {
                    message: "Velocity source mask provided without velocity source signal"
                        .to_owned(),
                })
            })?;

            if u_indices.is_empty() {
                return Err(KwaversError::Validation(
                    ValidationError::ConstraintViolation {
                        message: "Velocity source mask contains no active source points".to_owned(),
                    },
                ));
            }

            if signal.shape()[0] != 3 {
                return Err(KwaversError::Validation(
                    ValidationError::ConstraintViolation {
                        message: format!(
                            "Velocity source signal shape mismatch: expected [3, sources, time], got [{}, sources, time]",
                            signal.shape()[0]
                        ),
                    },
                ));
            }

            let num_sources_signal = signal.shape()[1];
            if num_sources_signal != 1 && num_sources_signal != (u_indices.len()) {
                return Err(KwaversError::Validation(
                    ValidationError::ConstraintViolation {
                        message: format!(
                            "Velocity source signal shape mismatch: expected [3, 1|{}, time], got [3, {}, time]",
                            (u_indices.len()),
                            num_sources_signal
                        ),
                    },
                ));
            }
        }

        if let Some(tone) = &source.u_tone {
            u_indices = tone.points().collect();
        }

        let u_active_components = source
            .u_active_components
            .or_else(|| source.u_signal.as_ref().map(active_velocity_components))
            .unwrap_or([true; 3]);

        Ok(Self {
            source,
            p_indices,
            u_indices,
            p_scale_rho: Vec::new(),
            p_scale_p: Vec::new(),
            u_scale_x: Vec::new(),
            u_scale_y: Vec::new(),
            u_scale_z: Vec::new(),
            u_active_components,
            velocity_scale_dt: None,
        })
    }

    #[must_use]
    pub fn has_initial_pressure(&self) -> bool {
        self.source.p0.is_some()
    }

    #[must_use]
    pub fn has_initial_velocity(&self) -> bool {
        self.source.u0.is_some()
    }

    #[must_use]
    pub fn initial_pressure_rate(&self) -> Option<&kwavers_source::InitialPressureRate> {
        self.source.dp0dt.as_ref()
    }

    #[must_use]
    pub fn has_pressure_source(&self) -> bool {
        self.source.p_signal.is_some() && !self.p_indices.is_empty()
    }

    #[must_use]
    pub(crate) fn has_pressure_source_at(&self, time_index: usize) -> bool {
        self.source
            .p_signal
            .as_ref()
            .is_some_and(|signal| !self.p_indices.is_empty() && time_index < signal.shape()[1])
    }

    #[must_use]
    pub fn has_velocity_source(&self) -> bool {
        (self.source.u_signal.is_some() || self.source.u_tone.is_some())
            && !self.u_indices.is_empty()
    }

    pub(crate) fn validate_tone_step(&self, dt: f64, step: usize) -> KwaversResult<()> {
        if let Some(tone) = &self.source.u_tone {
            if self.velocity_scale_dt != Some(dt) {
                return Err(KwaversError::InvalidInput(
                    "velocity tone cannot change timestep after source preparation".to_owned(),
                ));
            }
            tone.validate_clock(
                aequitas::systems::si::quantities::Time::from_base(dt),
                step.saturating_add(1),
            )?;
        }
        Ok(())
    }

    #[must_use]
    pub fn pressure_mode(&self) -> SourceMode {
        self.source.p_mode
    }

    #[must_use]
    pub fn velocity_mode(&self) -> SourceMode {
        self.source.u_mode
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use leto::Array3;

    #[test]
    fn velocity_source_rows_follow_fortran_mask_order() {
        let grid = Grid::new(3, 2, 2, 1e-3, 1e-3, 1e-3).unwrap();
        let shape = [grid.nx, grid.ny, grid.nz];
        // Active points in x-fastest order, with gaps and unequal mask weights.
        let sources = [([2, 0, 0], 2.0), ([0, 1, 0], 3.0), ([0, 0, 1], 4.0)];
        let mut mask = Array3::zeros(shape);
        for (point, weight) in sources {
            mask[point] = weight;
        }

        // Each axis, source row, and time sample has a distinct signal.
        let sample = |axis, row, time| (100 * axis + 10 * row + time + 1) as f64;
        let signal = Array3::from_shape_fn([3, sources.len(), 2], |[axis, row, time]| {
            sample(axis, row, time)
        });
        let handler = SourceHandler::new(
            GridSource {
                u_mask: Some(mask),
                u_signal: Some(signal),
                u_mode: SourceMode::Dirichlet,
                ..GridSource::default()
            },
            &grid,
        )
        .unwrap();

        for time in 0..2 {
            let mut ux = Array3::zeros(shape);
            let mut uy = Array3::zeros(shape);
            let mut uz = Array3::zeros(shape);
            handler
                .inject_force_source(time, 0.0, &mut ux, &mut uy, &mut uz)
                .unwrap();

            for (axis, field) in [ux, uy, uz].into_iter().enumerate() {
                let mut expected = Array3::zeros(shape);
                for (row, (point, weight)) in sources.into_iter().enumerate() {
                    expected[point] = weight * sample(axis, row, time);
                }
                assert_eq!(field, expected, "axis {axis}, time {time}");
            }
        }
    }

    #[test]
    fn dirichlet_velocity_source_leaves_inactive_components_untouched() {
        let grid = Grid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).unwrap();
        let shape = [grid.nx, grid.ny, grid.nz];
        let pt = [1, 2, 2];
        let mut mask = Array3::zeros(shape);
        mask[pt] = 1.0;

        // Only ux is driven; uy and uz are zero (absent in k-Wave).
        let mut signal = Array3::zeros([3, 1, 2]);
        signal[[0, 0, 0]] = 2.5;
        signal[[0, 0, 1]] = -1.25;

        let handler = SourceHandler::new(
            GridSource {
                u_mask: Some(mask),
                u_signal: Some(signal),
                u_mode: SourceMode::Dirichlet,
                ..GridSource::default()
            },
            &grid,
        )
        .unwrap();

        let mut ux = Array3::from_elem(shape, 9.0);
        let mut uy = Array3::from_elem(shape, 3.0);
        let mut uz = Array3::from_elem(shape, -4.0);

        handler
            .inject_force_source(0, 0.0, &mut ux, &mut uy, &mut uz)
            .unwrap();
        assert_eq!(ux[pt], 2.5, "active ux must be overwritten");
        assert_eq!(uy[pt], 3.0, "inactive uy must evolve freely");
        assert_eq!(uz[pt], -4.0, "inactive uz must evolve freely");

        handler
            .inject_force_source(1, 0.0, &mut ux, &mut uy, &mut uz)
            .unwrap();
        assert_eq!(ux[pt], -1.25);
        assert_eq!(uy[pt], 3.0);
        assert_eq!(uz[pt], -4.0);
    }

    #[test]
    fn dirichlet_velocity_source_enforces_explicit_zero_component_and_leaves_absent_untouched() {
        let grid = Grid::new(4, 4, 4, 1e-3, 1e-3, 1e-3).unwrap();
        let shape = [grid.nx, grid.ny, grid.nz];
        let pt = [1, 2, 2];
        let mut mask = Array3::zeros(shape);
        mask[pt] = 1.0;

        // ux is driven, uy is explicitly provided as all zeros (rigid wall),
        // and uz is absent.
        let mut signal = Array3::zeros([3, 1, 2]);
        signal[[0, 0, 0]] = 2.5;
        signal[[0, 0, 1]] = -1.25;

        let handler = SourceHandler::new(
            GridSource {
                u_mask: Some(mask),
                u_signal: Some(signal),
                u_mode: SourceMode::Dirichlet,
                u_active_components: Some([true, true, false]),
                ..GridSource::default()
            },
            &grid,
        )
        .unwrap();

        let mut ux = Array3::from_elem(shape, 9.0);
        let mut uy = Array3::from_elem(shape, 3.0);
        let mut uz = Array3::from_elem(shape, -4.0);

        handler
            .inject_force_source(0, 0.0, &mut ux, &mut uy, &mut uz)
            .unwrap();
        assert_eq!(ux[pt], 2.5, "active ux must be overwritten");
        assert_eq!(
            uy[pt], 0.0,
            "explicit all-zero Dirichlet uy must be enforced to 0.0"
        );
        assert_eq!(uz[pt], -4.0, "absent uz must evolve freely");
    }
}
