//! Velocity time series at sensor positions.
//!
//! Component-only accessors return the staggered series when requested,
//! falling back to the collocated series for collocated-only specifications.
//! Use [`SensorRecorder::recorded_velocity_view`] to select a specific grid.

use super::super::SensorRecorder;
use crate::recorder::fields::SensorRecordField;
use leto::{Array2, ArrayView2};

impl SensorRecorder {
    /// Borrow the populated prefix of the exact velocity channel requested.
    /// Returns None for an unrequested channel or a non-velocity field.
    #[must_use]
    pub fn recorded_velocity_view(&self, field: SensorRecordField) -> Option<ArrayView2<'_, f64>> {
        use SensorRecordField as F;
        let data = match field {
            F::VelocityX => &self.ux_data,
            F::VelocityY => &self.uy_data,
            F::VelocityZ => &self.uz_data,
            F::VelocityNonStaggeredX => &self.collocated[0],
            F::VelocityNonStaggeredY => &self.collocated[1],
            F::VelocityNonStaggeredZ => &self.collocated[2],
            _ => return None,
        }
        .as_ref()?;
        self.prefix(data)
    }

    fn prefix<'a>(&self, data: &'a Array2<f64>) -> Option<ArrayView2<'a, f64>> {
        data.slice(&[(0, data.shape()[0], 1), (0, self.next_step, 1)])
            .ok()
    }

    fn ux_series(&self) -> Option<&Array2<f64>> {
        self.ux_data.as_ref().or(self.collocated[0].as_ref())
    }

    /// Full ux buffer, preferring staggered samples when both grids are recorded.
    #[must_use]
    pub fn extract_ux_data(&self) -> Option<Array2<f64>> {
        self.ux_series().cloned()
    }

    /// Borrow the full ux buffer, preferring staggered samples when available.
    #[must_use]
    pub fn ux_data_view(&self) -> Option<ArrayView2<'_, f64>> {
        Some(self.ux_series()?.view())
    }

    /// Borrow the populated ux prefix, preferring staggered samples when available.
    #[must_use]
    pub fn recorded_ux_view(&self) -> Option<ArrayView2<'_, f64>> {
        self.prefix(self.ux_series()?)
    }

    fn uy_series(&self) -> Option<&Array2<f64>> {
        self.uy_data.as_ref().or(self.collocated[1].as_ref())
    }

    /// Full uy buffer, preferring staggered samples when both grids are recorded.
    #[must_use]
    pub fn extract_uy_data(&self) -> Option<Array2<f64>> {
        self.uy_series().cloned()
    }

    /// Borrow the full uy buffer, preferring staggered samples when available.
    #[must_use]
    pub fn uy_data_view(&self) -> Option<ArrayView2<'_, f64>> {
        Some(self.uy_series()?.view())
    }

    /// Borrow the populated uy prefix, preferring staggered samples when available.
    #[must_use]
    pub fn recorded_uy_view(&self) -> Option<ArrayView2<'_, f64>> {
        self.prefix(self.uy_series()?)
    }

    fn uz_series(&self) -> Option<&Array2<f64>> {
        self.uz_data.as_ref().or(self.collocated[2].as_ref())
    }

    /// Full uz buffer, preferring staggered samples when both grids are recorded.
    #[must_use]
    pub fn extract_uz_data(&self) -> Option<Array2<f64>> {
        self.uz_series().cloned()
    }

    /// Borrow the full uz buffer, preferring staggered samples when available.
    #[must_use]
    pub fn uz_data_view(&self) -> Option<ArrayView2<'_, f64>> {
        Some(self.uz_series()?.view())
    }

    /// Borrow the populated uz prefix, preferring staggered samples when available.
    #[must_use]
    pub fn recorded_uz_view(&self) -> Option<ArrayView2<'_, f64>> {
        self.prefix(self.uz_series()?)
    }
}

impl SensorRecorder {
    /// Clone spatially collocated ux without altering the staggered output.
    #[must_use]
    pub fn extract_ux_non_staggered_data(&self) -> Option<Array2<f64>> {
        self.collocated[0].clone()
    }

    /// Borrow the populated collocated ux trace without cloning.
    #[must_use]
    pub fn recorded_ux_non_staggered_view(&self) -> Option<ArrayView2<'_, f64>> {
        let data = self.collocated[0].as_ref()?;
        data.slice(&[(0, data.shape()[0], 1), (0, self.next_step, 1)])
            .ok()
    }

    /// Clone spatially collocated uy without altering the staggered output.
    #[must_use]
    pub fn extract_uy_non_staggered_data(&self) -> Option<Array2<f64>> {
        self.collocated[1].clone()
    }

    /// Borrow the populated collocated uy trace without cloning.
    #[must_use]
    pub fn recorded_uy_non_staggered_view(&self) -> Option<ArrayView2<'_, f64>> {
        let data = self.collocated[1].as_ref()?;
        data.slice(&[(0, data.shape()[0], 1), (0, self.next_step, 1)])
            .ok()
    }

    /// Clone spatially collocated uz without altering the staggered output.
    #[must_use]
    pub fn extract_uz_non_staggered_data(&self) -> Option<Array2<f64>> {
        self.collocated[2].clone()
    }

    /// Borrow the populated collocated uz trace without cloning.
    #[must_use]
    pub fn recorded_uz_non_staggered_view(&self) -> Option<ArrayView2<'_, f64>> {
        let data = self.collocated[2].as_ref()?;
        data.slice(&[(0, data.shape()[0], 1), (0, self.next_step, 1)])
            .ok()
    }
}
