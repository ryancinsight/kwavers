use kwavers_receiver::recorder::fields::{SensorRecordField, SensorRecordSpec};

use super::super::super::Simulation;

impl Simulation {
    /// Map k-Wave-style `sensor.record` strings to a [`SensorRecordSpec`].
    pub(crate) fn record_modes_to_spec(modes: &[String]) -> SensorRecordSpec {
        let mut fields = vec![SensorRecordField::Pressure];
        for s in modes {
            match s.as_str() {
                "p" => {}
                "p_max" => fields.push(SensorRecordField::PressureMax),
                "p_min" => fields.push(SensorRecordField::PressureMin),
                "p_rms" => fields.push(SensorRecordField::PressureRms),
                "p_final" => fields.push(SensorRecordField::PressureFinal),
                "all" => {
                    fields.push(SensorRecordField::PressureMax);
                    fields.push(SensorRecordField::PressureMin);
                    fields.push(SensorRecordField::PressureRms);
                    fields.push(SensorRecordField::PressureFinal);
                }
                "ux" => fields.push(SensorRecordField::VelocityX),
                "uy" => fields.push(SensorRecordField::VelocityY),
                "uz" => fields.push(SensorRecordField::VelocityZ),
                "ux_max" => fields.push(SensorRecordField::VelocityMaxX),
                "uy_max" => fields.push(SensorRecordField::VelocityMaxY),
                "uz_max" => fields.push(SensorRecordField::VelocityMaxZ),
                "ux_min" => fields.push(SensorRecordField::VelocityMinX),
                "uy_min" => fields.push(SensorRecordField::VelocityMinY),
                "uz_min" => fields.push(SensorRecordField::VelocityMinZ),
                "ux_rms" => fields.push(SensorRecordField::VelocityRmsX),
                "uy_rms" => fields.push(SensorRecordField::VelocityRmsY),
                "uz_rms" => fields.push(SensorRecordField::VelocityRmsZ),
                "ux_non_staggered" => fields.push(SensorRecordField::VelocityNonStaggeredX),
                "uy_non_staggered" => fields.push(SensorRecordField::VelocityNonStaggeredY),
                "uz_non_staggered" => fields.push(SensorRecordField::VelocityNonStaggeredZ),
                "Ix" => fields.push(SensorRecordField::IntensityX),
                "Iy" => fields.push(SensorRecordField::IntensityY),
                "Iz" => fields.push(SensorRecordField::IntensityZ),
                "I_avg_x" => fields.push(SensorRecordField::IntensityAvgX),
                "I_avg_y" => fields.push(SensorRecordField::IntensityAvgY),
                "I_avg_z" => fields.push(SensorRecordField::IntensityAvgZ),
                _ => {}
            }
        }
        SensorRecordSpec::from_fields(&fields)
    }

    /// Trim the recorder buffer to `Nt` columns aligned with k-Wave's time-axis convention.
    pub(crate) fn trim_initial_recorder_sample(
        recorded_data: leto::Array2<f64>,
        time_steps: usize,
        record_start_index: usize,
    ) -> leto::Array2<f64> {
        let start = record_start_index.max(1).min(time_steps);
        let skip = start.saturating_sub(1);
        let nrows = recorded_data.shape()[0];
        let ncols = recorded_data.shape()[1];
        let end = if ncols > time_steps {
            time_steps
        } else {
            ncols
        };
        recorded_data
            .slice(&[(0, nrows, 1), (skip, end, 1)])
            .expect("recorder trim slice bounds")
            .to_contiguous()
    }

    /// Borrowed-view variant of [`trim_initial_recorder_sample`].
    pub(crate) fn trim_initial_recorder_view(
        recorded_data: leto::ArrayView2<'_, f64>,
        time_steps: usize,
        record_start_index: usize,
    ) -> leto::Array2<f64> {
        let start = record_start_index.max(1).min(time_steps);
        let skip = start.saturating_sub(1);
        let nrows = recorded_data.shape()[0];
        let ncols = recorded_data.shape()[1];
        let end = if ncols > time_steps {
            time_steps
        } else {
            ncols
        };
        recorded_data
            .slice(&[(0, nrows, 1), (skip, end, 1)])
            .expect("recorder trim slice bounds")
            .to_contiguous()
    }

    /// Return the default uniform width and admissible CPML thickness.
    pub(crate) fn cpml_thickness_limits(nx: usize, ny: usize, nz: usize) -> (usize, usize) {
        kwavers_boundary::cpml::CPMLConfig::thickness_limits([nx, ny, nz])
    }
}
