//! Transactional, pressure/normal-velocity coupling to Electra modal arrays.
//!
//! One plane-wave port per element. A field solver supplies incoming pressure
//! and consumes outgoing pressure only after convergence. Positive velocity
//! points into the fluid. Do not add a second radiation load at the same face.

use aequitas_014::systems::si::quantities::{
    Acceleration, AcousticImpedance, Area, Force, Pressure, Time, Velocity,
};
use electra_circuit::{
    piezo::{AcousticLoadChannel, ElementAcceleration, ElementModalForce, ModalTable},
    Instant,
};

/// A borrowed field boundary. The incident slice is the field travelling toward
/// the piezo, not total pressure. All buffers have one entry per array element.
pub struct AcousticBoundary<'a> {
    table: &'a ModalTable,
    area: Area,
    impedance: AcousticImpedance,
    incident: &'a [Pressure],
    trial: &'a mut [Pressure],
    outgoing: &'a mut [Pressure],
    pending: Option<Instant>,
}

impl<'a> AcousticBoundary<'a> {
    /// Use the same mode table as the array. The aperture area is per element.
    pub fn new(
        table: &'a ModalTable,
        area: Area,
        impedance: AcousticImpedance,
        incident: &'a [Pressure],
        trial: &'a mut [Pressure],
        outgoing: &'a mut [Pressure],
    ) -> Result<Self, &'static str> {
        if incident.is_empty() || incident.len() != trial.len() || trial.len() != outgoing.len() {
            return Err("one incident, scratch and outgoing entry required per element");
        }
        if ![area.into_base(), impedance.into_base()]
            .iter()
            .all(|x| x.is_finite() && *x > 0.)
            || !incident.iter().all(|p| p.into_base().is_finite())
        {
            return Err("invalid aperture, acoustic impedance or incident pressure");
        }
        Ok(Self {
            table,
            area,
            impedance,
            incident,
            trial,
            outgoing,
            pending: None,
        })
    }
    /// Latest committed pressure. Scratch and committed views swap on acceptance.
    pub fn outgoing(&self) -> &[Pressure] {
        self.outgoing
    }

    fn evaluate(&mut self, i: usize, v: &[Velocity]) -> Pressure {
        let flux: f64 = self
            .table
            .modes()
            .iter()
            .zip(v)
            .map(|(m, u)| m.effective_area.into_base() * u.into_base())
            .sum();
        let incoming = self.incident[i].into_base();
        let outgoing = incoming + self.impedance.into_base() * (flux / self.area.into_base());
        self.trial[i] = Pressure::from_base(outgoing);
        Pressure::from_base(-(incoming + outgoing))
    }
}

impl AcousticLoadChannel for AcousticBoundary<'_> {
    fn evaluate_loads(
        &mut self,
        time: Instant,
        _dt: Time,
        states: &[ElementAcceleration],
        loads: &mut [ElementModalForce],
    ) {
        self.pending = None;
        let n = self.table.mode_count();
        if states.len() != self.incident.len()
            || loads.len() != states.len()
            || states
                .iter()
                .enumerate()
                .any(|(i, s)| s.element != i || s.modal_velocities.len() != n)
            || loads.iter().enumerate().any(|(i, l)| {
                l.element != i || l.modal_pressures.len() != n || l.modal_forces.len() != n
            })
        {
            for load in loads {
                load.modal_pressures.fill(Pressure::from_base(f64::NAN));
                load.modal_forces.fill(Force::default());
            }
            return;
        }
        for (i, (s, l)) in states.iter().zip(loads).enumerate() {
            l.modal_forces.fill(Force::default());
            l.modal_pressures
                .fill(self.evaluate(i, &s.modal_velocities));
        }
        self.pending = Some(time);
    }

    fn evaluate_loads_contiguous(
        &mut self,
        time: Instant,
        _dt: Time,
        elements: usize,
        modes: usize,
        velocities: &[Velocity],
        _accelerations: &[Acceleration],
        pressures: &mut [Pressure],
        forces: &mut [Force],
    ) {
        self.pending = None;
        forces.fill(Force::default());
        if elements != self.incident.len()
            || modes != self.table.mode_count()
            || modes == 0
            || elements.checked_mul(modes) != Some(velocities.len())
            || pressures.len() != velocities.len()
            || forces.len() != velocities.len()
        {
            // Electra rejects non-finite trial loads and rolls the step back.
            pressures.fill(Pressure::from_base(f64::NAN));
            return;
        }
        for (i, (v, p)) in velocities
            .chunks_exact(modes)
            .zip(pressures.chunks_exact_mut(modes))
            .enumerate()
        {
            p.fill(self.evaluate(i, v));
        }
        self.pending = Some(time);
    }

    fn commit_step(&mut self, time: Instant, _dt: Time) {
        if self.pending.take() == Some(time) && self.trial.iter().all(|p| p.into_base().is_finite())
        {
            std::mem::swap(&mut self.outgoing, &mut self.trial);
        }
    }

    fn rollback_step(&mut self) {
        self.pending = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas_014::systems::si::quantities::{
        AngularFrequency, Capacitance, Dimensionless, ElectricPotential, Mass,
    };
    use electra_ac::piezo::ForceFactor;
    use electra_circuit::piezo::{CouplingConfig, ElementDrive, ModalModeEntry, ModalPiezoArray};
    fn table(f: f64) -> ModalTable {
        ModalTable::new(
            Capacitance::from_base(35e-12),
            vec![ModalModeEntry {
                mode_shape_id: "disk".into(),
                angular_frequency: AngularFrequency::from_base(std::f64::consts::TAU * f),
                damping_ratio: Dimensionless::from_base(0.05),
                modal_mass: Mass::from_base(1.2e-9),
                force_factor: ForceFactor::from_base(1.5e-4),
                effective_area: Area::from_base(2e-8),
            }],
        )
        .unwrap()
    }

    #[test]
    fn passive_port_and_rollback() {
        let table = table(1e6);
        let dt = Time::from_base(1e-9);
        let t = Instant::new(dt).unwrap();
        let mut tx = [Pressure::default()];
        let mut scratch = tx;
        let rx = [Pressure::from_base(2.)];
        let mut boundary = AcousticBoundary::new(
            &table,
            Area::from_base(2e-8),
            AcousticImpedance::from_base(1.5e6),
            &rx,
            &mut scratch,
            &mut tx,
        )
        .unwrap();
        let mut p = [Pressure::default()];
        boundary.evaluate_loads_contiguous(
            t,
            dt,
            1,
            1,
            &[Velocity::from_base(1e-3)],
            &[Acceleration::default()],
            &mut p,
            &mut [Force::default()],
        );
        assert!((p[0].into_base() + 1504.).abs() < 1e-9);
        boundary.rollback_step();
        boundary.commit_step(t, dt);
        assert_eq!(tx[0].into_base(), 0.);
    }

    #[test]
    fn commit_swaps_views_for_large_apertures() {
        let t = table(1e6);
        let dt = Time::from_base(1e-9);
        let instant = Instant::new(dt).unwrap();
        for n in [32, 1024] {
            let mut output = vec![Pressure::default(); n];
            let mut scratch = output.clone();
            let input = output.clone();
            let candidate = scratch.as_ptr();
            let mut boundary = AcousticBoundary::new(
                &t,
                Area::from_base(2e-8),
                AcousticImpedance::from_base(1.5e6),
                &input,
                &mut scratch,
                &mut output,
            )
            .unwrap();
            let mut loads = input.clone();
            boundary.evaluate_loads_contiguous(
                instant,
                dt,
                n,
                1,
                &vec![Velocity::from_base(1e-3); n],
                &vec![Acceleration::default(); n],
                &mut loads,
                &mut vec![Force::default(); n],
            );
            boundary.commit_step(instant, dt);
            assert_eq!(boundary.outgoing().as_ptr(), candidate);
            assert!(boundary
                .outgoing()
                .iter()
                .zip(loads)
                .all(|(out, p)| (out.into_base() - 1500.).abs() < 1e-9
                    && -p.into_base() == out.into_base()));
        }
    }

    #[test]
    fn reflected_wave_changes_terminal_current_only_after_return() {
        for f in [220e3, 1e6, 2e6, 4e6] {
            let table = table(f).into_shared();
            let mut array = ModalPiezoArray::new(
                table.clone(),
                vec![ElementDrive::Constant(ElectricPotential::from_base(1.))],
            )
            .unwrap()
            .with_coupling(CouplingConfig {
                max_subiterations: 40,
                ..Default::default()
            })
            .unwrap();
            let mut control = array.clone();
            let mut ws = array.workspace();
            let mut reference = control.workspace();
            let dt = Time::from_base(1. / (128. * f));
            let mut delay = [Pressure::default(); 32];
            let mut scratch = [Pressure::default()];
            let mut tx = scratch;
            let mut changed = false;
            for step in 0..96 {
                let slot = step % delay.len();
                let rx = [delay[slot]];
                let mut channel = AcousticBoundary::new(
                    &table,
                    Area::from_base(2e-8),
                    AcousticImpedance::from_base(1.5e6),
                    &rx,
                    &mut scratch,
                    &mut tx,
                )
                .unwrap();
                array.step_into(dt, &mut channel, &mut ws).unwrap();
                delay[slot] = Pressure::from_base(channel.outgoing()[0].into_base() * 0.5);
                let zero = [Pressure::default()];
                let mut baseline = AcousticBoundary::new(
                    &table,
                    Area::from_base(2e-8),
                    AcousticImpedance::from_base(1.5e6),
                    &zero,
                    &mut scratch,
                    &mut tx,
                )
                .unwrap();
                control
                    .step_into(dt, &mut baseline, &mut reference)
                    .unwrap();
                let delta =
                    (ws.total_current().into_base() - reference.total_current().into_base()).abs();
                assert!(delta.is_finite());
                if step < 32 {
                    assert_eq!(delta, 0.)
                } else {
                    changed |= delta > 1e-12;
                }
            }
            assert!(changed);
        }
    }
}
