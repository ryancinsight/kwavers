//! Coupling between the catalog pulser estimate and the Electra matching controller.

use super::PulserOp;
use aequitas_014::systems::si::quantities::{Power, Time};
use electra_ac::matching::{
    control::{Action, Controller, Corner},
    MatchError,
};

impl PulserOp {
    /// Advance a simulated matching controller only when the pulser can settle
    /// and stay within its per-channel device power budget. Each observed
    /// frequency is checked as well as the nominal operating point.
    ///
    /// Supply measured RMS drive and load impedance in each corner. The
    /// capacitive switching estimate and the sinusoidal matching model are
    /// independent constraints. They must not be added as two load powers.
    /// The caller still checks the part rating, switch feedback and receive
    /// recovery before using a simulated drive decision.
    ///
    /// # Errors
    /// Propagates invalid clock and observation errors from Electra. Invalid
    /// pulser estimates and power budgets inhibit drive and consume the tick.
    pub fn update_matching<T, B, const N: usize, const S: usize>(
        &self,
        controller: &mut Controller<'_, T, B, N, S>,
        now: Time,
        observation: Option<(Time, &[Corner])>,
        device_budget: Power,
    ) -> Result<Action, MatchError> {
        let feasible = |op: Self| {
            op.electrical_dissipation()
                .is_ok_and(|d| d.edges_settle() && d.device_total <= device_budget)
        };
        let eligible = observation.filter(|(_, corners)| {
            device_budget.into_base().is_finite()
                && device_budget.into_base() > 0.0
                && self.duty > 0.0
                && self.v_pp > 0.0
                && feasible(*self)
                && corners.iter().all(|corner| {
                    feasible(Self {
                        drive_hz: corner.frequency.into_base(),
                        ..*self
                    })
                })
        });
        controller.update(now, eligible)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::electrical::quantities::{
        Capacitance, Dimensionless, ElectricCurrent, ElectricPotential, ElectricalImpedance,
        Frequency,
    };
    use crate::{find_pulser, SwitchingScheme};
    use electra_ac::{
        matching::{
            control::{Limits, Policy},
            AdaptiveBank, LowPass, MatchElement, MatchingNetwork, SeriesInductor,
        },
        piezo::BvdLoad,
        Complex64, PortImpedance,
    };

    #[test]
    fn catalog_pulser_and_bvd_feedback_require_fresh_measurements_and_device_headroom() {
        let part = find_pulser("STHVUP32").unwrap();
        let mode = part.drive_mode(SwitchingScheme::ReturnToZero).unwrap();
        let point = part.operating_point(mode, 1e6, 0.1, 50e-12, 20., 56.);
        let frequency = Frequency::from_base(1e6);
        let piezo = BvdLoad::from_resonances(
            Capacitance::from_base(point.c_load_f),
            frequency,
            Frequency::from_base(1.1e6),
            ElectricalImpedance::from_base(50.),
        )
        .unwrap();
        let PortImpedance::Finite(load) = piezo.at(frequency).unwrap() else {
            panic!("open BVD")
        };
        let mut corners = [Corner {
            frequency,
            source: ElectricalImpedance::from_base(Complex64::new(50., 0.)),
            load,
            source_rms: ElectricPotential::from_base(5.),
        }];
        let bank = AdaptiveBank::new([MatchingNetwork::<SeriesInductor, LowPass, 1>::new([
            MatchElement::Through,
        ])])
        .unwrap();
        let limits = Limits {
            reflection: Dimensionless::from_base(0.1),
            input_current: ElectricCurrent::from_base(0.1),
            load_voltage: ElectricPotential::from_base(10.),
            network_loss: Power::from_base(0.01),
            delivered_floor: Power::from_base(0.1),
        };
        let policy = Policy {
            dwell: Time::from_base(5e-6),
            blanking: Time::from_base(1e-6),
            max_age: Time::from_base(5e-6),
            hysteresis: Power::from_base(0.001),
        };
        let mut control = Controller::new(&bank, limits, policy).unwrap();
        let t = |us: f64| Time::from_base(us * 1e-6);
        let watts = Power::from_base(1.);
        assert_eq!(
            point.update_matching(&mut control, t(0.), Some((t(0.), &corners)), watts),
            Ok(Action::Switch(0))
        );
        assert_eq!(
            point.update_matching(&mut control, t(0.5), Some((t(0.5), &corners)), watts),
            Ok(Action::Inhibit)
        );
        assert!(matches!(
            point.update_matching(&mut control, t(2.), Some((t(2.), &corners)), watts),
            Ok(Action::Drive(_))
        ));
        assert_eq!(
            point.update_matching(
                &mut control,
                t(3.),
                Some((t(3.), &corners)),
                Power::from_base(1e-12)
            ),
            Ok(Action::Inhibit)
        );
        assert_eq!(
            point.update_matching(&mut control, t(9.), Some((t(2.), &corners)), watts),
            Ok(Action::Inhibit)
        );
        corners[0].frequency = Frequency::from_base(1e9);
        assert_eq!(
            point.update_matching(&mut control, t(10.), Some((t(10.), &corners)), watts),
            Ok(Action::Inhibit)
        );
    }
}
