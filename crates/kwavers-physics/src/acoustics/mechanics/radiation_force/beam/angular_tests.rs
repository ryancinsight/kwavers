//! Independent momentum-flux checks. No ladder identities in the oracle.
use super::super::{radiation_force, scattering_coefficients, HostMedium, SphereModel};
use super::*;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

fn oblique_plane_wave(theta: f64, phi: f64, cap: usize) -> BeamShapeCoefficients {
    let mut beam = BeamShapeCoefficients::blank(cap, 1.0);
    for n in 0..=cap {
        for m in -(n as i32)..=n as i32 {
            let a = 4.0
                * PI
                * Complex64::new(0.0, 1.0).powi(n as i32)
                * spherical_harmonic(n, m, theta, phi).conj();
            beam.set(n, m, a);
        }
    }
    beam
}

// Units chosen so k = 1, radius = ka. Report the dimensionless force.
fn efficiency(beam: &BeamShapeCoefficients, model: &SphereModel, ka: f64) -> [f64; 3] {
    let host = HostMedium::water();
    let res = radiation_force(beam, model, &host, ka, host.sound_speed).unwrap();
    let scale = 2.0 * host.density * host.sound_speed.powi(2) / (PI * ka.powi(2));
    res.force.map(|f| scale * f)
}

fn close(actual: [f64; 3], expected: [f64; 3]) {
    for (x, y) in actual.into_iter().zip(expected) {
        assert!(
            (x - y).abs() < 1e-12,
            "got {actual:?}, expected {expected:?}"
        );
    }
}

#[test]
fn plane_wave_force_rotates_with_propagation() {
    for model in [
        SphereModel::Rigid,
        SphereModel::Elastic {
            density: 7800.0,
            longitudinal_speed: 5900.0,
            shear_speed: 3200.0,
        },
    ] {
        for ka in [2.0, 0.5, 5.0] {
            let z = efficiency(&BeamShapeCoefficients::plane_wave(14, 1.0), &model, ka)[2];
            assert!(z > 0.0);
            for (theta, phi) in [(FRAC_PI_2, 0.0), (FRAC_PI_2, FRAC_PI_2), (2.1, -0.76)] {
                let beam = oblique_plane_wave(theta, phi, 14);
                close(
                    efficiency(&beam, &model, ka),
                    [
                        z * theta.sin() * phi.cos(),
                        z * theta.sin() * phi.sin(),
                        z * theta.cos(),
                    ],
                );
            }
        }
    }
}

fn quadrature(beam: &BeamShapeCoefficients, model: &SphereModel, ka: f64, cap: usize) -> [f64; 3] {
    let s = scattering_coefficients(model, &HostMedium::water(), ka, cap).unwrap();
    let (nodes, weights) = leto_ops::gauss_legendre_nodes_weights(cap + 3).unwrap();
    let count = 2 * cap + 5;
    let dphi = TAU / count as f64;
    let mut force = [0.0; 3];
    for (u, w) in nodes.into_iter().zip(weights) {
        let theta = u.acos();
        for j in 0..count {
            let phi = dphi * j as f64;
            let mut incoming = Complex64::default();
            let mut outgoing = Complex64::default();
            for (n, sn) in s.iter().enumerate() {
                let degree = n as i32;
                let shell: Complex64 = (-degree..=degree)
                    .map(|m| beam.get(n, m) * spherical_harmonic(n, m, theta, phi))
                    .sum();
                let phase = Complex64::from_polar(1.0, FRAC_PI_2 * (n + 1) as f64);
                incoming += shell * phase * 0.5;
                outgoing += shell * phase.conj() * (0.5 + *sn);
            }
            let flux = (incoming.norm_sqr() + outgoing.norm_sqr()) * w * dphi / (PI * ka * ka);
            let r = [theta.sin() * phi.cos(), theta.sin() * phi.sin(), u];
            for (f, dir) in force.iter_mut().zip(r) {
                *f -= flux * dir;
            }
        }
    }
    force
}

#[test]
fn mixed_complex_modes_and_truncation_match_angular_flux() {
    let mut beam = BeamShapeCoefficients::blank(6, 1.0);
    let mut seed = 41_u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        f64::from(seed) / f64::from(u32::MAX) - 0.5
    };
    let model = SphereModel::Fluid {
        density: 1100.0,
        sound_speed: Complex64::new(1350.0, -60.0),
    };
    for _ in 0..3 {
        for a in &mut beam.coeffs {
            *a = Complex64::new(sample(), sample());
        }
        let full = quadrature(&beam, &model, 4.0, 6);
        close(efficiency(&beam, &model, 4.0), full);
        let norm = |v: [f64; 3]| v[0].hypot(v[1]).hypot(v[2]);
        let expected = (1.0 - norm(quadrature(&beam, &model, 4.0, 4)) / norm(full)).abs();
        let res = radiation_force(&beam, &model, &HostMedium::water(), 4.0, 1500.0).unwrap();
        assert!((res.truncation_relative_change - expected).abs() < 1e-12);
    }
}

#[test]
fn displaced_vortex_restores_towards_axis_and_matches_flux() {
    // Translate the sphere by +0.35/k along x in an order-one cone of plane waves.
    let mut beam = BeamShapeCoefficients::blank(8, 1.0);
    for j in 0..32 {
        let phi = TAU * j as f64 / 32.0;
        let beta = 0.65_f64;
        let phase = phi - FRAC_PI_2 + 0.35 * beta.sin() * phi.cos();
        let weight = Complex64::from_polar(1.0 / 32.0, phase);
        let ray = oblique_plane_wave(beta, phi, 8);
        for (a, c) in beam.coeffs.iter_mut().zip(ray.coeffs) {
            *a += weight * c;
        }
    }
    let model = SphereModel::Rigid;
    let expected = quadrature(&beam, &model, 0.5, 8);
    assert!(expected[0] < -1e-5, "{expected:?}");
    close(efficiency(&beam, &model, 0.5), expected);
}
