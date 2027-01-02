// Independent Theia clocks and the synchronous Kwavers manager share the SI ABI.
use kwavers_transducer::flexible::calibration::{
    CalibrationManager, Instant, Length, Position, Time, calibration_epoch,
};
use theia_features::tracking::KalmanFilter3D;
use tyche_core::uncertainty::kalman::si::{
    AccelerationVariance, Area, Config, Motion, Velocity, VelocityVariance,
};
fn main() {
    let config = Config::try_new(
        AccelerationVariance::from_base(0.01),
        Area::from_base(1.0),
        VelocityVariance::from_base(1.0),
    )
    .expect("config");
    let mut camera = [KalmanFilter3D::try_new(
        Motion {
            position: [Position::from_base(0.0); 3],
            velocity: [Velocity::from_base(0.0); 3],
        },
        config,
        calibration_epoch(),
    )
    .expect("feature"); 4];
    let mut manager = CalibrationManager::new();
    let mut output = [[Position::from_base(0.0); 3]; 4];
    let mut time = 0.0;
    for i in 0..2048 {
        time += [0.001, 0.01, 0.02, 0.125][i % 4];
        let t = Instant::new(Time::from_base(time)).expect("clock");
        let sigma = Length::from_base([1e-6, 1e-4, 0.005, 0.1, 0.35][i % 5]);
        let z = std::array::from_fn::<_, 4, _>(|k| {
            std::array::from_fn(|j| Position::from_base((time * (1 + j + 3 * k) as f64).sin()))
        });
        manager
            .process_external_tracking_into(&z, sigma, t, &mut output)
            .expect("manager");
        for k in 0..4 {
            let track = camera[k].update(z[k], sigma, t).expect("feature");
            assert_eq!(
                track.position.map(|x| x.into_base().to_bits()),
                output[k].map(|x| x.into_base().to_bits())
            );
            assert_eq!(
                camera[k].timestamp(),
                manager.data().geometry_history[i].timestamp
            );
        }
    }
    assert_eq!(manager.data().geometry_history.len(), 2048);
    println!(
        "PASS: 2048 frames, 8192 camera updates, 24576 bitwise position checks, 8192 instant checks"
    );
}
