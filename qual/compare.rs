use aequitas::systems::si::quantities::Frequency;
use eunomia::Complex64;
use kwavers_analysis::signal_processing::doppler::{
    AutocorrelationConfig, AutocorrelationEstimator, ColorFlowConfig, ColorFlowImaging, PWDConfig,
    PulsedWaveDoppler, WallFilterConfig, WallFilterType,
};
use leto::{Array1, Array3};
use std::f64::consts::TAU;
const N: usize = 128;
const RATE: f64 = 5000.;
fn main() {
    let prf = Frequency::from_base(RATE);
    let a = AutocorrelationConfig {
        prf,
        ensemble_size: N,
        ..Default::default()
    };
    let k = AutocorrelationEstimator::new(a.clone());
    let color = ColorFlowImaging::new(ColorFlowConfig {
        autocorrelation: a,
        wall_filter: WallFilterConfig {
            filter_type: WallFilterType::HighPass,
        },
        spatial_averaging: None,
    });
    let pw = PulsedWaveDoppler::new(PWDConfig {
        prf,
        fft_size: N,
        ..Default::default()
    });
    println!("case,i,j,physical,wrapped,kasai,colour,pw");
    for case in ["venturi", "fork"] {
        let file = std::fs::read_to_string(format!("{case}.csv")).unwrap();
        let cells: Vec<_> = file
            .lines()
            .skip(1)
            .filter_map(|line| {
                let v: Vec<_> = line.split(',').collect();
                (v[2] == "1").then(|| {
                    (
                        v[0],
                        v[1],
                        v[if case == "venturi" { 3 } else { 4 }]
                            .parse::<f64>()
                            .unwrap(),
                    )
                })
            })
            .collect();
        let iq = Array3::from_shape_fn([N, cells.len(), 1], |[n, r, _]| {
            let travel = cells[r].2 * n as f64 / RATE;
            let phase = TAU * 2. * travel / (1540. / 5e6);
            Complex64::new(phase.cos(), phase.sin())
        });
        let raw = k.estimate_with_power(&iq.view()).unwrap();
        let image = color.process(&iq.view()).unwrap();
        for (r, (i, j, v)) in cells.into_iter().enumerate() {
            let period = 0.000154 * RATE;
            let truth = v - period * (v / period + 0.5).floor();
            let lag = raw.velocity[[r, 0]];
            let filtered = image.velocity.at(r, 0).unwrap().into_base();
            let line = Array1::from_shape_fn([N], |[n]| iq[[n, r, 0]]);
            let s = pw.signed_spectrum(line.view()).unwrap();
            let peak = (0..N)
                .max_by(|&a, &b| s.power[a].total_cmp(&s.power[b]))
                .unwrap();
            let bin = if s.power[peak] > 1e-20 {
                s.velocity_m_s[peak]
            } else {
                f64::NAN
            };
            println!("{case},{i},{j},{v},{truth},{lag},{filtered},{bin}");
            assert!((lag - truth).abs() < 1e-10);
        }
    }
}
