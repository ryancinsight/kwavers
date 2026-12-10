//! Ye et al. (2016) threshold validation for the sonophore slice.
//!
//! For each Ye carrier frequency, find the excitation threshold of the
//! viscosity-augmented NICE slice (Table SI parameters, mu_L = 0.27 Pa s
//! in the surrounding-medium slot) under the Ye protocol (80 ms CW pulse)
//! at the three population success-rate levels (25/30/35%), where the
//! level -> AP-count mapping is Plaksin's Eq. A1 logistic. Also runs the
//! sensitivity rows: the mu_L band endpoints, the unaugmented Table SI
//! control, and the tension-gated channel switched on.
//!
//! Usage: cargo run --release --example sonophore_ye_validation -- [csv_path]
//!
#![allow(clippy::print_stdout)]
//! Progress goes to stderr; the summary table to stdout; rows to the CSV.

use kwavers_physics::acoustics::therapy::neuromodulation::sonophore_slice::{
    intensity_w_cm2, spikes_for_success_rate, ye_spike_count, NiceParameters, TensionGatedChannel,
};
use std::collections::HashMap;
use std::time::Instant;

const FREQUENCIES_MHZ: [f64; 6] = [0.6, 1.0, 1.4, 1.9, 2.4, 2.9];
const LEVELS: [f64; 3] = [25.0, 30.0, 35.0];

/// Memoized AP-count evaluation: the bisections for the three levels at
/// one frequency share most trial pressures.
struct Evaluator {
    params: NiceParameters,
    freq_mhz: f64,
    channel: Option<TensionGatedChannel>,
    cache: HashMap<u64, usize>,
    evals: usize,
}

impl Evaluator {
    fn new(params: NiceParameters, freq_mhz: f64, channel: Option<TensionGatedChannel>) -> Self {
        Self {
            params,
            freq_mhz,
            channel,
            cache: HashMap::new(),
            evals: 0,
        }
    }

    fn count(&mut self, pressure_pa: f64) -> usize {
        let key = pressure_pa.to_bits();
        if let Some(&n) = self.cache.get(&key) {
            return n;
        }
        let t0 = Instant::now();
        let n = ye_spike_count(&self.params, self.freq_mhz, pressure_pa, self.channel);
        self.evals += 1;
        eprintln!(
            "  eval f={:.1} MHz p={:.1} kPa -> N={} ({:.1} s)",
            self.freq_mhz,
            pressure_pa / 1e3,
            n,
            t0.elapsed().as_secs_f64()
        );
        self.cache.insert(key, n);
        n
    }

    /// Smallest pressure whose AP count reaches `n_target` (bisection,
    /// assuming a monotone dose-response), or None above the ceiling.
    fn threshold(&mut self, n_target: usize) -> Option<f64> {
        let mut lo = 1.0e3;
        if self.count(lo) >= n_target {
            return Some(lo);
        }
        let mut hi = 1.0e5;
        let ceiling = 6.0e6;
        while self.count(hi) < n_target {
            lo = hi;
            hi *= 2.0;
            if hi > ceiling {
                return None;
            }
        }
        for _ in 0..20 {
            let mid = 0.5 * (lo + hi);
            if self.count(mid) >= n_target {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        Some(hi)
    }
}

fn main() {
    let csv_path = std::env::args().nth(1).unwrap_or_else(|| {
        "/home/hatch/workspace/kwavers-work/neuromodulation-slice/ye_thresholds.csv".to_string()
    });
    let params = NiceParameters::viscosity_augmented();
    let mut rows: Vec<String> = vec![
        "series,freq_mhz,level_percent,n_target,threshold_pressure_kpa,threshold_intensity_w_cm2"
            .to_string(),
    ];
    let run_start = Instant::now();
    // Optional row filter for partial re-runs: ROWS=augmented,band,control,msc.
    let filter = std::env::var("ROWS").unwrap_or_default();
    let want = |g: &str| filter.is_empty() || filter.split(',').any(|s| s.trim() == g);

    // Headline: viscosity-augmented slice, capacitance route.
    for &f in &FREQUENCIES_MHZ {
        if !want("augmented") {
            break;
        }
        let mut ev = Evaluator::new(params, f, None);
        for &level in &LEVELS {
            let n_target = spikes_for_success_rate(level, &params).expect("level in range");
            match ev.threshold(n_target) {
                Some(p) => {
                    let i = intensity_w_cm2(p, &params);
                    println!(
                        "augmented  f={f:.1} MHz  level={level:.0}%  N>={n_target}  p={:.1} kPa  I={i:.2} W/cm2",
                        p / 1e3
                    );
                    rows.push(format!(
                        "augmented,{f:.1},{level:.0},{n_target},{:.2},{i:.3}",
                        p / 1e3
                    ));
                }
                None => {
                    println!("augmented  f={f:.1} MHz  level={level:.0}%  N>={n_target}  NO THRESHOLD <= 6 MPa");
                    rows.push(format!("augmented,{f:.1},{level:.0},{n_target},,"));
                }
            }
        }
        eprintln!("f={f:.1} MHz done: {} unique evals", ev.evals);
    }

    // Sensitivity: mu_L band endpoints at 1.0 and 2.9 MHz (30% level).
    for &mu in &[0.20_f64, 0.35] {
        if !want("band") {
            break;
        }
        for &f in &[1.0_f64, 2.9] {
            let p_mu = params.with_mu_l(mu);
            let mut ev = Evaluator::new(p_mu, f, None);
            let n_target = spikes_for_success_rate(30.0, &p_mu).expect("level in range");
            match ev.threshold(n_target) {
                Some(p) => {
                    let i = intensity_w_cm2(p, &p_mu);
                    println!(
                        "mu_l={mu:.2}  f={f:.1} MHz  level=30%  p={:.1} kPa  I={i:.2} W/cm2",
                        p / 1e3
                    );
                    rows.push(format!(
                        "mu_l_{mu:.2},{f:.1},30,{n_target},{:.2},{i:.3}",
                        p / 1e3
                    ));
                }
                None => {
                    println!("mu_l={mu:.2}  f={f:.1} MHz  level=30%  NO THRESHOLD <= 6 MPa");
                    rows.push(format!("mu_l_{mu:.2},{f:.1},30,{n_target},,"));
                }
            }
        }
    }

    // Control: unaugmented Table SI (mu_L = 0.7e-3) at 1.0 MHz, 30% level.
    if want("control") {
        let si = NiceParameters::table_si();
        let mut ev = Evaluator::new(si, 1.0, None);
        let n_target = spikes_for_success_rate(30.0, &si).expect("level in range");
        match ev.threshold(n_target) {
            Some(p) => {
                let i = intensity_w_cm2(p, &si);
                println!(
                    "table_si   f=1.0 MHz  level=30%  p={:.1} kPa  I={i:.2} W/cm2",
                    p / 1e3
                );
                rows.push(format!("table_si,1.0,30,{n_target},{:.2},{i:.3}", p / 1e3));
            }
            None => {
                println!("table_si   f=1.0 MHz  level=30%  NO THRESHOLD <= 6 MPa");
                rows.push(format!("table_si,1.0,30,{n_target},,"));
            }
        }
    }

    // Sensitivity: tension-gated channel on, at 1.0 and 2.9 MHz (30% level).
    for &f in &[1.0_f64, 2.9] {
        if !want("msc") {
            break;
        }
        let mut ev = Evaluator::new(params, f, Some(TensionGatedChannel::piezo1_nominal()));
        let n_target = spikes_for_success_rate(30.0, &params).expect("level in range");
        match ev.threshold(n_target) {
            Some(p) => {
                let i = intensity_w_cm2(p, &params);
                println!(
                    "msc_on     f={f:.1} MHz  level=30%  p={:.1} kPa  I={i:.2} W/cm2",
                    p / 1e3
                );
                rows.push(format!("msc_on,{f:.1},30,{n_target},{:.2},{i:.3}", p / 1e3));
            }
            None => {
                println!("msc_on     f={f:.1} MHz  level=30%  NO THRESHOLD <= 6 MPa");
                rows.push(format!("msc_on,{f:.1},30,{n_target},,"));
            }
        }
    }

    std::fs::write(&csv_path, rows.join("\n") + "\n").expect("write CSV");
    eprintln!(
        "total wall time: {:.1} s; CSV at {csv_path}",
        run_start.elapsed().as_secs_f64()
    );
}
