"""Build both kernels into one release executable, isolate RSS in fresh processes."""
import pathlib
import statistics
import subprocess

old = pathlib.Path("predecessor/crates/kwavers-physics/src/acoustics/transcranial/"
                   "aberration_correction/validation/metrics.rs").read_text()
old = old[old.index("    pub(super) fn calculate_sidelobe_level"):]
source = pathlib.Path("crates/kwavers-field/examples/focal_compare.rs")
source.parent.mkdir(exist_ok=True)
source.write_text("""
use leto::Array3;
use std::hint::black_box;
use kwavers_field::focal::{measure,FieldKind};
struct Grid { dx:f64,dy:f64,dz:f64 }
struct Legacy { grid:Grid }
impl Legacy {
""" + old.replace("pub(super)", "pub") + """
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let n:usize = args[2].parse().unwrap();
    let field = Array3::from_shape_fn([n;3], |idx| {
        let r2 = idx.map(|i| i.abs_diff(n/2).pow(2)).iter().sum::<usize>();
        match args[3].as_str() { "dense" => 1.0, "broad" => (-(r2 as f64) * 6.0 / (n*n) as f64).exp(), _ => (-0.02*r2 as f64).exp() }
    });
    let legacy = Legacy { grid:Grid{dx:1.,dy:1.,dz:1.} };
    for _ in 0..5 {
        let t = std::time::Instant::now();
        if args[1]=="base" {
            black_box(Legacy::calculate_sidelobe_level(black_box(&field), &[0.;3]));
            black_box(legacy.calculate_focal_spot_size(black_box(&field), &[0.;3]));
        } else {
            black_box(measure(black_box(&field),FieldKind::Intensity,[1.;3],[0.;3]).unwrap());
        }
        println!("{}", t.elapsed().as_nanos());
    }
}
""")
try:
    subprocess.run(["cargo", "build", "--locked", "--release", "-p", "kwavers-field",
                    "--example", "focal_compare"], check=True)
finally:
    source.unlink()
for n in (64, 160):
    for case in ("focus", "broad", "dense"):
        values = {}
        for mode in ("base", "candidate", "candidate", "base"):
            r = subprocess.run(["/usr/bin/time", "-f", "%M",
                                "target/release/examples/focal_compare", mode, str(n), case],
                               capture_output=True, text=True, check=True)
            times, rss = values.setdefault(mode, ([], []))
            times.extend(list(map(int, r.stdout.split()))[1:])
            rss.append(int(r.stderr.strip()))
        for mode, (times, rss) in values.items():
            print(n, case, mode, "median_ns", statistics.median(times), "max_RSS_KiB", max(rss))
