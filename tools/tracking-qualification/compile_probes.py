"""Check that every bad API use fails for the expected reason, alongside valid callers."""

import subprocess, pathlib, sys, json

P = pathlib.Path
ty, kw, th, dep = map(P, sys.argv[1:5])
flags = [
    "rustc",
    "-L",
    "dependency=" + str(ty.parent),
    "--edition=2024",
    "--crate-type=lib",
    "--emit=metadata",
    "--error-format=json",
    "-L",
    "dependency=" + str(dep),
]
for name, path in [
    ("kwavers_transducer", kw),
    ("theia_features", th),
    ("tyche_core", ty),
]:
    flags += ["--extern", name + "=" + str(path)]
prelude = """use kwavers_transducer::flexible::{CalibrationManager,calibration::{Point,Instant}};
use tyche_core::uncertainty::kalman::si::*;
use theia_features::tracking::KalmanFilter3D;
fn probe(m:&mut CalibrationManager, z:&[Point], sigma: Length<f64>, r:Area<f64>, t:Instant<f64>, dt:Time<f64>,
x:[Position<f64>;3], v:[Velocity<f64>;3], config:Config<f64>, p:AxisCovariance<f64>,
q:AccelerationVariance<f64>, vv:VelocityVariance<f64>, f:&mut KalmanFilter3D, output:&mut [Point]) {
"""
cases = {
    "positive": """let _ = m.process_external_tracking(z,sigma,t);
let _ = m.process_external_tracking_into(z,sigma,t,output);
let _ = Filter::try_new(Motion{position:x,velocity:v},config);
let _ = Config::try_new(q,r,vv);
let _ = p.step(dt,q,r);
let _ = f.update(x,sigma,t);""",
    "swap_noise_time": "let _ = m.process_external_tracking(z,t,sigma);",
    "duration_as_timestamp": "let _ = m.process_external_tracking(z,sigma,dt);",
    "variance_as_sigma": "let _ = m.process_external_tracking(z,r,t);",
    "displacement_as_position": "let _ = m.process_external_tracking(&[[sigma;3]],sigma,t);",
    "scalar_mesh": "let _ = m.process_external_tracking(&[[0.0_f64;3]],sigma,t);",
    "wrong_columns": "let _ = m.process_external_tracking(&[[x[0];2]],sigma,t);",
    "raw_output": "let _ = m.process_external_tracking_into(z,sigma,t,&mut [[0.0_f64;3]]);",
    "velocity_as_position": "let _ = Filter::try_new(Motion{position:v,velocity:x},config);",
    "instant_as_step": "let _ = p.step(t,q,r);",
    "sigma_as_variance": "let _ = p.step(dt,q,sigma);",
    "noise_variances_swapped": "let _ = p.step(dt,r,q);",
    "model_variances_swapped": "let _ = Config::try_new(vv,r,q);",
    "cross_as_position_variance": "let _ = p.observe(p.cross());",
    "camera_duration": "let _ = f.update(x,sigma,dt);",
    "camera_pixels": "let _ = f.update([0.0_f64;3],sigma,t);",
    "camera_variance": "let _ = f.update(x,r,t);",
}
if "--full" in sys.argv[5:]:
    prelude = prelude.replace(
        "fn probe(",
        "fn probe(array:&mut kwavers_transducer::flexible::FlexibleTransducerArray, snap:&kwavers_transducer::flexible::GeometrySnapshot,",
    )
    cases["positive"] += """
let _ = array.update_geometry(z,t);
let _: Instant<f64> = snap.timestamp;
let _: Dimensionless<f64> = snap.confidence[0];
let _: Instant<f64> = array.geometry_state().timestamp;
"""
    cases.update(
        {
            "array_duration": "let _ = array.update_geometry(z,dt);",
            "array_raw_positions": "let _ = array.update_geometry(&[[0.0_f64;3]],t);",
            "untyped_confidence": "let _:f64 = snap.confidence[0];",
            "snapshot_as_duration": "let _:Time<f64> = snap.timestamp;",
            "geometry_as_duration": "let _:Time<f64> = array.geometry_state().timestamp;",
        }
    )
for name, body in cases.items():
    result = subprocess.run(
        flags + ["-", "-o", "probe.rmeta"],
        input=prelude + body + "\n}",
        capture_output=True,
        text=True,
    )
    errors = [
        j["code"]["code"]
        for j in map(json.loads, result.stderr.splitlines())
        if j.get("level") == "error" and j.get("code")
    ]
    print(name, result.returncode, errors, flush=True)
    if name == "positive":
        assert not result.returncode, result.stderr
    else:
        assert result.returncode and set(errors) == {"E0308"}, result.stderr
P("probe.rmeta").unlink(missing_ok=True)
