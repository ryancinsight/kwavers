# Hosted k-Wave comparisons

The Python wheel smoke workflow builds one Linux release wheel for the
comparisons. Jobs install that artifact with Python 3.10. No matrix worker
builds a second solver. Pushes to main run the fast canonical suite and the
six Julia comparisons. Ready pull requests, manual dispatches and the
04:53 UTC nightly run add the full CPU matrix. A failing process, an empty
group or a skipped CPU comparison fails the job.

## What the checks establish

- The [inventory](kwave_example_matrix.md) distinguishes dedicated canonical
  runners from the upstream programs. It tracks 75 MATLAB originals, their
  ports and the examples unique to other languages. These checks use live
  Python, C++ and Julia references. They do not execute MATLAB.
- The upstream Python groups load the pinned programs and call each original
  entry point. All 53 calls run the NumPy CPU solver and the installed Rust
  extension. The adapter maps the physical source, medium and sensor inputs
  into the Rust API. It scores pressure histories and requested final fields.
  It checks the original sampling grid and ordering, without fitting a gain
  or a time shift. Cartesian interpolation records only the corners needed
  by the detector stencil. The 3D final-field cases use one probe and avoid
  recording full volumes at every time step.
- The upstream Python gate requires relative L2 and L-infinity errors below
  1e-8, an RMS ratio within 1e-6 of unity and zero best lag for histories.
  Each block of up to about a million samples must pass. Blocking bounds the
  temporary arrays for reordering and lag checks and preserves whole traces.
- Additional CPU jobs run 20 original-example test modules, six solver and
  material suites and ten comparison scripts. Their existing physical
  criteria differ by observable and solver. The reduced phased-array job
  checks every steering angle. The full GPU session needs NVIDIA hardware
  and remains separate. Parity of a forward pressure field alone does not
  establish parity of reconstruction, rendering or acquisition hardware.
- The six Julia drivers test thermal diffusion, elasticity, reconstruction,
  beamforming and array propagation with problem-specific limits. The full
  run also executes all 14 numerical example scripts in the pinned Julia
  tree. It checks the 1D temperature rise at all eleven recorded times to
  within 0.005 °C. The three interactive plotting programs are excluded.
- Six homogeneous initial-pressure cases and two pressure-drive cases
  compare unmodified Julia outputs and native results to independent
  Fourier solutions on the same grids. The log reports the direct
  difference at the original time step as a diagnostic. KWave.jl
  applies one sinc factor to density in the equation of
  state. Kwavers applies one to each spatial derivative. These give different
  discrete dispersion at the same time step. Each modal check requires
  relative L2 below 0.01%. The periodic approximation applies to these
  homogeneous examples with negligible damping over microsecond windows.
- The same eight cases also require direct convergence within 1% relative
  L2, 5% relative L-infinity, 1% RMS deviation and zero best lag on traces.
  The driven examples subdivide each step eight ways and linearly
  interpolate the pressure increments per unit time. The 3D initial-value
  case compares signed maxima with four substeps. For initial-value
  histories, Julia starts velocity at +dt/2 and advances it to +3dt/2
  before recording the first pressure. Rust starts with p0 at t=0. Julia
  takes 32 substeps per original interval and the check samples both at
  t=dt through (Nt-1)dt on the original clock. The indices follow from
  the two update equations and are independent of measured amplitudes
  and lag. The original-step diagnostics remain visible even on success.
  These checks cover forward pressure in the reconstruction examples.

## Inputs, caching and measurement

The executable hashes, upstream Python fixture hashes and version pins live
under `crates/kwavers-python` in `kwave_examples` and `requirements-parity.txt`.
The workflow verifies cached inputs before the comparisons. Julia source is
an archive of the pinned package directory. Its tree digest is verified before
instantiation. The Julia depot cache includes the package registry, packages,
native artifacts and compiled code. The cache key includes Julia, platform,
the manifest and the driver sources. Pip caches downloads. The k-Wave binary
cache includes upstream metadata so the package can validate its installation.

Historical output files are moved out of the checkout before comparisons.
Results and solver builds are never restored as reference data. The Linux
wheel is shared only within its own workflow run. A pair of assertions may
share one fresh solve in memory.

Per-call times include adapter setup and recording. Peak KiB in the upstream
log is the process high-water mark for both engines, including Python and
comparison buffers. It cannot attribute peak memory to a single solver.
Hosted timings are diagnostics, since different runners and shapes can
have very different throughput. The numerical limits are hard gates.
