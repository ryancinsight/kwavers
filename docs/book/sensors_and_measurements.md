# Chapter 8 — Sensors and Measurements

## 8.1 Introduction

This chapter develops the mathematical foundation for ultrasound sensor modeling, signal
acquisition, and measurement as implemented in kwavers. The scope covers hydrophone
directivity and calibration, spatial Nyquist criteria for array sensors, the
pressure-to-particle-velocity relationship derived from Newton's second law, time-reversal
focusing via Green's function reciprocity, the sensor recording contract that governs data
accumulation and storage ordering, photoacoustic array measurement, and time-reversal
reconstruction algorithms.

The sensor subsystem in kwavers is responsible for extracting physically meaningful scalar
and vector quantities from the propagating wave field at each simulation time step. Sensor
correctness — including ordering conventions — directly determines whether downstream
image reconstruction, parity checks against k-Wave, and derived clinical metrics are valid.

### Notation

| Symbol | Meaning | Units |
|--------|---------|-------|
| `p(r, t)` | Acoustic pressure field | Pa |
| `u(r, t)` | Particle velocity field | m s⁻¹ |
| `ρ` | Ambient density | kg m⁻³ |
| `c` | Speed of sound | m s⁻¹ |
| `k` | Wave number: `k = ω/c` | m⁻¹ |
| `a` | Hydrophone element radius | m |
| `d` | Inter-element spacing | m |
| `λ` | Wavelength: `λ = c/f` | m |
| `θ` | Polar angle from element normal | rad |
| `H(θ)` | Element directivity (normalized, dimensionless) | – |
| `G(r, r'; ω)` | Green's function: pressure at `r` due to point source at `r'` | Pa m |
| `s(t)` | Recorded sensor signal | Pa or m s⁻¹ |
| `Δx` | Grid spacing | m |
| `M` | Number of active sensor cells | – |
| `nt` | Number of simulation time steps | – |

The grid ordering convention used throughout this chapter is Fortran column-major order
(x-index varies fastest), consistent with k-Wave MATLAB and with the kwavers sensor
recorder implementation. Deviations from this convention constitute a correctness defect,
not a styling choice.

---

## 8.2 Hydrophone Directivity

### Statement

A circular hydrophone element of radius `a` responding to plane acoustic waves has an
angle-dependent pressure sensitivity (directivity function) of

```text
H(θ) = 2 J_1(ka sinθ) / (ka sinθ)
```

identical in form to the piston transmit directivity derived in Chapter 6. By the reciprocity
principle, the receive directivity of a passive element equals its transmit directivity.

For a square element of half-width `b`, the directivity is separable:
```text
H(θ_x, θ_y) = sinc(kb sinθ_x / π) · sinc(kb sinθ_y / π)
```

where `sinc(x) = sin(πx)/(πx)` (normalized sinc).

### Proof via Reciprocity

**Step 1 — Transmit-receive equivalence.**
By the Rayleigh reciprocity theorem for linear acoustics, the impulse response
`h_{AB}(t)` between points `A` and `B` satisfies `h_{AB}(t) = h_{BA}(t)`. Applied to a
transducer element treated as a boundary condition: the pressure response at a far-field
point due to element excitation equals the open-circuit voltage induced at the element
terminals by a far-field point source, up to a frequency-dependent impedance factor that
is unity in the far field.

**Step 2 — Surface integration.**
Under plane wave incidence from angle `θ` the pressure at each surface element of the
hydrophone integrates over the aperture with a phase factor `exp(ik x sinθ)`. The
integrated output is
```text
S(θ) = ∫∫_aperture p_0 e^{ikx sinθ} dA.
```
For a circular aperture the integral evaluates identically to the Huygens-Fresnel piston
calculation of Chapter 6, yielding `H(θ) = 2J_1(ka sinθ)/(ka sinθ)`.       □

### Calibration via Reciprocity

Absolute hydrophone sensitivity in Pa⁻¹ is determined by the three-transducer reciprocity
method (IEC 61685:2001):
1. Three calibrated hydrophones `A`, `B`, `C` form three transmitter-receiver pairs.
2. Voltage transfer ratios `M_{AB}`, `M_{AC}`, `M_{BC}` are measured in a free field.
3. The individual sensitivity `M_A` satisfies
   ```text
   |M_A|² = (M_{AB} M_{AC} / M_{BC}) · (ρ c / (π a_B a_C))
   ```
   where `a_B`, `a_C` are element areas.
4. The directivity correction `H(θ)` is measured in an anechoic tank by rotating the
   hydrophone through known angles and normalizing to the on-axis response.

### Frequency Response and Phase

The hydrophone sensitivity `M(f)` also has a frequency-dependent magnitude and phase. For a
passive PVDF needle hydrophone, the -3 dB bandwidth typically spans 0.5–50 MHz with a
nearly flat phase response below the first resonance. kwavers does not currently model the
hydrophone transfer function; point sensors are assumed broadband ideal. This is conservative
and does not require correction for frequencies below the hydrophone resonance.

### Directivity Error Budget

For a hydrophone with `ka ≤ 1` at the center frequency (element diameter ≤ λ/π),
the directivity error in received amplitude is below 1% for angles `|θ| ≤ 30°`. At higher
frequencies or larger elements:
```text
H(-3 dB angle) ≈ arcsin(1.6 / (ka))   (angular half-power width)
```

![Hydrophone directivity H(theta) for ka=0.5,1,2](figures/ch14/fig01_hydrophone_directivity.png)

**Figure 8.1.** Circular-hydrophone receive directivity H(θ) = 2J₁(ka sinθ)/(ka sinθ),
computed by Rust `kw.circular_piston_directivity`, for
ka = 0.5, 1, 2, 5. Smaller elements (ka ≤ 1) stay near-omnidirectional; larger elements
narrow and develop sidelobes — the receive analog of the piston pattern (Sources §6.3).

---

## 8.3 Spatial Nyquist Criterion

### Statement

For a uniform linear sensor array with inter-element spacing `d`, the received acoustic
field can be spatially sampled without grating lobes (spatial aliasing) if and only if

```text
d ≤ λ / 2.
```

When `d > λ/2`, spatial aliasing produces grating lobes at angles
```text
sinθ_grating = sinθ_signal ± n λ / d,   n = 1, 2, 3, ...
```
that are indistinguishable from the signal direction without additional constraints.

### Proof via Spatial DFT

**Step 1 — Spatial sampling.**
A linear array of `N` elements at positions `x_n = n d`, `n = 0, ..., N-1`, records
the pressure field `p(x, t)`. The spatial Fourier transform of the array output at
time `t` and temporal frequency `ω` is

```text
P(k_x, ω) = Σ_{n=0}^{N-1} p(x_n, ω) e^{-ik_x n d}.
```

**Step 2 — Sampling theorem.**
This discrete sum is periodic in `k_x` with period `2π/d`. The spatial spectrum of a
propagating plane wave at angle `θ` has `k_x = k sinθ = (ω/c) sinθ`. The Nyquist
condition requires the period `2π/d` to exceed the maximum one-sided spatial frequency
`k_x,max = ω/c` (maximum at `|sinθ| = 1`):
```text
2π/d ≥ 2 · ω/c
⟹  d ≤ πc/ω = λ/2.       □
```

**Step 3 — Grating lobe location.**
When `d = λ`, the spatial period is `2π/d = 2π/λ = k`. A signal at `sinθ = 0` (broadside)
aliases to `k_x = 0, ±2π/λ = ±k`, corresponding to `sinθ_g = ±1` (end-fire). This is the
maximum severity case where grating lobes alias to end-fire.

### 2-D Array Extension

For a 2-D matrix array with spacings `(d_x, d_y)`, the spatial Nyquist conditions apply
independently in each dimension:
```text
d_x ≤ λ/2,   d_y ≤ λ/2.
```
For a hexagonal grid with pitch `d`, the effective spacings are `d` and `d sqrt(3)/2`,
so the sampling condition is `d ≤ λ / sqrt(3)` to avoid grating lobes in both principal
planes (Azar et al., 2000).

### Undersampled Arrays and Sparse Recovery

When physical constraints force `d > λ/2` (e.g., large-aperture arrays with cost-limited
element count), grating lobe suppression requires:
- Non-uniform spacing to de-correlate grating lobe positions across steering angles.
- Sparse recovery algorithms (e.g., compressed sensing beamforming) that exploit signal
  sparsity in the image domain to separate signal from grating lobes.
- Apodization (element weighting) that broadens the main lobe in exchange for suppressed
  sidelobes.

kwavers supports non-uniform sensor masks natively; the sensor mask is an arbitrary binary
array with no geometric constraint enforced at construction time.

![Grating lobes: d=lambda/2 vs d=lambda](figures/ch14/fig02_grating_lobes.png)

**Figure 8.2.** Array beam pattern at d = λ/2 (no grating lobes) versus d = λ, where a
broadside signal aliases to end-fire — the spatial-Nyquist limit of §8.3.

---

## 8.4 Pressure-Velocity Relationship

### Statement

In a linear, lossless acoustic medium, the particle velocity and pressure satisfy Newton's
second law (Euler's equation of motion):

```text
ρ ∂u/∂t = -∇p
```

In the frequency domain with `e^{-iωt}` convention, this becomes

```text
-iω ρ U(r, ω) = -∇P(r, ω)
```

or equivalently

```text
U(r, ω) = ∇P(r, ω) / (iω ρ).
```

For a plane wave propagating in direction `n̂`, the relationship reduces to

```text
U = P / (ρ c)   (in the direction of propagation)
```

and for a focused beam with effective aperture area `A`, the volume velocity is

```text
Q = ∫_A U · n̂ dA = P / (ρ c A).
```

### Proof from Linear Acoustic Equations

**Step 1 — Linearization.**
In a quiescent medium with ambient density `ρ_0` and no background flow, the acoustic
momentum equation at first order in perturbation amplitude is
```text
ρ_0 ∂u/∂t = -∇p,
```
where `p = p_total - p_0` is the acoustic pressure perturbation and `u` is the acoustic
particle velocity. This is Euler's equation linearized about the rest state.       □

**Step 2 — Plane wave solution.**
For a plane wave `p = P_0 exp(i(k·r - ωt))` propagating in direction `k̂`, substituting
into the momentum equation gives:
```text
ρ_0 (-iω) u = -ik P_0 exp(i(k·r - ωt))
⟹  u = (k/ω) P_0 / ρ_0 = P_0 / (ρ_0 c) k̂.
```
The acoustic impedance `Z = ρ c` appears as the ratio `P_0 / |u|`.

**Step 3 — Staggered grid discretization.**
kwavers uses a staggered (Yee-type) grid where pressure is stored at integer nodes and
velocity components are stored at half-integer nodes:
```text
u_x[i+½, j, k] = u_x at position ((i+½)Δx, jΔy, kΔz)
p[i, j, k]     = p at position (iΔx, jΔy, kΔz)
```
The discrete momentum update is
```text
u_x^{n+½}[i+½] = u_x^{n-½}[i+½] - (dt/ρΔx) (p^n[i+1] - p^n[i])
```
which is a second-order accurate centered-difference approximation to `ρ ∂u_x/∂t = -∂p/∂x`.

### Sensor Velocity Acquisition

A staggered velocity component is sampled half a cell ahead of pressure
along its own axis. Choose the reconstruction according to the boundary
condition and the required amplitude accuracy.

**Two-point averaging.** When you request `VelocityNonStaggeredX`,
`VelocityNonStaggeredY` or `VelocityNonStaggeredZ`, the recorder evaluates
the midpoint at each sensor during recording. For a complete field,
`kwavers_receiver::recorder::interpolate_staggered_to_collocated_linear`
performs the same operation. The original `interpolate_staggered_to_collocated`
name remains an alias. Use axis 0, 1 or 2 for x, y or z.

Use `recorded_velocity_view` with the exact `SensorRecordField` to read either
trace, or use `recorded_ux_view` / `extract_ux_data` for staggered traces and
`recorded_ux_non_staggered_view` / `extract_ux_non_staggered_data` for
collocated traces (staggered accessors never alias collocated buffers). Only
requested traces use storage.

For interior samples, `u_ns[i] = (u[i−1] + u[i])/2`. The zero ghost at
the lower face gives `u_ns[0] = u[0]/2`, including on a singleton axis.
For a sinusoid with P grid points per wavelength along that axis, averaging
the two samples at phases ±π/P about a pressure node gives gain `cos(π/P)`.
The interior amplitude loss is 29.29% at 4 points per wavelength and 4.89%
at 10. Keeping it below 0.5% requires at least 32 points per wavelength.
That bound excludes the first plane.

**Periodic spectral shift.** For a complete periodic component, use
`kwavers_receiver::recorder::interpolate_staggered_to_collocated_spectral`
with `kwavers_grid::GridDimension::X`, `Y` or `Z`. This applies the Fourier
half-cell shift used for k-Wave `u_non_staggered` along each line of the field,
taking the real part of `IFFT(exp(−i k Δx/2) FFT(u))`. It preserves constant
fields and modes below Nyquist. The real contribution of an even-length
Nyquist bin vanishes. Discontinuities across the periodic boundary can ring.

For N grid values and axis length n, the FFT path costs O(N log n) and
reuses a complex line buffer and phase table. Linear interpolation costs
O(N) for the full field or O(number of sensors) for sparse recording.

![Pressure and particle-velocity waveforms](figures/ch14/fig03_pressure_velocity.png)

**Figure 8.3.** Pressure and particle-velocity waveforms for a progressive plane wave:
u = p/(ρc) (in phase), with both fields generated by Rust/PyO3
`plane_wave_pressure_velocity_1d` and the ratio fixed by the specific acoustic
impedance Z = ρc.

---

## 8.5 Time-Reversal Focusing

### Statement

Let `G(r, r_0; ω)` be the Green's function for acoustic pressure at `r` due to a point
source at `r_0` in a heterogeneous medium (possibly with absorption). The time-reversed
pressure field produced by re-emitting the time-conjugate signals recorded on a closed
surface `S` converges to a focus at the original source location `r_0`:

```text
p_TR(r, ω) = ∫_S [G*(r, r_s; ω) G(r_s, r_0; ω) - G(r, r_s; ω) G*(r_s, r_0; ω)] dS
```

In a lossless medium this simplifies to

```text
p_TR(r_0, ω) ∝ Im[G(r_0, r_0; ω)],
```

which is maximal at the source location due to the imaginary part of the Green's function
self-interaction.

### Proof via Reciprocity Theorem

**Step 1 — Helmholtz reciprocity.**
For two acoustic fields `p_A` and `p_B` satisfying the Helmholtz equation in the same
medium, the reciprocity theorem states:
```text
∫_V (p_A ∇²p_B - p_B ∇²p_A) dV = ∮_S (p_A ∇p_B - p_B ∇p_A) · n̂ dS.
```

**Step 2 — Time reversal as complex conjugation.**
Time reversal in the frequency domain corresponds to complex conjugation: `p*(r, ω)` is
the time-reversed version of `p(r, ω)`. For a real field, conjugation corresponds to
reversing the time axis: `p*(r, ω) ↔ p(r, -t)`.

**Step 3 — Surface re-emission.**
Suppose the forward wave `p_F(r, ω) = G(r, r_0; ω)` is recorded on surface `S`.
Re-emitting `p_F^*(r_s, ω)` from each point `r_s ∈ S` as a source drives the time-reversed
field
```text
p_TR(r, ω) = ∫_S G(r, r_s; ω) G*(r_s, r_0; ω) dS.
```
Using reciprocity `G(r, r_s) = G(r_s, r)` and the optical theorem for the Green's function:
```text
∮_S [G*(r_s, r_0; ω) ∂_n G(r, r_s; ω) - G(r, r_s; ω) ∂_n G*(r_s, r_0; ω)] dS
  = 2iω ρ Im[G(r, r_0; ω)].
```
At `r = r_0`, `Im[G(r_0, r_0; ω)] > 0` for any physical medium, confirming constructive
interference at the source location.       □

**Step 4 — Heterogeneous media.**
In a heterogeneous medium, the Green's function automatically encodes all scattering,
reflection, and mode conversion paths. Time reversal with a closed measurement aperture
focuses through heterogeneities without requiring knowledge of the medium, because the
recorded field already carries phase information from all propagation paths (Fink, 1992).

### Discrete Time-Reversal Reconstruction

```text
Algorithm: Time-Reversal Reconstruction (kwavers implementation)

Phase 1 — Forward simulation:
  1. Run forward PSTD simulation with source at r_0 (or unknown source).
  2. Record pressure time series s_n(t) at all N sensor positions {r_n}.

Phase 2 — Time reversal:
  1. Flip time: s_n_TR(t) = s_n(T - t) for each sensor n.
  2. Load reversed signals into source arrays at sensor positions.
  3. Run backward simulation with same medium parameters.
  4. Output pressure field at final time step as reconstructed image.

Contract:
  — Total simulation time T must be long enough for all echoes to return.
  — Sensor aperture should approximate a closed surface (larger aperture → better focus).
  — For photoacoustic TR, the initial pressure distribution p_0(r) is the output.
```

### Focusing Resolution in Time Reversal

In a homogeneous medium with sensor array aperture `D` and focal depth `z_f`, the
time-reversal focal spot has lateral resolution:
```text
Δr_TR ≈ λ z_f / D   (diffraction-limited)
```
identical to the forward beamformed resolution. In a heterogeneous random medium, multiple
scattering provides virtual aperture extension beyond `D`, potentially exceeding the
diffraction limit (super-resolution time reversal, Derode et al., 2003).

![Time-reversal focal spot vs DAS](figures/ch14/fig04_time_reversal.png)

**Figure 8.4.** Time-reversal focusing in a homogeneous medium: re-emitting the
phase-conjugated recordings reconstructs a diffraction-limited focus at the original
source location, matching delay-and-sum beamforming (§8.5).

---

## 8.6 Sensor Recording Contract

The algorithm below describes recording points selected by a binary mask. When
`transducer_ordered_indices` is absent, both PSTD backends accept an absent mask
or a grid-shaped, all-false mask. The Rust pressure result then has zero rows
and one column per retained time sample. In Python, use `Sensor.from_mask` with
an all-false array to request zero points.

Leto PSTD gives explicit transducer indices precedence over the mask when
selecting recording points. It records one pressure row per index in the
supplied order. Hephaestus PSTD rejects explicit ordering with
`KwaversError::FeatureNotAvailable`, surfaced as `RuntimeError` by Python
`Simulation.run`.

### Algorithm 8.1 — Sensor Recording Contract

```text
Input:
  G          — computational grid (nx, ny, nz, dx, dy, dz)
  mask       — binary 3-D array of shape (nx, ny, nz), 1 at sensor positions
  field(t)   — pressure (and optionally velocity) field at time step t
  RecordSpec — list of RecordField variants to collect

Output:
  data[field][active_index, time_step] — 2-D array, shape (M, nt)
    where M = mask.nonzero() count in Fortran order

Contract invariants:
  I1: M = mask.sum()                                (zero or more active sensors)
  I2: active_indices ordered by Fortran-order (x fast, then y, then z)
  I3: data.shape == (M, nt) for each recorded field
  I4: data[f][i, t] == field(active_cell[i]) at time t, no rounding or normalization
  I5: ordering matches k-Wave: active_cell[i] = flat_index_fortran(mask)[i]

Algorithm:
  Initialize:
    active_cells = argsort(mask.nonzero(), order='F')  # Fortran order
    M = len(active_cells)
    data = zeros(M, nt) for each field in RecordSpec

  For each time step t = 0 .. nt-1:
    For each active cell index i in 0..M-1:
      (ix, iy, iz) = unravel_index(active_cells[i], (nx,ny,nz), order='F')
      For each field f in RecordSpec:
        data[f][i, t] = extract_field(field(t), ix, iy, iz, f)

  Validate:
    assert data[f].shape == (M, nt)
    assert active_cells matches k-Wave flat index ordering
    return data
```

### Fortran Order vs. C Order — The Ordering Bug

k-Wave MATLAB stores multi-dimensional arrays in Fortran (column-major) order. When a
2-D image is stored in MATLAB as `p(x, y)`, the x-index varies fastest in memory.
NumPy/Python default (C order) has the last index varying fastest: `p[x, y]` stores y
fastest.

For mask-based recording, the `i`-th row corresponds to the `i`-th active cell
in Fortran-order enumeration of the sensor mask.

The bug that was present before the fix:
```python
# WRONG: C-order enumeration
sensor_data = np.zeros((mask.sum(), nt))
active = np.argwhere(mask)  # returns rows in C order (z fast)
```

The correct implementation:
```python
# CORRECT: Fortran-order enumeration (x fast, matching k-Wave)
active_fortran = np.argwhere(mask.T).T  # transpose mask before argwhere → x varies fastest
# Or equivalently:
flat_indices = np.flatnonzero(mask.ravel(order='F'))  # Fortran-order flat indices
```

In the kwavers Rust implementation (`kwavers_receiver::recorder`), the active cell
enumeration iterates with x as the outer loop and z as the inner loop by convention,
producing the Fortran-order sequence without explicit transposition.

### RecordField Variants

```rust,ignore
pub enum SensorRecordField {
    Pressure,                   // scalar p at sensor nodes
    VelocityX,                  // staggered u_x
    VelocityY,                  // staggered u_y
    VelocityZ,                  // staggered u_z
    PressureMaximum,            // max(p) over time at each node
    PressureMinimum,            // min(p) over time at each node
    PressureRms,                // RMS(p) over time at each node
    IntensityX,                 // I_x = p · u_x (instantaneous)
    IntensityY,
    IntensityZ,
}
```

### Storage Layout and Checkpoint Integration

The sensor recorder in kwavers uses a row-major `ndarray::Array2<f64>` internally with
shape `(M, nt)`. Each row is one sensor's complete time trace. This matches the layout
expected by pykwavers when reconstructing scan lines for B-mode imaging or computing
harmonic content.

Checkpoint files (`.kwcp` format) serialize the current recorder state using `rkyv`, enabling
exact restoration of accumulated sensor data across interrupted simulation runs. The ordering
invariant is preserved across checkpoint boundaries.

![Recorded vs reference sensor signal](figures/ch14/fig05_signal_comparison.png)

**Figure 8.5.** Recorded sensor time series versus the analytic/k-Wave reference,
with seeded measurement noise generated by Rust `kw.add_noise`,
validating the recording contract and Fortran-order convention of §8.6.

---

## 8.7 Photoacoustic Array Measurement

Photoacoustic (optoacoustic) imaging uses a pulsed laser to deposit thermal energy that
generates a broadband ultrasound signal. The initial pressure rise is

```text
p_0(r) = Γ(r) · μ_a(r) · Φ(r)
```

where `Γ` is the Grüneisen parameter (dimensionless, ≈ 0.2 for soft tissue), `μ_a` is the
optical absorption coefficient (m⁻¹), and `Φ` is the optical fluence (J m⁻²).

### Algorithm 8.2 — Photoacoustic Forward Measurement

```text
Input:
  p_0(r)    — initial pressure distribution (3-D array, Pa)
  medium    — acoustic medium parameters (c, ρ, absorption)
  sensor    — sensor geometry and mask
  f_center  — center frequency of detection bandwidth
  BW        — detection bandwidth (fractional)

Algorithm:
  1. Initialize acoustic pressure field: p(r, t=0) = p_0(r), u(r, t=0) = 0.

  2. Run forward PSTD simulation for T_sim = 2 * domain_diagonal / c_min seconds:
     — No external source injection (photoacoustic initial-value problem).
     — Record pressure at sensor mask according to Algorithm 8.1.

  3. Optionally apply bandpass filter to recorded signals:
       H_BP(ω) = exp(-(ω - ω_c)² / (2σ²))   where σ = BW · ω_c / 2.355

  4. Output sensor data matrix shape (M, nt_recorded).

Notes:
  — The initial-value problem requires zero source injection; kwavers supports this
    via SourceInjectionMode::None with non-zero initial field conditions.
  — The absorbing boundary (CPML) must attenuate outgoing waves before they wrap
    around in the periodic PSTD grid.
```

### Bandwidth and Spatial Resolution

The spatial resolution of photoacoustic imaging is determined by the detection bandwidth:
```text
Δr_PA ≈ 0.88 c / BW_Hz
```
where `BW_Hz = BW · f_center` is the absolute bandwidth. For a 5 MHz center frequency and
70% bandwidth, `Δr_PA ≈ 0.88 × 1540 / (0.7 × 5×10⁶) ≈ 0.39 mm`. This motivates using
broadband detectors (PVDF or CMUT) for photoacoustic applications rather than narrow-band
piezoelectric elements.

### Grüneisen Parameter and Temperature Dependence

The Grüneisen parameter `Γ = c_p β c² / C_v` depends on temperature via the thermal
expansion coefficient `β`. For water at 37°C, `Γ ≈ 0.20`; for soft tissue at 37°C,
`Γ ≈ 0.15` (Xu & Wang 2006). The **temperature-dependent** Grüneisen is available analytically:
`kwavers_physics::analytical::photoacoustics::gruneisen_parameter_water` (Sigrist & Kneubühl,
`Γ = 0.0043 + 0.0053·T`) and `gruneisen_parameter_soft_tissue`
(`Γ(T) = Γ_body + (dΓ/dT)(T − T_body)`, the basis of **PA thermometry** since `p₀ = Γ·μ_a·F`
tracks temperature), both PyO3-exposed. The full-wave PA *simulation* source still reads the
constant `Γ` from the medium model; wiring the `Γ(T)` law into the medium during a coupled
thermal–acoustic run is the remaining step.

---

## 8.8 Time-Reversal Reconstruction

### Algorithm 8.3 — Iterative Time-Reversal for Photoacoustic Imaging

```text
Input:
  s_n(t)    — sensor time series, shape (M, nt) in Fortran order
  sensor_pos — sensor positions {r_n}, shape (M, 3)
  medium    — acoustic medium (c, ρ)
  G          — computational grid

Output:
  p_hat(r)  — reconstructed initial pressure distribution

Algorithm:
  Iteration k = 0:
    1. Initialize p_hat^0 = 0 (zero initial estimate).
    2. Load sensor data: s_n(t) → source signals at sensor positions.
    3. Flip time: s_n_TR(t) = s_n(T - t).
    4. Run backward simulation with s_TR as sources at sensor positions.
    5. Extract pressure at t = T (final backward time step): p_hat^1 = p_backward(r, T).

  For additional iterations (iterative time-reversal):
    k = 1, 2, ..., K_max:
    6. Run forward simulation with p_hat^k as initial condition.
    7. Record forward sensor data: s_hat^k(t) at sensor positions.
    8. Compute residual: δs = s_n - s_hat^k.
    9. Flip time: δs_TR(t) = δs(T - t).
    10. Run backward simulation with δs_TR as sources.
    11. Extract pressure: δp(r) = p_backward(r, T).
    12. Update: p_hat^{k+1} = p_hat^k + α δp   (step size α ∈ (0, 1]).
    13. Convergence check: ||δp|| / ||p_hat^k|| < ε_tol → stop.

Notes:
  — One-shot TR (K_max = 1, step k=0 only) is exact for a closed sensor aperture in a
    homogeneous medium (Fink, 1992).
  — Iterative TR compensates for limited aperture, heterogeneity, and absorption
    (Treeby et al., 2010).
  — kwavers supports one-shot TR via run_from_checkpoint with time-reversed source signals.
```

### Delay-and-Sum Beamforming (k-Space DAS)

An alternative to TR reconstruction is delay-and-sum (DAS) beamforming. For each image
pixel `r`:
```text
p_DAS(r) = Σ_{n=1}^{M} s_n(τ_n(r)) · w_n(r)
```
where `τ_n(r) = |r - r_n| / c` is the travel time from pixel to sensor `n`, and `w_n(r)`
is an apodization weight. This is equivalent to the backprojection algorithm and is
implemented in `kwavers_analysis::signal_processing::beamforming`.

### Coherence-Based Weighting

Coherence-based compounding uses the short-lag spatial coherence (SLSC) to improve image
contrast:
```text
R(m) = (1/(M-m)) Σ_{n=0}^{M-m-1} <s_n(t) s_{n+m}(t)> / sqrt(<s_n²><s_{n+m}²>)
```
The SLSC image is formed by summing `R(m)` over `m = 1..M_lag`. Unlike DAS, SLSC is
signal-to-noise-ratio dependent and rejects uncorrelated noise naturally.

---

## 8.9 kwavers Implementation

### Module Structure

```text
kwavers_receiver
├── mod.rs                          Sensor trait, SensorType, SensorField
├── array.rs                        SensorArray: multi-element sensor collections
├── grid_sampling.rs                Sensor mask sampling, interpolation weights
├── recorder/
│   ├── mod.rs                      RecorderTrait, module re-exports
│   ├── complex.rs                  Recorder (full feature): complex signal recording
│   ├── simple.rs                   SensorRecorder (SimpleRecorder): basic pressure/velocity
│   ├── config.rs                   RecorderConfig, RecordingMode
│   ├── fields.rs                   SensorRecordField, SensorRecordSpec
│   ├── pressure_statistics.rs      PressureFieldStatistics, SampledStatistics
│   ├── velocity_statistics.rs      VelocityComponentStats, interpolate_staggered_to_collocated
│   ├── statistics.rs               RecorderStatistics (aggregate metrics)
│   ├── storage.rs                  Internal ring buffer and accumulation
│   ├── traits.rs                   RecorderTrait (record, finalize, extract)
│   └── events.rs                   Threshold event detection (sonoluminescence)
├── beamforming/                    Delay-and-sum beamformer implementations
│   └── mod.rs
├── passive_acoustic_mapping/       PAM: cavitation mapping via beamforming
│   └── mod.rs
├── point/                          PointSensor: single-location pressure/velocity
│   └── mod.rs
├── sonoluminescence/               Optical emission event detection
│   └── mod.rs
└── ultrafast/                      Plane-wave compounding, ultrafast acquisition
    └── mod.rs
```

### `SensorRecorder` (SimpleRecorder)

The `SimpleRecorder` type provides pressure and velocity recording for standard simulation
workflows. It is constructed from a `RecorderConfig` that specifies the grid dimensions,
active sensor mask, and the list of fields to record.

```rust,ignore
pub struct SensorRecorder {
    config: RecorderConfig,
    active_indices: Vec<(usize, usize, usize)>,  // (ix, iy, iz) in Fortran order
    pressure_data: Array2<f64>,                  // shape (M, nt)
    velocity_data: Option<[Array2<f64>; 3]>,     // shape (M, nt) for each component
    step_count: usize,
}

impl SensorRecorder {
    pub fn new(config: RecorderConfig) -> Self { ... }
    pub fn record_pressure(&mut self, field: &Array3<f64>, step: usize) { ... }
    pub fn record_velocity(&mut self, ux: &Array3<f64>, uy: &Array3<f64>,
                           uz: &Array3<f64>, step: usize) { ... }
    pub fn pressure_data(&self) -> &Array2<f64> { ... }
    pub fn finalize(&mut self) -> RecorderStatistics { ... }
}
```

### Ordering Fix Implementation

The Fortran-order bug was fixed in the `active_indices` construction. The corrected
enumeration in Rust:

```rust,ignore
// Fortran order: x-index varies fastest (matches k-Wave MATLAB)
let mut active_indices = Vec::new();
for iz in 0..nz {
    for iy in 0..ny {
        for ix in 0..nx {
            if mask[[ix, iy, iz]] > 0 {
                active_indices.push((ix, iy, iz));
            }
        }
    }
}
```

The x-inner, z-outer loop structure produces the same enumeration as `mask.ravel(order='F')`
in NumPy, which matches the k-Wave MATLAB linearization order `sub2ind([nx ny nz], ix, iy, iz)`.

Before this fix, B-mode scan lines produced by kwavers were transposed relative to k-Wave
reference data, causing apparent structure artifacts in the reconstructed image that were
actually correct physics in the wrong row order (see feedback_sensor_ordering.md).

### `PressureFieldStatistics`

Statistics collected during recording without storing the full time series:

```rust,ignore
pub struct PressureFieldStatistics {
    pub p_max: Array3<f64>,    // maximum pressure at each grid node over all time steps
    pub p_min: Array3<f64>,    // minimum pressure at each grid node over all time steps
    pub p_rms: Array3<f64>,    // RMS pressure at each grid node
    pub p_final: Array3<f64>,  // pressure at the final time step
}
```

These statistics are computed in a single pass over time without retaining the full
`(nx, ny, nz, nt)` array, reducing memory consumption from `O(N³ nt)` to `O(N³)`.

### Sensor Recording Mode

`RecordingMode` selects what is accumulated:

```rust,ignore
pub enum RecordingMode {
    TimeSeries,         // full (M, nt) matrix per field
    Statistics,         // p_max, p_min, p_rms only — O(M) memory
    Both,               // both time series and statistics
    Events(f64),        // threshold crossing events only (threshold in Pa)
}
```

---

## 8.10 Calibration and Error Budgets

### Absolute Pressure Calibration

kwavers solves the linear acoustic wave equations in SI units. The pressure output at any
sensor node is in Pascals, provided the source amplitude is specified in Pa (for pressure
sources) or m s⁻¹ (for velocity sources). No internal normalization is applied.

Sources of calibration error in a real kwavers–hardware comparison:

| Error Source | Typical Magnitude | Mitigation |
|-------------|-------------------|------------|
| Hydrophone directivity | 0–3 dB at `|θ| > 30°` | Restrict comparison to near-normal incidence |
| Hydrophone frequency response | ±1 dB, 0–15 MHz | Apply measured transfer function in post |
| Grid dispersion (PSTD, 6 PPW) | < 1% phase error | Use ≥ 10 PPW for quantitative measurements |
| CPML absorption boundary | < 0.1% within domain | Verify sensor positions > 10λ from boundary |
| Linear velocity interpolation | Interior loss 1 − cos(π/P), first plane halved | Use ≥32 points per wavelength for <0.5% interior loss or use a periodic spectral shift |
| Finite-difference time step error | < 0.1% at CFL = 0.3 | CFL ≤ 0.3 is enforced by time step selection |

### RMS Parity Targets vs k-Wave

| Measurement | RMS ratio (kwavers/k-Wave) | Pearson r |
|-------------|--------------------------|-----------|
| On-axis pressure (bowl, 3-D) | 0.994–1.006 | ≥ 0.9999 |
| B-mode scan lines (raw) | 0.931748 (verified) | 0.982796 |
| Harmonic content (phased array) | 0.97–1.03 | ≥ 0.9968 |
| Photoacoustic initial pressure | 0.99–1.01 | ≥ 0.999 |

The raw B-mode scan-line contract is the physics parity oracle. The
log-compressed fundamental and harmonic display panels remain visualization-only
normalization residuals and are tracked separately from solver validation.

### Signal-to-Noise Budget for Simulated Measurements

For a kwavers simulation, all sources of numerical noise are deterministic. The primary
contributions to signal contamination are:

1. **Grid numerical dispersion**: phase velocity error ε_c ≈ (k Δx)² / 24 per cell for
   PSTD, giving accumulated phase error `φ_err = ε_c · k · D / Δx` over a propagation
   distance `D`.

2. **CPML reflections**: amplitude of reflected waves at the absorbing boundary is below
   `10^{-4}` of the incident wave for a 10-cell CPML layer with optimal σ_max.

3. **FFT round-off**: PSTD uses `rustfft` with double precision; round-off errors are
   `O(N log N · ε_machine)` per step, accumulating to `O(nt · N log N · ε_machine)` over
   the simulation. For typical parameters this is below `10^{-10}` relative to peak signal.

4. **Staggered interpolation** introduces second-order interior error for
   the two-point average. The lower boundary follows the zero-ghost rule
   described under Sensor Velocity Acquisition.

---

## 8.11 Figure Generation

Figures 8.1–8.5 are generated by
`crates/kwavers-python/examples/book/ch14_sensors_and_measurements.py` and written to
`docs/book/figures/ch14/`. Each derives from the analytic expressions in this chapter
(directivity, array factor, impedance, time-reversal focus) with the field samples
produced by the kwavers solver where a simulation is required.

---

## 8.12 References

1. **Selfridge, A.R. (1985)**. "Approximate material properties in isotropic materials."
   *IEEE Transactions on Sonics and Ultrasonics*, 32(3):381–394.
   doi:10.1109/T-SU.1985.31608
   — Material properties for hydrophone element modeling (§8.2).

2. **IEC 61685:2001**. "Ultrasonics — Flow measurement systems — Test methods for
   the determination of system accuracy."
   International Electrotechnical Commission, Geneva.
   — Three-transducer reciprocity calibration method (§8.2).

3. **Fink, M. (1992)**. "Time reversal of ultrasonic fields — Part I: Basic principles."
   *IEEE Transactions on Ultrasonics, Ferroelectrics and Frequency Control*,
   39(5):555–566.
   doi:10.1109/58.156174
   — Time-reversal focusing theory and proof (§8.5, Algorithm 8.3).

4. **Treeby, B.E. and Cox, B.T. (2010)**. "k-Wave: MATLAB toolbox for the simulation and
   reconstruction of photoacoustic wave fields."
   *Journal of Biomedical Optics*, 15(2):021314.
   doi:10.1117/1.3360308
   — k-Wave sensor recording, Fortran-order conventions, and PSTD implementation.

5. **Wise, E.S., Cox, B.T., Jaros, J., and Treeby, B.E. (2019)**. "Representing arbitrary
   acoustic source and sensor distributions in Fourier collocation methods."
   *Journal of the Acoustical Society of America*, 146(1):278–288.
   doi:10.1121/1.5116132
   — BLI sensor rasterization, Algorithm 1 (§8.6, sensor mask construction).

6. **Azar, L., Shi, Y., and Wooh, S.C. (2000)**. "Beam focusing behavior of linear
   phased arrays."
   *NDT and E International*, 33(3):189–198.
   doi:10.1016/S0963-8695(99)00043-2
   — 2-D array spatial Nyquist conditions for hexagonal grids (§8.3).

7. **Derode, A., Roux, P., and Fink, M. (1995)**. "Robust acoustic time reversal with
   high-order multiple scattering."
   *Physical Review Letters*, 75(23):4206–4209.
   doi:10.1103/PhysRevLett.75.4206
   — Super-resolution time reversal in random media (§8.5).

8. **Xu, M. and Wang, L.V. (2006)**. "Photoacoustic imaging in biomedicine."
   *Review of Scientific Instruments*, 77(4):041101.
   doi:10.1063/1.2195024
   — Photoacoustic forward measurement and reconstruction (§8.7).

9. **Synnevag, J.F., Austeng, A., and Holm, S. (2007)**. "Adaptive beamforming applied
   to medical ultrasound imaging."
   *IEEE Transactions on Ultrasonics, Ferroelectrics and Frequency Control*,
   54(8):1606–1613.
   doi:10.1109/TUFFC.2007.406
   — Short-lag spatial coherence and coherence-based weighting (§8.8).

10. **Pierce, A.D. (1989)**. *Acoustics: An Introduction to Its Physical Principles and
    Applications*. Acoustical Society of America, Woodbury, NY. ISBN 0-88318-612-8.
    — Euler equation derivation, plane wave impedance, Green's function reciprocity.
