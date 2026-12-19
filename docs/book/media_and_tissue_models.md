# Chapter 4 — Media and Tissue Models

**Module ownership:** `kwavers_medium`, `kwavers_medium::absorption`,
`kwavers_medium::heterogeneous`, `kwavers_medium::homogeneous`,
`kwavers_physics::acoustics`, `kwavers_physics::thermal`

---

## 4.1 Overview

Every numerical acoustic simulation depends on a medium model that maps spatial coordinates
to physical parameters: mass density $\rho_0(\mathbf{x})$, small-signal sound speed
$c_0(\mathbf{x})$, power-law absorption $\alpha_0(\mathbf{x})$, nonlinearity $B/A(\mathbf{x})$,
and thermal properties. This chapter derives the governing relations from first principles,
proves the key theorems used in kwavers' solvers, and tabulates measured values for the tissues
encountered in diagnostic and therapeutic ultrasound.

The progression follows the increasing complexity of the medium model:

1. Measured parameters and their sources (§4.2)
2. Equation of state and nonlinearity (§4.3)
3. Power-law absorption and memory effects (§4.4)
4. Causal dispersion and the fractional-Laplacian model (§4.4.3; full derivation in Foundations §1.9.3)
5. Heterogeneous media and the variable-coefficient wave equation (§4.6)
6. Thermal properties and bioheat transfer (§4.7)
7. Viscoelastic tissue model (§4.8)
8. Skull and bone acoustics (§4.9)
9. Fat layer aberration (§4.10)
10. Tissue-mimicking phantom materials (§4.11)
11. Homogeneous medium optimization in kwavers (§4.12)

---

## 4.2 Tissue Acoustic Parameters

### 4.2.1 Measurement conventions

All acoustic properties are reported at body temperature (37 °C) unless otherwise stated.
Absorption is given in the conventional unit dB cm$^{-1}$ MHz$^{-y}$ where $y$ is the
power-law exponent. To convert to SI (Np m$^{-1}$):

$$
\alpha \;[\text{Np\,m}^{-1}] = \alpha \;[\text{dB\,cm}^{-1}] \times \frac{\ln 10}{20} \times 100.
$$

The conversion factor $\ln(10)/20 \approx 0.1151$ Np/dB appears throughout this chapter.

Acoustic impedance is

$$
Z_0 = \rho_0 c_0 \quad [\text{Pa\,s\,m}^{-1} = \text{rayl}].
$$

The pressure reflection coefficient at a planar interface between media 1 and 2 at normal
incidence is

$$
R = \frac{Z_2 - Z_1}{Z_2 + Z_1}.
$$

### 4.2.2 Parameter table

The following table consolidates values from Duck (1990), Goss et al. (1978), and ICRU Report
61. The nonlinearity parameter $B/A$ is from Bjørnø (1986) and Everbach & Apfel (1995).

![Sound speed in water vs temperature](figures/ch12/fig01_sound_speed_temperature.png)

**Figure 4.1.** Sound speed in water versus temperature, computed by the Rust
`kw.water_sound_speed_temperature` binding using the Del Grosso–Mader relation; the basis
for the temperature-dependent `c₀(T)` correction in coupled thermal–acoustic runs.

**Table 4.1 — Acoustic parameters of biological tissues at 37 °C**

| Tissue           | $\rho_0$ (kg m$^{-3}$) | $c_0$ (m s$^{-1}$) | $Z_0$ (MRayl) | $\alpha_0$ (dB cm$^{-1}$ MHz$^{-y}$) | $y$  | $B/A$ |
|------------------|-------------------------|---------------------|---------------|---------------------------------------|------|-------|
| Water (20 °C)    | 998                     | 1480                | 1.48          | 0.002                                 | 2.0  | 5.0   |
| Blood            | 1060                    | 1584                | 1.68          | 0.15                                  | 1.0  | 5.5   |
| Liver            | 1070                    | 1570                | 1.68          | 0.50                                  | 1.0  | 6.75  |
| Kidney (cortex)  | 1050                    | 1560                | 1.64          | 0.50                                  | 1.0  | 6.8   |
| Fat (adipose)    | 900                     | 1450                | 1.31          | 0.48                                  | 1.0  | 10.0  |
| Cortical bone    | 1920                    | 4080                | 7.83          | 3.0                                   | 1.0  | 8.0   |
| Skin             | 1090                    | 1498                | 1.63          | 0.35                                  | 1.0  | 6.2   |
| Muscle           | 1070                    | 1580                | 1.69          | 0.13                                  | 1.0  | 7.0   |
| Brain (white)    | 1040                    | 1540                | 1.60          | 0.60                                  | 1.0  | 6.5   |
| Brain (gray)     | 1050                    | 1545                | 1.62          | 0.70                                  | 1.0  | 6.8   |

Sources: Duck (1990), ICRU Report 61 (1998), Goss et al. (1978), Szabo (1994).

These values are encoded directly in `kwavers_medium::properties::tissue` as
compile-time constants of type `TissueProperties`. The canonical definitions are, for
example:

```rust,ignore
// kwavers/src/domain/medium/properties/tissue.rs
pub const LIVER: TissueProperties = TissueProperties {
    sound_speed: SOUND_SPEED_LIVER,              // 1570 m/s
    density: DENSITY_LIVER,                      // 1070 kg/m³
    absorption_coefficient: ACOUSTIC_ABSORPTION_LIVER, // 0.5 dB/(cm·MHz)
    absorption_exponent:    1.0,
    nonlinearity_parameter: B_OVER_A_LIVER,      // 6.75
    ..
};
```

The module also exposes `WATER`, `BLOOD`, `BRAIN_WHITE_MATTER`, `BRAIN_GRAY_MATTER`,
`SKULL`, `KIDNEY_CORTEX`, `FAT`, `MUSCLE`, and `CSF`.

![Acoustic impedance by tissue](figures/ch12/fig02_impedance_bar.png)

**Figure 4.2.** Acoustic impedance Z₀ = ρ₀c₀ across tissues, with soft-tissue values
computed through Rust `kw.tissue_properties`; the large tissue–bone and tissue–air
mismatches drive the reflections of §4.2.1.

---

## 4.3 Equation of State for Biological Tissue

### 4.3.1 Adiabatic equation of state

For an acoustic medium the full equation of state relates the instantaneous pressure $p$ to
the instantaneous mass density $\rho$. Expanding about the ambient state
$(\rho_0, p_0)$:

$$
p - p_0 = A \left(\frac{\rho - \rho_0}{\rho_0}\right)
           + \frac{B}{2!} \left(\frac{\rho - \rho_0}{\rho_0}\right)^2
           + \frac{C}{3!} \left(\frac{\rho - \rho_0}{\rho_0}\right)^3 + \cdots
$$

where

$$
A = \rho_0 \left.\frac{\partial p}{\partial \rho}\right|_{\rho_0,s}
  = \rho_0 c_0^2,
\qquad
B = \rho_0^2 \left.\frac{\partial^2 p}{\partial \rho^2}\right|_{\rho_0,s}.
$$

Retaining the first two terms:

$$
\boxed{
p - p_0 = \rho_0 c_0^2 \left(\frac{\rho - \rho_0}{\rho_0}\right)
           + \frac{\rho_0 c_0^2}{2} \frac{B}{A}
             \left(\frac{\rho - \rho_0}{\rho_0}\right)^2 .
}
$$

Equivalently, with $\varrho = \rho - \rho_0$:

$$
p = c_0^2 \varrho + \frac{c_0^2}{2\rho_0}\frac{B}{A}\varrho^2.
$$

### 4.3.2 Physical origin of B/A

**Theorem 4.1 (B/A from adiabatic compressibility).** The nonlinearity parameter is

$$
\frac{B}{A} = 2\rho_0 c_0 \left.\frac{\partial c}{\partial p}\right|_s
             = \frac{\rho_0}{c_0^2}
               \left.\frac{\partial^2 p / \partial \rho^2}{\partial p / \partial \rho}\right|_s .
$$

*Proof.* By definition $c^2 = (\partial p/\partial\rho)_s$. Differentiating with respect to
$\rho$ at constant entropy:

$$
2c \frac{\partial c}{\partial \rho}\bigg|_s
= \frac{\partial^2 p}{\partial \rho^2}\bigg|_s
= \frac{B}{\rho_0^2 / \rho_0} = \frac{B}{\rho_0}.
$$

Hence $B = 2\rho_0 c \,(\partial c/\partial \rho)_s$. Using the chain rule
$(\partial c/\partial\rho)_s = (\partial c/\partial p)_s \cdot (\partial p/\partial\rho)_s
= c_0^2 (\partial c/\partial p)_s$:

$$
B = 2\rho_0 c_0 \cdot c_0^2 \left.\frac{\partial c}{\partial p}\right|_s.
$$

Dividing by $A = \rho_0 c_0^2$ gives the stated result. $\square$

### 4.3.3 Representative B/A values

The measured values in Table 4.1 reflect the molecular structure of the tissue:

- **Water** ($B/A \approx 5.0$): hydrogen-bonded network; intermediate compressibility change.
- **Blood** ($B/A \approx 5.5$): aqueous with dissolved proteins; close to water.
- **Liver** ($B/A \approx 6.5$): protein-rich cytoplasm raises nonlinearity above blood.
- **Fat** ($B/A \approx 10.0$): hydrocarbon chains with high intrinsic compressibility;
  among the highest measured values for soft tissue. The large $B/A$ of fat is the principal
  cause of harmonic generation artifacts in subcutaneous layers.
- **Bone** ($B/A \approx 8.0$): mineral matrix reduces compressibility; nonlinearity
  reflects the mixed mineral–protein structure.

> **Reference-data note.** These chapter values follow Bjørnø (1986) / Everbach &
> Apfel (1995); the simulation constants in `kwavers_core::constants::tissue_acoustics`
> (and the Ch3 §3.1.2 table) follow Law (1985) / Sehgal (1984) for several tissues
> (e.g. blood $6.1$, fat $9.6$). $B/A$ is genuinely source- and
> temperature-dependent; these differences are within the literature spread, not
> errors. A single-source reconciliation across chapters and constants is tracked
> as a separate data-curation task.

The nonlinearity parameter is stored per voxel in `HomogeneousMedium::nonlinearity` and in
the per-voxel `nonlinearity_cache: Array3<f64>` field, so that the PSTD solver can apply the
correct second-order correction at every grid point without per-call allocation.

![Nonlinearity parameter B/A by tissue](figures/ch12/fig03_ba_parameter.png)

**Figure 4.3.** Nonlinearity parameter B/A by tissue from the Rust `kw.ba_parameter`
binding; fat's high B/A ≈ 10 makes subcutaneous layers a dominant source of harmonic
generation.

---

## 4.4 Power-Law Absorption Model

### 4.4.1 Empirical law

Szabo (1994) and Goss et al. (1978) establish that the plane-wave amplitude absorption
coefficient of most biological tissues follows a power law in frequency:

$$
\alpha(f) = \alpha_0 |f|^y \quad [\text{Np\,m}^{-1}],
$$

with $f$ in Hz and $\alpha_0$ a tissue-specific constant. In the conventional unit
dB cm$^{-1}$ MHz$^{-y}$, Eq.~(4.4) becomes

$$
\alpha_{\text{dB}}(f) = \alpha_0^{(\text{dB})} \left(\frac{f}{1\,\text{MHz}}\right)^y
\quad [\text{dB\,cm}^{-1}].
$$

Typical values: water $y = 2$, soft tissue $y \approx 1.0$–$1.5$, bone $y \approx 1.0$.

The kwavers implementation is `kwavers_medium::absorption::power_law::PowerLawAbsorption`:

```rust,ignore
// PowerLawAbsorption::absorption_at_frequency
pub fn absorption_at_frequency(&self, frequency: f64) -> f64 {
    let f_mhz = frequency / 1e6;
    let alpha_db = self.alpha_0 * f_mhz.powf(self.y);
    alpha_db * DB_TO_NP * 100.0   // convert dB/cm → Np/m
}
```

### 4.4.2 Viscous loss and the y = 2 case

**Theorem 4.2 (Pure viscous loss implies y = 2).** A Newtonian viscous fluid with a
single relaxation time $\tau$ produces absorption $\alpha \propto \omega^2$ at low
frequencies ($\omega\tau \ll 1$).

*Proof.* The complex wave number in a relaxing fluid is (Stokes 1845):

$$
k(\omega) = \frac{\omega}{c_0} \sqrt{\frac{1}{1 + \mathrm{i}\omega\tau}} .
$$

Expanding for $|\omega\tau| \ll 1$:

$$
k(\omega) \approx \frac{\omega}{c_0}
  \left(1 - \frac{\mathrm{i}\omega\tau}{2} - \frac{(\omega\tau)^2}{8} + \cdots\right).
$$

The absorption (imaginary part of $k$) is

$$
\alpha(\omega) = \Im[k(\omega)] = \frac{\omega^2 \tau}{2 c_0} + O(\omega^4\tau^3).
$$

Hence $\alpha \propto \omega^2$, i.e., $y = 2$. $\square$

For multiple relaxation processes with a distribution of relaxation times $G(\tau)$, the
resulting absorption is

$$
\alpha(\omega) = \frac{\omega^2}{2c_0} \int_0^\infty \frac{G(\tau)}{1 + \omega^2\tau^2}\,\mathrm{d}\tau.
$$

When $G(\tau) \propto \tau^{y-2}$ (a power-law distribution of relaxation times), this
integral evaluates (via Mellin transform) to $\alpha \propto \omega^y$ with $0 < y < 2$.

**Corollary 4.1 (y < 2 implies memory effects).** Any power-law exponent $y < 2$ requires
a distribution of relaxation times; the medium carries memory of its acoustic history. This
is the physical mechanism encoded by the fractional-derivative operators of §4.4.3
(full treatment in Foundations §1.9.3).

`kwavers_physics::acoustics::mechanics::RelaxationAbsorption` evaluates the discrete
spectrum `α(ω) = (ω²/2c₀) Σ_l w_l τ_l/(1+ω²τ_l²)` and its local exponent
`y(ω) = d\ln α/d\ln ω` exactly. The PSTD `AbsorptionMode::MultiRelaxation`/`Causal` modes
realize a relaxation spectrum through the validated §4.4.3 fractional-Laplacian path at the
medium drive frequency `ω_ref`: `(α(ω_ref), y(ω_ref))` set the equivalent power-law prefactor
(the same `np_m_to_power_law_db_cm` realization used for resonant bubble-cloud absorption).
The realization is exact at `ω_ref` and follows `f^{y(ω_ref)}` off-frequency; the exponent is
kept clear of the `y = 1` dispersion singularity.

### 4.4.3 Causal dispersion and the fractional-Laplacian model

Causality links this absorption to a specific phase-velocity dispersion (Kramers–Kronig),
and Treeby & Cox (2010) cast the causal power-law absorbing equations exactly in terms of
two **fractional-Laplacian** operators $(-\nabla^2)^s$ (Fourier symbol $|\mathbf k|^{2s}$),
with absorption coefficient $\tau = -2\alpha_0 c_0^{y-1}$ and dispersion coefficient
$\eta = 2\alpha_0 c_0^{y}\tan(\pi y/2)$. The $\tan(\pi y/2)$ factor vanishes at $y = 2$
(viscothermal media — e.g. water — are exactly non-dispersive) and diverges at $y = 1$; there
the solver omits dispersion (`PowerLawDispersion::Omitted`, k-Wave's `no_dispersion`), and
soft tissue shows negligible MHz-band dispersion anyway. The full
operator form, the power-law correspondence proof, and the k-space evaluation are derived
in **Foundations §1.9.3 (Theorem 1.7)** — the canonical home for the absorption model — so
they are not repeated here.

kwavers implements the power law in
`kwavers_medium::absorption::power_law::PowerLawAbsorption` and applies the
fractional-Laplacian correction on the **pressure side** of the equation of state,
$p \mathrel{+}= c_0^2\bigl(\tau\,\mathcal{L}_1[\rho_0\nabla\!\cdot\!\mathbf u]
- \eta\,\mathcal{L}_2[\rho]\bigr)$ with $\mathcal{L}_1 = (-\nabla^2)^{(y-2)/2}$ and
$\mathcal{L}_2 = (-\nabla^2)^{(y-1)/2}$, in
`kwavers_solver::forward::pstd::physics::absorption` (the same $\tau$, $\eta$ as above).

![Power-law absorption and fractional-Laplacian fit](figures/ch12/fig04_fractional_absorption.png)

**Figure 4.4.** Power-law absorption α(f) = α₀fʸ from the Rust
`kw.power_law_attenuation_np_m` binding, matching the fractional-Laplacian operator used
in the PSTD solver (§4.4.3).

---

## 4.5 CT-Derived Acoustic Media: Hounsfield Unit Mapping

Patient-specific simulations — transcranial focusing, skull aberration correction, abdominal
HIFU planning — start from a clinical CT volume, not a hand-built phantom. A CT scanner reports
each voxel as a **Hounsfield Unit** (HU), a normalized X-ray attenuation
$\text{HU} = 1000\,(\mu - \mu_{\text{water}})/(\mu_{\text{water}} - \mu_{\text{air}})$, so that
water $= 0$ HU and air $= -1000$ HU by definition. To drive a wave solver, every voxel HU must
be mapped to the three acoustic fields the variable-coefficient equation (§4.6) consumes: mass
density $\rho_0$, sound speed $c_0$, and power-law absorption $\alpha_0$. This section is the
canonical home for that mapping; §4.9 covers the *physics* of bone, this section covers
*reconstructing the medium from imaging*.

### 4.5.1 A convention warning: HU vs. CT-number

Two scalings appear in the literature and in kwavers, and conflating them shifts every density
by ~1000 kg m⁻³:

- **Standard HU** — water $= 0$, air $= -1000$, cortical bone $\approx +1000$ to $+2000$.
  Schneider (1996), Marsac (2017), Aubry (2003), and the bone-volume-fraction model all use this.
- **CT-number ($\text{HU} + 1000$)** — water $\approx 1000$, used by k-wave's `hounsfield2density`
  so that the piecewise breakpoints land at 930/1098/1260. kwavers' `HounsfieldUnits` mirrors
  this for bit-level k-wave parity.

kwavers keeps both because each serves a distinct consumer; a CT volume must be matched to the
model expecting its convention before mapping. The discontinuity-free k-wave fit and the
linear/bone-fraction models below are *not* interchangeable input scalings.

### 4.5.2 Soft-tissue piecewise fit (Mast 2000 / k-wave parity)

For full-range soft-tissue work, kwavers uses k-wave-python's four-segment linear fit to
experimental CT density data (CT-number convention):

$$
\rho(\text{HU}) =
\begin{cases}
1.025793\,\text{HU} - 5.680404, & \text{HU} < 930, \\
0.908271\,\text{HU} + 103.615, & 930 \le \text{HU} \le 1098, \\
0.510837\,\text{HU} + 539.998, & 1098 < \text{HU} < 1260, \\
0.662537\,\text{HU} + 348.856, & \text{HU} \ge 1260.
\end{cases}
$$

The segments are **C⁰-continuous** at all three breakpoints (verified to $<10^{-3}$ kg m⁻³ in
the unit tests). Sound speed follows the Mast (2000) affine density relation
$c = (\rho + 349)/0.893$, and impedance is $Z = \rho c$. At the water anchor (HU = 1000) this
yields $\rho \approx 1011.9$ kg m⁻³ and $c \approx 1524$ m s⁻¹.

```rust,ignore
use kwavers_core::constants::hounsfield::HounsfieldUnits;

let rho = HounsfieldUnits::to_density(1300.0);     // cortical bone ≈ 1210 kg/m³
let c   = HounsfieldUnits::to_sound_speed(1300.0); // ≈ 1746 m/s
let z   = HounsfieldUnits::to_impedance(1300.0);   // ρc
```

`HounsfieldUnits` lives in `kwavers-core` as the constants SSOT; `classify_tissue` returns the
coarse tissue label (Air/Fat/Water/Soft Tissue/Muscle/Liver/Trabecular/Cortical Bone).

### 4.5.3 Two standard-HU calibrations

kwavers keeps two standard-HU maps. They share the water anchor and the dry-air
plateau, and they diverge above fat. `CtMediumBuilder::new` uses the Schneider
map. Skull analysis, `CTImageLoader`, and `CtMediumBuilder::with_cranial_profile`
use the bounded cranial profile.

#### Schneider tissue and bone — `HuAcousticModel`

`HuAcousticModel::default` is the scanner-configurable fit. Every coefficient is
a public field. Evaluate it with `density`, `sound_speed`, `absorption`,
`power_law_exponent`, and `nonlinearity`, each taking a plain `f64` HU.
`StandardHu` and `properties` belong to `CranialHuProfile`, below.

Density and sound speed are continuous and piecewise. At and below the air
anchor (HU −950) the voxel is dry air: ρ = 1.204 kg m⁻³ and c = 343 m s⁻¹.
From that anchor to the fat anchor (HU −100) both fields are linear and meet
the Schneider values ρ = 904 kg m⁻³ and c = 1450 m s⁻¹. At and above the fat
anchor the Schneider slopes resume,

$$
\rho = 1000 + 0.96\,\text{HU}\ \text{kg m}^{-3},
$$

$$
c =
\begin{cases}
1500 + 0.50\,\text{HU}\ \text{m s}^{-1}, & \text{HU} < 0, \\
1500 + 0.76\,\text{HU}\ \text{m s}^{-1}, & \text{HU} \ge 0.
\end{cases}
$$

HU 0 is water (1000 kg m⁻³, 1500 m s⁻¹). HU 1000 is ρ = 1960 kg m⁻³ and
c = 2260 m s⁻¹. HU −1000 on this default is the air plateau, so a normal
water/air interface transmits about 0.11% of the incident intensity. Move
`air_hu` and `fat_hu` for a scanner-specific gas cutoff; the reference
ordering is `air_hu < fat_hu < 0`, which leaves the water kink on the
Schneider line.

Absorption is a separate Aubry bone-fraction blend,
φ = clamp(HU / `cortical_hu`, 0, 1), from 0.5 dB cm⁻¹ MHz⁻ʸ in soft tissue to
8 dB cm⁻¹ MHz⁻ʸ in cortical bone (`cortical_hu` = 1000). The air segment does
not change α₀, y, or B/A, so an air voxel on this map still carries the
soft-tissue loss. The absorbed share of that loss is
`absorption_fraction(HU)`. A Kosciessa bracket (`hu_model_for_bracket`) replaces
the absorption, absorption-fraction, and thermal endpoints and leaves density
and sound speed, air segment included, on this default.

```rust,ignore
use kwavers_core::constants::hu_mapping::HuAcousticModel;

let model = HuAcousticModel::default();
let rho_air = model.density(-1000.0); // 1.204 kg/m³
let c_air = model.sound_speed(-1000.0); // 343 m/s
let rho_bone = model.density(1000.0); // 1960 kg/m³
let _fraction = model.absorption_fraction(500.0);
```

#### Bounded cranial profile — `CranialHuProfile`

`CranialHuProfile` is the piecewise gas/fat/water/cortical profile. Its default
anchors are:

| Standard HU | Density (kg/m³) | Longitudinal speed (m/s) |
|---:|---:|---:|
| −950 and below | 1.204 | 343 |
| −100 | 904 | 1450 |
| 0 | 1000 | 1500 |
| 1500 and above | 2100 | 2900 |

The gas cutoff, the transition to fat, and the cortical HU are modeling
choices, distinct from a measured lung calibration. The positive-HU segment is
an Aubry-type bounded mixture (Aubry et al., 2003, DOI: 10.1121/1.1529663).
Scanner and reconstruction dependence is documented by Webb et al. (2018,
https://pmc.ncbi.nlm.nih.gov/articles/PMC6118210/). The stored reference loss
is effective propagation loss; heat deposition uses the attenuation-weighted
share of that same loss (§4.5.5). The air anchor is lossless. That is an
interface-test approximation. B/A there is γ − 1 = 0.4 for an ideal diatomic gas.

`StandardHu` is `kwavers_core::constants::hu_mapping::StandardHu`. The workspace
pins aequitas 0.5.0. Build a scanner-specific profile with `CranialHuProfile::new`
and four validated anchors; the third anchor is fixed at HU 0. Read a voxel
with `properties` or `properties_from_hu`. `points` returns the anchors.

```rust,ignore
use kwavers_core::constants::hu_mapping::{CranialHuProfile, StandardHu};

let model = CranialHuProfile::default();
let hu = StandardHu::try_from_hu(-1000.0).expect("finite");
let properties = model.properties(hu).expect("covered");
let _impedance = properties.impedance();
let _scanner = CranialHuProfile::new(*model.points()).expect("valid anchors");
```

Keep the shifted k-Wave numerical convention (`HounsfieldUnits`, §4.5.2)
separate. Clinical use still needs acquisition-specific calibration, explicit
material segmentation, and a wave-solver comparison.

### 4.5.4 Bone-volume-fraction mixing (Aubry / Hill)

The most physically grounded route treats a CT voxel as a water–bone mixture with bone volume
fraction $\phi(\text{HU}) = \text{clamp}\!\big((\text{HU} - \text{HU}_{\text{water}})/
(\text{HU}_{\text{cortical}} - \text{HU}_{\text{water}}),\,0,\,1\big)$ (standard HU,
$\text{HU}_{\text{water}}=0$, $\text{HU}_{\text{cortical}}=1000$). Density follows the **Voigt
(volume-average) rule** and the effective modulus the **Hill average** of the Voigt and Reuss
bounds:

$$
\rho_{\text{eff}} = \phi\,\rho_{\text{bone}} + (1-\phi)\,\rho_{\text{water}}, \qquad
K_{\text{H}} = \tfrac12\!\left(K_V + K_R\right), \quad
K_V = \phi K_b + (1-\phi)K_w, \;\;
K_R = \left(\tfrac{\phi}{K_b} + \tfrac{1-\phi}{K_w}\right)^{-1},
$$

with $c_{\text{eff}} = \sqrt{K_{\text{H}}/\rho_{\text{eff}}}$ and linearly mixed attenuation at
the 1 MHz reference frequency,
$\alpha_{\text{eff}} = \phi\,\alpha_{\text{bone}} + (1-\phi)\,\alpha_{\text{water}}$. Because the
Hill modulus is bounded above by the Voigt modulus, $c_{\text{eff}}$ never exceeds the
Voigt-modulus speed (a property the test suite asserts across $\phi$). The pure-water limit
($\phi=0$) recovers $c_{\text{water}}$ and the pure-cortical limit ($\phi=1$) recovers
$c_{\text{bone}}$ exactly.

```rust,ignore
use kwavers_physics::acoustics::skull::{AcousticSkullProperties, HeterogeneousSkull};

// ct: Array3<f64> of standard-HU voxels → density/sound_speed/attenuation grids
let bone = AcousticSkullProperties::cortical();
let skull = HeterogeneousSkull::from_ct_hill(&ct, &bone)?;
// skull.density, skull.sound_speed, skull.attenuation feed the heterogeneous medium (§4.6.4)
```

`from_ct_hill` (Hill-averaged) and `from_ct` (`CranialHuProfile`, §4.5.3) both live in
`kwavers_physics::acoustics::skull::heterogeneous`; the produced fields route directly into the
heterogeneous medium of §4.6.4. CT volumes are ingested from NIfTI by
`kwavers_imaging::medical::CTImageLoader` (ritk-backed).

### 4.5.5 Complete simulation medium — `CtMediumBuilder`

The mappings above produce property *arrays*; a forward simulation needs a `Medium` (§4.6.3).
`HeterogeneousSkull`/`from_ct` give ρ, c, and α₀, but a *complete* acoustic medium also varies the
power-law **exponent** $y$ and the **nonlinearity** $B/A$ by tissue — soft tissue absorbs as
$f^{1.1}$ (Duck 1990) while skull absorbs roughly as $f^{1.0}$ (Connor & Hynynen 2002), and $B/A$
rises from ≈ 6.5 (soft tissue) to ≈ 8 (bone). `HuAcousticModel` therefore also exposes
`power_law_exponent(HU)` and `nonlinearity(HU)`, both blended soft → cortical by bone fraction.
`CranialHuProfile` exposes the same two scalars from its own anchors.

`kwavers_medium::CtMediumBuilder` assembles all of this into a
solver-ready `HeterogeneousMedium`: it maps **every** acoustic field — density, sound speed,
absorption prefactor α₀, exponent $y$, and $B/A$ — per voxel from HU, and broadcasts the
non-acoustic fields (thermal, optical, bubble, elastic, viscous) from a homogeneous background.

```rust,ignore
use kwavers_medium::CtMediumBuilder;

// ct: Array3<f64> of standard-HU voxels, grid: simulation Grid
let medium = CtMediumBuilder::new(&ct, &grid).build()?;   // -> HeterogeneousMedium (impl Medium)
// .with_model(custom_calibration), .with_cranial_profile(profile), and
// .with_background(HomogeneousMedium::tissue(&grid)) override defaults
```

`new` stores the Schneider map of §4.5.3, so HU −1000 is air (1.204 kg m⁻³,
343 m s⁻¹). `with_cranial_profile` replaces density, sound speed, reference
loss, exponent, and B/A with that profile. In both cases the absorption
fraction is the attenuation-weighted share of the loss just stored:
α_abs(φ) = (1−φ) α_soft f_soft + φ α_bone f_bone, and the voxel fraction is
α_abs/α. Heat then uses fraction · α_stored. The endpoint shares f_soft and
f_bone stay on `HuAcousticModel`, which is where a Kosciessa bracket writes
them. Thermal conductivity and specific heat follow that same model.

The result drives PSTD/FDTD directly: the absorption operator reads the per-voxel α₀ and $y$, so
bone and soft tissue attenuate with their own frequency dependence rather than a single global
exponent. The medium is validated against the grid before return.

**Beyond k-Wave — spatially-varying exponent.** The fractional-Laplacian absorption term
(Treeby & Cox 2010) applies the spectral symbols $|k|^{y-2}$ and $|k|^{y-1}$, which depend on $y$;
a single FFT-domain operator can therefore represent only one global exponent, and k-Wave (like
the uniform path here) fixes one $y$ for the whole domain. kwavers adds a **stratified**
operator: the distinct exponents present are represented as a small set of strata
$y_0<\dots<y_{M-1}$ (capped at `MAX_STRATA`, an `MAX_STRATA`-point linspace for a continuum), each
with its own spectral symbol, and every voxel is blended between its two bracketing strata by a
partition-of-unity weight. This is *exact* wherever $y(x)$ equals a stratum exponent — every
distinct tissue exponent — and bounds the error by the convexity of $s\mapsto|k|^s$ over one bin
elsewhere. It engages only when $y(x)$ is genuinely non-uniform (lossless and single-exponent
media keep the cheaper one-symbol path), shares one forward FFT across strata, and stores a
compact per-voxel `(index, weight)` rather than $M$ masks — so a CT body model with both soft
tissue ($y\approx1.1$) and bone ($y\approx1.0$) is resolved with each tissue's true power law. A
differential test confirms the stratified result reproduces, per tissue region, the single-exponent
operator built with that region's $y$ to FFT round-off.

### 4.5.6 Choosing a model

- **Full forward simulation, tissue-varying (default)** → `CtMediumBuilder` (§4.5.5) — complete
  ρ, c, α₀, $y$, $B/A$ medium, scanner-configurable.
- **Property arrays, Schneider tissue/bone with the air segment** → `HuAcousticModel` (§4.5.3).
- **Property arrays, bounded cranial anchors** → `CranialHuProfile` / `from_ct` (§4.5.3).
- **Soft-tissue / abdominal, k-wave cross-validation** → `HounsfieldUnits` (§4.5.2, CT-number).
- **Transcranial skull with diplöe gradient (porous mixing)** → `from_ct_hill` BVF + Hill (§4.5.4).

All paths are reference-backed and unit-tested against published anchors; none collapses distinct
tissues to a single hardcoded density.

---

## 4.6 Heterogeneous Media

### 4.6.1 Variable-coefficient wave equation

When the medium parameters vary in space, the linearized Euler equations:

$$
\rho_0(\mathbf{x}) \frac{\partial \mathbf{u}}{\partial t} = -\nabla p ,
\qquad
\frac{\partial p}{\partial t} = -\rho_0(\mathbf{x}) c_0^2(\mathbf{x}) \nabla \cdot \mathbf{u},
$$

can be combined into the single scalar equation

$$
\boxed{
\frac{1}{\rho_0(\mathbf{x})\,c_0^2(\mathbf{x})} \frac{\partial^2 p}{\partial t^2}
- \nabla \cdot \!\left(\frac{1}{\rho_0(\mathbf{x})} \nabla p\right) = S(\mathbf{x},t).
}
\tag{4.HWE}
$$

**Theorem 4.4 (Correctness of Eq.~(4.HWE) for heterogeneous media).** Equation (4.HWE) is
the unique second-order wave equation derivable from the linearized Euler and continuity
equations when $\rho_0$ and $c_0$ vary smoothly in space.

*Proof.* Start from the two first-order equations above: the momentum equation

$$
\rho_0 \frac{\partial \mathbf{u}}{\partial t} = -\nabla p
\quad\Longrightarrow\quad
\frac{\partial \mathbf{u}}{\partial t} = -\frac{1}{\rho_0}\nabla p,
\tag{M}
$$

and the pressure relation (linearized state + mass conservation), which keeps the
spatially varying stiffness $\rho_0 c_0^2$ together,

$$
\frac{\partial p}{\partial t} = -\rho_0 c_0^2\, \nabla \cdot \mathbf{u}.
\tag{P}
$$

Differentiate (P) in time (with $\rho_0$, $c_0$ time-independent) and substitute (M):

$$
\frac{\partial^2 p}{\partial t^2}
= -\rho_0 c_0^2\, \nabla \cdot \frac{\partial \mathbf{u}}{\partial t}
= -\rho_0 c_0^2\, \nabla \cdot \!\left(-\frac{1}{\rho_0}\nabla p\right)
= \rho_0 c_0^2\, \nabla \cdot \!\left(\frac{1}{\rho_0}\nabla p\right).
$$

Dividing by $\rho_0 c_0^2$ and adding the source $S$ gives Eq.~(4.HWE). The key is
to keep $\rho_0 c_0^2$ inside (P) rather than splitting it via $p = c_0^2\varrho$,
which would instead absorb the density into the spatial operator and yield the
*constant*-density form $c_0^{-2}\partial_{tt}p - \nabla^2 p = 0$. The spatial
operator $\nabla\!\cdot\!(\rho_0^{-1}\nabla\,\cdot\,)$ is self-adjoint, so (4.HWE)
is the symmetric form used by the time-reversal and FWI adjoint solvers (Plessix
2006). $\square$

### 4.6.2 Comparison with the scalar Laplacian form

The simpler form $c_0^{-2} \partial_{tt} p - \nabla^2 p = S$ is only correct when
$\rho_0$ is constant. In heterogeneous tissue, using the scalar Laplacian instead of
$\nabla \cdot (1/\rho_0 \,\nabla p)$ introduces a spurious force:

$$
\nabla^2 p - \nabla \cdot \!\left(\frac{1}{\rho_0}\nabla p\right)
= \nabla\!\left(\frac{1}{\rho_0}\right) \cdot \nabla p
= -\frac{\nabla\rho_0}{\rho_0^2} \cdot \nabla p,
$$

which vanishes only when $\nabla\rho_0 = \mathbf{0}$. For a fat–muscle interface where
$\Delta\rho_0 \approx 170$ kg m$^{-3}$ over $\sim 1$ mm, the error is on the order of

$$
\left|\frac{\nabla\rho_0}{\rho_0^2} \cdot \nabla p\right|
\approx \frac{170}{(1000)^2 \times 10^{-3}} |\nabla p|
= 170 |\nabla p|,
$$

an $O(10\%)$ correction to the wave operator at 1 MHz.

### 4.6.3 kwavers implementation

Spatial heterogeneity is managed by `kwavers_medium::heterogeneous::HeterogeneousMedium`.
Properties are stored as `Array3<f64>` voxel grids and accessed through the
`HeterogeneousAcousticProperties` trait:

```rust,ignore
// kwavers/src/domain/medium/heterogeneous/traits/acoustic/properties.rs
pub trait HeterogeneousAcousticProperties {
    fn sound_speed_map(&self) -> &Array3<f64>;
    fn density_map(&self)     -> &Array3<f64>;
    fn absorption_map(&self)  -> &Array3<f64>;
    fn nonlinearity_map(&self)-> &Array3<f64>;
}
```

The solver evaluates the density-weighted divergence $\nabla \cdot (1/\rho_0 \,\nabla p)$
by staggered-grid finite differences with spatially varying $1/\rho_0$ co-located at the
half-integer grid nodes (see `kwavers_solver::forward::pstd::implementation`).

---

## 4.7 Thermal Properties and Bioheat Transfer

### 4.7.1 Pennes bioheat equation

Pennes (1948) proposed the continuum energy balance for perfused tissue:

$$
\rho_t c_t \frac{\partial T}{\partial t}
= \nabla \cdot (k_t \nabla T)
  - \rho_b c_b \omega_b (T - T_b)
  + Q_{\text{met}}
  + Q,
\tag{4.PHE}
$$

where the symbols are defined in Table 4.2 and $Q$ is the acoustic power deposition rate.

**Table 4.2 — Pennes bioheat equation parameters**

| Symbol          | Meaning                                  | Typical soft tissue value              |
|-----------------|------------------------------------------|----------------------------------------|
| $\rho_t$        | Tissue density                           | 1050 kg m$^{-3}$                       |
| $c_t$           | Tissue specific heat capacity            | 3600 J kg$^{-1}$ K$^{-1}$             |
| $k_t$           | Tissue thermal conductivity              | 0.50 W m$^{-1}$ K$^{-1}$              |
| $\omega_b$      | Blood perfusion rate                     | 0.003 s$^{-1}$ (= 3 mL/100 g/min)     |
| $\rho_b c_b$    | Blood volumetric heat capacity           | $3.85 \times 10^6$ J m$^{-3}$ K$^{-1}$|
| $T_b$           | Arterial blood temperature               | 37 °C                                  |
| $Q_{\text{met}}$| Metabolic heat generation                | 0–1.2 W kg$^{-1}$                      |
| $Q$             | Acoustic heat source                     | $2\alpha I$ (W m$^{-3}$)               |

### 4.7.2 Acoustic heat source

For a plane wave of intensity $I$ (W m$^{-2}$) in a medium with absorption $\alpha$ (Np m$^{-1}$),
the volumetric heat deposition rate is

$$
Q = 2\alpha I \quad [\text{W\,m}^{-3}].
\tag{4.Q}
$$

*Derivation.* The intensity decays as $I(x) = I_0 e^{-2\alpha x}$ (factor 2 because intensity is
proportional to pressure squared and absorption is defined for pressure amplitude). The power
removed per unit volume is $-dI/dx = 2\alpha I$, all of which becomes heat in a purely absorbing
medium.

### 4.7.3 Steady-state temperature rise

In the absence of perfusion and metabolic heat, the steady-state Pennes equation reduces to

$$
\nabla^2 T = -\frac{Q}{k_t}.
$$

For a focused beam with Gaussian cross-section (radius $\sigma$, axial length $L$, total
power $W$), the on-axis temperature rise at the focus is approximately

$$
\Delta T_{\text{focus}}
\approx \frac{2\alpha W}{4\pi k_t}
  \ln\!\left(\frac{L}{\sigma}\right),
$$

(derived by integration of Green's function for the 3D Laplacian over the focal volume).
For $\alpha = 0.5$ Np/m, $W = 1$ W, $k_t = 0.5$ W m$^{-1}$ K$^{-1}$, $L/\sigma = 10$:
$\Delta T \approx 0.73$ K per watt of input power.

### 4.7.4 Thermal diffusivity and time constant

The thermal diffusion time across a lesion of radius $r$ is

$$
\tau_{\text{diff}} = \frac{r^2}{\kappa_t}, \qquad
\kappa_t = \frac{k_t}{\rho_t c_t}.
$$

For soft tissue: $\kappa_t = 0.5/(1050 \times 3600) = 1.32 \times 10^{-7}$ m$^2$ s$^{-1}$.
A 5 mm lesion ($r = 2.5 \times 10^{-3}$ m) has $\tau_{\text{diff}} \approx 47$ s, much
longer than a typical HIFU sonication ($\sim$5–30 s), justifying the adiabatic approximation
during sonication.

The thermal properties are stored in
`kwavers_medium::thermal::ThermalProperties` and per-voxel in
`HeterogeneousMedium` through the `HeterogeneousThermalProperties` trait
(`kwavers_medium::heterogeneous::traits::thermal`).

![Pennes bioheat temperature profile](figures/ch12/fig05_bioheat.png)

**Figure 4.5.** Pennes bioheat steady-state temperature rise through a uniformly heated
tissue slab, computed by Rust `kw.pennes_steady_state_temperature_profile`; the profile
shows the balance of acoustic heating, thermal conduction, and blood perfusion (§4.7).

---

## 4.8 Viscoelastic Tissue Model

### 4.8.1 Voigt model

The simplest viscoelastic model combines an elastic modulus $E$ (Pa) in parallel with a
viscous dashpot $\eta$ (Pa·s). The complex modulus is

$$
E^*(\omega) = E + \mathrm{i}\omega\eta.
$$

For a compressional wave in such a medium the complex wave number is

$$
k^*(\omega) = \omega\sqrt{\frac{\rho_0}{E^*(\omega)}}
= \omega\sqrt{\frac{\rho_0}{E + \mathrm{i}\omega\eta}}.
$$

**Theorem 4.5 (Phase velocity and absorption from the Voigt model).**
For the Voigt model:

$$
c(\omega) = \frac{\omega}{\text{Re}\,k^*(\omega)}
= c_0\,\frac{\bigl(1 + (\omega\tau)^2\bigr)^{1/4}}{\cos\!\bigl(\tfrac{1}{2}\arctan\omega\tau\bigr)}
\approx c_0 \left[1 + \tfrac{3}{8}(\omega\tau)^2\right]
\quad (\omega\tau \ll 1),
$$

$$
\alpha(\omega) = -\,\text{Im}[k^*(\omega)]
\approx \frac{\omega^2\tau}{2c_0}
\quad (\omega\tau \ll 1),
$$

where $\tau = \eta/E$ and $c_0 = \sqrt{E/\rho_0}$. (We use the
$e^{+\mathrm{i}\omega t}$ convention, so $E^* = E(1+\mathrm{i}\omega\tau)$ has a
positive loss modulus $E'' = \omega\eta$ — §4.8.2 — and a forward wave
$\propto e^{\mathrm{i}(\omega t - k^* x)}$ decays when $\text{Im}\,k^* < 0$;
hence the absorption is $\alpha = -\text{Im}\,k^*$.)

*Proof.* Write $E^* = E(1 + \mathrm{i}\omega\tau)$. Then

$$
k^* = \frac{\omega}{c_0}(1 + \mathrm{i}\omega\tau)^{-1/2}.
$$

Expand $(1 + \mathrm{i}\omega\tau)^{-1/2} = 1 - \frac{\mathrm{i}\omega\tau}{2}
- \frac{3(\omega\tau)^2}{8} + \cdots$ (binomial series, coefficient $\binom{-1/2}{2}=3/8$):

$$
k^* \approx \frac{\omega}{c_0}
\left(1 - \frac{3(\omega\tau)^2}{8}\right)
- \mathrm{i}\frac{\omega^2\tau}{2c_0}.
$$

Taking the real part gives $c(\omega) = \omega/\text{Re}\,k^*$ and the negative
imaginary part gives the absorption $\alpha = -\text{Im}\,k^* \approx
\omega^2\tau/(2c_0) > 0$. $\square$

### 4.8.2 Storage and loss moduli

The dynamic mechanical analysis convention writes $E^* = E' + \mathrm{i}E''$
with $E' = E$ (storage) and $E'' = \omega\eta$ (loss). The loss tangent is

$$
\tan\delta(\omega) = \frac{E''}{E'} = \omega\tau.
$$

For soft tissue at 1 MHz: measured $\alpha \approx 0.5$ Np/m gives
$\tau = 2\alpha c_0 / \omega^2 \approx 5 \times 10^{-8}$ s,
$\eta = E\tau = \rho_0 c_0^2 \tau \approx 0.13$ Pa·s.

### 4.8.3 Generalized Maxwell model

A sum of Voigt elements with relaxation times $\tau_j$ and weights $E_j$:

$$
E^*(\omega) = E_\infty + \sum_{j=1}^N \frac{E_j \mathrm{i}\omega\tau_j}{1 + \mathrm{i}\omega\tau_j},
$$

reproduces an arbitrary power-law $\alpha \propto \omega^y$ when the weights follow
$E_j \propto \tau_j^{1-y}$ (Fung 1993). This is the discrete analog of the fractional
Laplacian operator of §4.4.3.

kwavers implements all three frequency-domain shear models in
`kwavers_medium::viscoelastic`: `KelvinVoigtModel` (unbounded dispersion),
`ZenerModel` (single relaxation arm, bounded dispersion), and
`GeneralizedMaxwellModel` ($N$ arms). The latter's `power_law(E_∞, ΔE, f_min,
f_max, N, y, ρ)` constructor places $N$ log-spaced relaxation times across the band
and sets $E_j \propto \tau_j^{1-y}$, so the loss modulus follows $G''(\omega)
\propto \omega^{y-1}$ — verified by a log-log-slope test — and a single arm is
differentially identical to `ZenerModel`. Each model exposes the
complex/storage/loss modulus, phase velocity, and attenuation via the complex
wavenumber $k = \omega\sqrt{\rho/G^*}$; the shared `recover_complex_modulus` plus
the `fit_dispersion` inversions recover model parameters from measured shear-wave
dispersion (shear-wave spectroscopy).

### 4.8.4 Time-domain memory-variable solver (broadband)

The generalized-Maxwell modulus has **three** numerical realizations in kwavers, each
appropriate to a different regime:

| Realization | Domain | Fidelity | Home |
|---|---|---|---|
| `GeneralizedMaxwellModel` | frequency | exact $M(\omega)$ | `kwavers_medium::viscoelastic` |
| Fractional-Laplacian / relaxation modes (§4.4.3) | time-stepping spectral | exact at the drive frequency | `pstd::…::absorption` |
| `ViscoacousticMemorySolver` | time-stepping | **exact broadband** | `kwavers_solver::forward::viscoacoustic` |

The memory-variable solver carries one auxiliary field $\sigma_l$ per relaxation arm. From
the Maxwell-arm law $\dot\sigma_l = -\sigma_l/\tau_l + \Delta M_l\,\dot\theta$ (with
dilatation rate $\dot\theta = -\nabla\!\cdot\!\mathbf v$), the closed first-order system is

$$
\partial_t \mathbf v = -\tfrac{1}{\rho}\nabla p,\quad
\partial_t p = -M_U(\nabla\!\cdot\!\mathbf v) - \sum_l \sigma_l/\tau_l,\quad
\partial_t \sigma_l = -\sigma_l/\tau_l - \Delta M_l(\nabla\!\cdot\!\mathbf v),
$$

with $M_U = M_\infty + \sum_l \Delta M_l$ the unrelaxed modulus. Eliminating $\sigma_l$ in
the frequency domain recovers $M(\omega)$ exactly, so the plane-wave absorption and phase
velocity match `GeneralizedMaxwellModel` across the **entire band** — not just at a single
frequency. The implementation uses pseudospectral spatial derivatives — apollo's **batched,
cache-tiled, parallel** single-axis 3-D FFT (`forward_axis → ·ik → inverse_axis`), one axis
transform per derivative rather than a full 3-D transform (~4× the work) — a velocity–pressure
leapfrog, and an **exact exponential integrator** for the stiff relaxation ODE (so $\Delta t$ is
bounded only by the unrelaxed-speed CFL, never by the smallest $\tau_l$); all work buffers
(including one complex FFT scratch) are preallocated, so a step makes no heap allocation. One
canonical solver covers **1-D, 2-D, and 3-D** — a `(n,1,1)` grid is 1-D,
`(n_x,n_y,1)` is 2-D, full `(n_x,n_y,n_z)` is 3-D — since the spectral derivative along a
singleton axis vanishes, so the lower-dimensional cases reduce exactly. Validation solves the
exact complex dispersion $\rho\omega^2 = M(\omega)|\mathbf k|^2$ by Newton iteration and confirms
the measured temporal decay and oscillation frequency match it for 1-D, 2-D-diagonal, and
3-D-diagonal standing waves spanning the band, with energy conserved in the lossless limit.

The solver is **heterogeneous**: `new_heterogeneous(…, ρ(x), M_∞(x), [(ΔMₗ(x), τₗ(x))])` takes
per-voxel fields, so a CT-derived tissue medium (§4.5) drives the broadband solver with
spatially-varying viscoacoustic properties. Density and modulus enter the update in real space
(`∂v/∂t = -ρ(x)^{-1}∇p`, `∂p/∂t = -M_U(x)∇·v - Σσₗ/τₗ(x)`) while the derivatives stay spectral — the
standard k-space-pseudospectral treatment of heterogeneous media. The exponential-integrator
coefficients become per-voxel fields. A modulus interface reflects an incident pulse with the
analytical coefficient `R = (Z_B-Z_A)/(Z_B+Z_A)`, `Z=√(ρM)` (verified to ±0.06 for `R=1/3`).

`from_power_law_fields(ρ(x), c(x), α(x)@f_ref, γ(x), [f_min,f_max], N, f_ref)` bridges the §4.5
tissue pipeline to the broadband solver. It realizes a **fully heterogeneous** power law
$\alpha(\mathbf x, f) = \alpha_0(\mathbf x)\,(f/f_{\text{ref}})^{\gamma(\mathbf x)}$ in which the
**exponent varies voxel to voxel**, not merely the coefficient — the regime measured in abdominal
wall, where fat and muscle differ in $\gamma$ as much as in $\alpha_0$. The fit lives in
`kwavers_medium::absorption::relaxation_fit` and is described in §4.8.6.

For **driven simulations**, `add_pressure_source(index, signal)` registers a soft (additive)
pressure source (`p[index] += signal[step]`) and `add_pressure_sensor(index)` records the pressure
trace at a point; a time-of-flight test confirms a source pulse arrives at a downstream sensor at
`d/c`. An optional **absorbing boundary layer** (`enable_absorbing_layer(thickness, γ_max)`) suppresses
the periodic wrap-around: a quadratic damping profile $\gamma(d) = \gamma_{\max}((L-d)/L)^2$ ramps
from zero at the interior edge to $\gamma_{\max}$ at each face and is applied as a multiplicative
decay $\exp(-\gamma\,\Delta t)$ to $p$ and $\mathbf v$ each step (summed across axes so corners
damp in every direction). A pulse launched at the boundary is absorbed rather than reflected — the
test confirms $<10\%$ of the energy survives with the layer versus the conserved (wrapped) energy
without it.

### 4.8.5 Which realization of heterogeneous absorption to use

Heterogeneous $\gamma(\mathbf{x})$ has **two** independent realizations in kwavers, one per
time-stepping family, and they are not interchangeable:

| solver | mechanism | per-step cost of heterogeneity | home |
|---|---|---|---|
| PSTD | stratified fractional Laplacian — $M$ spectral symbols $\lvert k\rvert^{y-s}$ blended per voxel | $M$ inverse FFTs per Laplacian ($M \le 8$) | `pstd::physics::absorption::strata` (§4.4.3) |
| `ViscoacousticMemorySolver` | relaxation memory variables on one shared $\tau$ grid | one auxiliary field per arm, **no transform** | `relaxation_fit` (below) |
| FDTD | relaxation memory variables on one shared $\tau$ grid | one auxiliary field per arm, **no transform** | `fdtd::absorption` |

One further restriction decides the choice outright in a common case: the
fractional-Laplacian dispersion coefficient is $\eta = 2\alpha_0 c_0^y\tan(\pi y/2)$, which
**diverges at $y = 1$**, so the causal PSTD form rejects that configuration. PSTD still runs
linear frequency dependence — the textbook soft-tissue idealization — with dispersion omitted
(`PowerLawDispersion::Omitted`, k-Wave's `alpha_mode = 'no_dispersion'`), which keeps the
absorption and drops only the phase-speed dispersion. A causal linear law, with its
dispersion, is available only through relaxation, whose paths have no singularity there.

The split is forced by the mathematics, not by taste. The fractional Laplacian's symbol
$\lvert k\rvert^{y-s}$ is global in $k$, so a spectral solver can only carry one exponent per
transform — stratification works around that by blending a few. The memory-variable form is purely
local in space, so it costs no transform at all, which is why it is the realization the FDTD path
uses and the one that can be partitioned across devices (KW-GPU-078). Fullwave 2.5 is an FDTD code
and takes exactly this route.

The FDTD realization is configured through `FdtdAbsorption::PowerLawRelaxation`, which names the
band the power law must hold over and the arm count — the memory knob, since each arm is one
auxiliary field per voxel. It fits through the same `relaxation_fit` machinery, so the exponent
varies per voxel there too, and the pressure update's modulus becomes the **unrelaxed** $M_U$
rather than $\rho_0 c_0^2$: the relaxed modulus would propagate the medium at its low-frequency
speed while the arms also supply dispersion, an error that presents as a wrong sound speed rather
than a wrong absorption. The GPU path refuses an absorbing configuration outright instead of
silently propagating a lossless medium.

### 4.8.6 Fitting a relaxation spectrum to a heterogeneous power law

The Fung weighting of §4.8.3 reproduces the exponent only asymptotically in the band interior and
only for $\gamma$ near unity. Across the range tissue actually spans — $\gamma \approx 0.4$ in some
fat and fluid paths up to $\approx 1.6$ in fibrous tissue — the realized $\alpha(f)$ departs from the
target by tens of percent near the band edges. `kwavers_medium::absorption::relaxation_fit` replaces
the closed form with a constrained least-squares fit.

Relaxation times $\tau_l$ are placed log-spaced across the band, padded half a decade on each side
(arms peak at $\omega = 1/\tau$, so arms placed strictly inside the band have no lever on the edges).
Using the weak-loss expansion $\alpha \approx \omega M''/(2M'c_p)$, which is **linear in the arm
strengths**, the fit solves

$$
\min_{\Delta M \ge 0} \sum_i \left(
\frac{1}{\alpha_{\text{target}}(\omega_i)} \frac{\omega_i^2}{2 M'(\omega_i)\,c_p(\omega_i)}
\sum_l \frac{\Delta M_l\, \tau_l}{1 + (\omega_i\tau_l)^2} - 1 \right)^2
$$

by Lawson–Hanson NNLS (`leto_ops::nnls`). Dividing each row by the target makes the minimized
residual the **relative** error, uniform across a band over which $\alpha$ spans a decade;
non-negativity is a stability requirement, since a negative $\Delta M_l$ is an energy-generating
Maxwell element in the time-domain update. Two numerical details are load-bearing: the design
matrix is **column-equilibrated** (raw entries are $O(10^{-8})$ against arm strengths of
$O(10^{8})$ Pa, so an absolute stopping test fires before the active set is complete), and a
Tikhonov term $\lambda = 10^{-6}$ damps the near-null directions of a dense, strongly collinear
$\tau$ grid.

$M'(\omega)$ and $M_\infty$ are then refreshed from the solution and the fit repeated — a fixed
point that settles in two to three passes. Each pass recalibrates $M_\infty$ by bisection so the
**dispersive** phase velocity at $f_{\text{ref}}$ equals the prescribed $c_0$; the naive
$M_\infty = \rho c_0^2$ makes the medium propagate fast by the full Kramers–Krönig increment, a
systematic time-of-flight error. Accuracy is reported as the maximum relative error of the *exact*
$\alpha$ from $M^*(\omega)$ — not the linearization the fit solves — so a caller can gate on it.

Because the $\tau_l$ grid is **shared** across the medium and only the strength vector varies, a
spatially varying exponent costs no extra memory fields in the solver: the same $L$ auxiliary
fields serve a medium containing any mixture of exponents. Voxels whose five defining parameters
($\alpha_0$, $\gamma$, $f_{\text{ref}}$, $c_0$, $\rho$) are bit-identical share one fit, so a
tissue-labelled medium costs one NNLS solve per distinct tissue.

**Placing the relaxation times.** Fixing $\tau_l$ on a log grid keeps the fit linear but wastes
arms — two arms cannot span a decade that way and miss by ~30 %. Since the strengths follow from
the times by one least-squares solve, the times can be searched over directly with the strengths
eliminated at every trial: the **variable-projection** structure (Golub & Pereyra 1973).
`RelaxationTimePlacement::Optimized` does this with a deterministic Nelder–Mead simplex on
$\ln\tau$ seeded by the log grid, so it can never be worse than the grid it starts from. The
effect is on accuracy *per arm*:

| arms | log-spaced | optimized |
|---|---|---|
| 2 | 29.9 % | **2.0 %** |
| 3 | 2.6 % | **0.16 %** |
| 4 | 0.77 % | **0.07 %** |
| 6 | 0.09 % | **0.004 %** |

(worst case over $\gamma = 0.4\ldots1.6$ at $\alpha_0 = 0.5$ dB cm$^{-1}$ MHz$^{-\gamma}$ across
0.5–5 MHz.) Arm count, not fit quality, is the binding constraint on a 3-D heterogeneous run — the
solver carries one memory field per arm *per voxel* — so three optimized arms beating six
log-spaced ones is a halving of the solver's auxiliary storage. Fullwave 2.5 arrives at the same
place from the other direction: it ships a precomputed relaxation-parameter database fitted at two
mechanisms.

For a heterogeneous medium the times must be **one grid for the whole domain**, since per-voxel
times are not representable in the solver's field layout. `fit_power_law_fields` therefore runs a
single *minimax* search over every distinct voxel present, rather than optimizing each voxel
independently, and the reported error is the worst any voxel suffers on the grid they all share.
Sharing costs little: four voxels spanning $\gamma = 0.5\ldots1.5$ on three shared arms reach 1.0 %
against 0.3 % for private grids.

**Time-step selection.** Von Neumann analysis of the memory-variable update (leapfrog velocity,
exponentially integrated $\sigma$, trapezoidal relaxation term in the pressure update) gives the
exact discrete relation

$$
\rho\,\frac{4}{\Delta t^2}\sin^2\!\Big(\frac{\omega\Delta t}{2}\Big) = k^2 M_{\text{eff}}(z),
\qquad
M_{\text{eff}}(z) = M_U - \sum_l \frac{\Delta M_l}{2}
\frac{(1-e^{-\Delta t/\tau_l})(1+z)}{z - e^{-\Delta t/\tau_l}},
\qquad z = e^{-\mathrm{i}\omega\Delta t},
$$

against the continuum $\rho\omega^2 = k^2 M(\omega)$.

The left-hand side is the leapfrog's $\omega^2\,\mathrm{sinc}^2(\omega\Delta t/2)$, and it is what
sets the error: accuracy is governed by how well $\Delta t$ resolves the **wave**,
$\omega_{\max}\Delta t$, and is essentially independent of how well it resolves the fastest
relaxation. Scaling every $\tau$ up a hundredfold — a hundredfold reduction in
$d = \Delta t/\tau_{\min}$ — moves the error by under 1 % relative. The measured law is

$$
\frac{|\alpha_{\text{discrete}} - \alpha|}{\alpha} \approx C\,(\omega_{\max}\Delta t)^2,
\qquad C \approx 0.117,
$$

so with $N = 2\pi/(\omega_{\max}\Delta t)$ points per period at the highest frequency of interest,
**25 points per period holds the time-discretization error in $\alpha$ under 1 %, and 80 under
0.1 %**. Pinned by `discrete_dispersion_matches_continuum`, which asserts the quadratic model
itself rather than the step counts read off it.

> An earlier revision of this section claimed the opposite — that $d = \Delta t/\tau_{\min}$
> governed, with a "20 steps per $\tau_{\min}$" rule. That was plausible (the trapezoidal relaxation
> term genuinely is the only second-order piece besides the leapfrog, since the $\sigma$ integration
> is exact and the spatial operator spectral) but untested against a $\tau$ sweep, and it is wrong.
> Replacing the trapezoid with the closed-form exact integral of $\sigma/\tau$ across the step
> changes the error by under 7 % relative, which is why that avenue was measured and abandoned
> rather than implemented.

Verification: over Fullwave 2.5's validated envelope ($\alpha_0 = 0.25$–$0.75$ dB cm$^{-1}$
MHz$^{-\gamma}$, $\gamma = 0.4$–$1.6$) with six arms across 0.5–5 MHz, the worst-case relative error
in $\alpha(f)$ is under 1 % — an order of magnitude below the $\approx 10\%$ inter-study spread in
reported tissue $\alpha_0$ (Duck 1990, Ch. 4) — with the fitted phase velocity matching $c_0$ at
$f_{\text{ref}}$ to $10^{-9}$ relative, causal (monotonically rising) dispersion, and all arm
strengths non-negative. In simulation, a medium built through `from_power_law_fields` reproduces its
prescribed decay at $\gamma = 0.4$, $1.1$, and $1.6$, and two halves of one grid carrying different
$(\alpha_0, \gamma)$ each follow their own law on one shared arm set. The
The two realizations are checked against **each other**, not only against their own targets:
`cross_path_absorption_tests` runs the same standing wave through PSTD's fractional Laplacian and
FDTD's relaxation memory variables and finds them agreeing to 1.3 %, with each within 1.3 % of the
prescribed law. Because the two are different mathematics for the same physics — spectral operator
versus local ODE system — that agreement is independent-oracle evidence rather than the weaker
differential kind two backends of one algorithm would give.

[The heterogeneous power-law attenuation example](examples/heterogeneous_power_law_attenuation.md)
measures the realized $\alpha(f)$ from a propagating broadband pulse by a reference-normalized
two-sensor spectral ratio, recovering the prescribed law
to 3.4 % worst case (0.5 % across the band interior) over the whole envelope, and matching the
exact path-weighted prediction for a fat/muscle stack whose exponent varies along the path to 1.0 %
— on three relaxation arms, where the residual is measurement-limited rather than fit-limited
(six arms move the worst case only to 3.0 %).

One measurement caveat is worth carrying to any spectral-ratio attenuation estimate: the analysis
gate must **not** be tapered. A dispersive medium broadens the far-sensor pulse relative to the
near-sensor one, so a taper weights the two differently and biases the recovered $\alpha$ low —
multiplicatively, and independently of sensor separation, which disguises it as a physical
attenuation deficit rather than an instrument error. When the pulse decays to zero inside the gate,
a rectangular gate truncates nothing and needs no taper.

---

## 4.9 Skull and Bone Acoustics

### 4.9.1 Layered skull model

The human skull consists of three distinct layers:

1. **Outer cortical table** (1–3 mm): dense cortical bone, $c \approx 3800$–4200 m s$^{-1}$,
   $\rho \approx 1900$ kg m$^{-3}$, $\alpha \approx 20$ dB cm$^{-1}$ MHz$^{-1}$.
2. **Diplöe (cancellous layer)** (2–8 mm): trabecular bone with marrow-filled pores,
   $c \approx 2300$–2800 m s$^{-1}$, $\rho \approx 1200$–1400 kg m$^{-3}$,
   $\alpha \approx 35$ dB cm$^{-1}$ MHz$^{-1}$.
3. **Inner cortical table** (0.5–2 mm): similar to outer but thinner.

The total transcranial insertion loss at 1 MHz for a typical temporal window is
15–25 dB (O'Brien 2007), dominated by reflections at the water–cortical-bone interfaces
(impedance ratio $Z_{\text{bone}}/Z_{\text{water}} \approx 5$, reflection coefficient
$R \approx 0.66$ per interface).

### 4.9.2 Biot theory for porous bone

Biot (1956) describes wave propagation in a fluid-saturated porous medium. Two compressional
modes exist:

- **Fast wave**: in-phase motion of solid frame and fluid; speed $c_f \approx c_{\text{solid}}$
  at low porosity.
- **Slow wave**: out-of-phase motion; heavily attenuated, $c_s \approx c_{\text{fluid}}$.

The Biot equations in the low-frequency (viscous-dominated) regime give the fast wave speed

$$
c_f^2 = \frac{H - 2C\phi + M\phi^2}{\rho_0},
$$

where $H$, $C$, $M$ are Biot elastic coefficients depending on the solid and fluid bulk moduli,
and $\phi$ is porosity. For trabecular bone with $\phi \approx 0.7$ (marrow-filled):
$c_f \approx 2500$ m s$^{-1}$, consistent with Table 4.1.

The fast-wave absorption in the viscous regime is

$$
\alpha_{\text{fast}}(\omega) \approx \frac{\eta_f \phi^2 \omega^2}{2\rho_f c_f^3 \kappa},
$$

where $\eta_f$ is fluid viscosity, $\kappa$ is permeability, and $\rho_f$ is fluid density.
This gives $\alpha \propto \omega^2$ for viscous-loss-dominated bone, consistent with the
values in Table 4.1.

### 4.9.3 Anisotropy

Cortical bone is transversely isotropic with five independent stiffness constants:
$C_{11}$, $C_{33}$, $C_{44}$, $C_{66}$, $C_{13}$. The phase velocity in direction
$\hat{n}$ is given by the Christoffel equation:

$$
\det\!\left[\Gamma_{ij}(\hat{n}) - \rho v^2 \delta_{ij}\right] = 0,
\qquad
\Gamma_{ij} = C_{iklj} n_k n_l.
$$

For propagation along the bone axis (Haversian canal direction, the symmetry axis):
$v_L = \sqrt{C_{33}/\rho} \approx 4200$ m s$^{-1}$.
For propagation perpendicular to the axis:
$v_L = \sqrt{C_{11}/\rho} \approx 3800$ m s$^{-1}$.

The anisotropy tensors are implemented in
`kwavers_medium::anisotropic::christoffel` (Christoffel matrix construction) and
`kwavers_medium::anisotropic::stiffness` (stiffness tensor storage).

---

## 4.10 Fat Layer Phase Aberration

### 4.10.1 Phase error model

A subcutaneous fat layer of thickness $L$ and sound speed $c_{\text{fat}}$ replaces a
virtual path of the same length through the reference medium ($c_{\text{ref}} = 1540$
m s$^{-1}$, the speed assumed by the beamformer). The one-way phase error at frequency $f$ is

$$
\Delta\phi = 2\pi f \left(\frac{L}{c_{\text{fat}}} - \frac{L}{c_{\text{ref}}}\right)
= 2\pi f L \left(\frac{c_{\text{ref}} - c_{\text{fat}}}{c_{\text{fat}} c_{\text{ref}}}\right).
\tag{4.fat}
$$

**Theorem 4.6 (10 mm fat layer phase error at 2 MHz).**
With $c_{\text{fat}} = 1450$ m s$^{-1}$, $c_{\text{ref}} = 1540$ m s$^{-1}$,
$L = 10$ mm, $f = 2$ MHz, Eq.~(4.fat) gives $\Delta\phi \approx 0.60$ rad.

*Proof.* Substitute numerical values:

$$
\Delta\phi = 2\pi \times 2 \times 10^6
  \times 10^{-2}
  \times \frac{1540 - 1450}{1450 \times 1540}
= 2\pi \times 2 \times 10^6
  \times 10^{-2}
  \times \frac{90}{2233000}.
$$

Numerator of the fraction: $90 / 2233000 = 4.031 \times 10^{-5}$ m s m$^{-2}$.

$$
\Delta\phi = 2\pi \times 2 \times 10^6 \times 10^{-2} \times 4.031 \times 10^{-5}
= 2\pi \times 8.062 \times 10^{-3}
\approx 0.597 \;\text{rad} \approx 0.60\;\text{rad}.
$$

$\square$

The one-radian phase error threshold corresponds to a focal-point displacement of
$\lambda/2\pi \approx 0.12$ mm at 1 MHz, or a loss of coherent addition of approximately
$1 - \cos(\Delta\phi) \approx 17\%$ of the focused energy.

### 4.10.2 Arrival-time perturbation

The equivalent arrival-time shift is

$$
\Delta t = \frac{\Delta\phi}{2\pi f}
= L \left(\frac{1}{c_{\text{fat}}} - \frac{1}{c_{\text{ref}}}\right).
$$

For the 10 mm fat layer: $\Delta t = 10^{-2}(1/1450 - 1/1540) = 10^{-2} \times 4.03\times10^{-5}
= 0.403$ ns. This is the quantity that adaptive beamforming algorithms must estimate and
compensate (see the *Beamforming and Image Formation* and *Transcranial
Ultrasound* chapters).

### 4.10.3 Defocusing mechanism

Because $c_{\text{fat}} < c_{\text{ref}}$, the wavefront is delayed by the fat layer.
Elements imaging through thicker fat (near the skin surface laterally) are delayed relative
to elements with thinner fat coverage. The differential delay across an aperture of width $D$
with a fat layer of varying thickness $L(x)$ is

$$
\sigma_{\Delta t} = \frac{\sigma_L}{c_{\text{fat}}},
$$

where $\sigma_L$ is the standard deviation of fat layer thickness across the aperture.
Measured values of $\sigma_L$ for abdominal imaging range from 2 to 8 mm (Liu & Waag 1998),
giving $\sigma_{\Delta t} \approx 1.4$–5.5 ns.

The `kwavers_physics::acoustics::analytical::patterns::aberration_correction` module
implements phase-screen aberration models for simulation.

---

## 4.11 Tissue-Mimicking Phantom Materials

### 4.11.1 Requirements

A tissue-mimicking phantom must match the target tissue's:

- Sound speed $c_0$ to within $\pm$10 m s$^{-1}$
- Density $\rho_0$ to within $\pm$30 kg m$^{-3}$
- Absorption $\alpha_0$ to within $\pm$20%
- Nonlinearity $B/A$ to within $\pm$0.5 (for nonlinear studies)
- Mechanical stiffness (for elastography phantoms)
- Long-term stability at room temperature

### 4.11.2 Agar-based water phantoms

Agar (a polysaccharide gel) at 2% w/v concentration in water produces:

- $c_0 \approx 1540$ m s$^{-1}$ (close to soft tissue at 37 °C; Duck 1990 Table B.3)
- $\rho_0 \approx 1016$ kg m$^{-3}$
- $\alpha_0 \approx 0.6$ dB cm$^{-1}$ MHz$^{-1}$ (controlled by graphite or glass microsphere additives)
- Stable at room temperature for weeks when sealed

**Recipe (1% agar, gelatin composite):**

1. Dissolve 2 g agar in 98 mL degassed distilled water at 90 °C.
2. Add 0.3% w/v graphite powder (1–5 $\mu$m particle size) for scattering.
3. Stir until homogeneous; degas under vacuum at 60 °C for 30 min.
4. Pour into mold and allow to gel at room temperature.
5. Seal with plastic wrap to prevent dessication.

Adding graphite at $c = 0.3\%$ w/v raises $\alpha$ by approximately
$\delta\alpha \approx 3c \cdot \sigma_{\text{scat}}/\lambda$ Np m$^{-1}$ where
$\sigma_{\text{scat}}$ is the scattering cross-section per particle.

### 4.11.3 Polyacrylamide (PAA) phantoms

PAA gels are used for HIFU validation because they denature irreversibly at the lesion
temperature, providing a visual record. At 6% w/v acrylamide + 0.3% bisacrylamide:

- $c_0 \approx 1508$ m s$^{-1}$
- $\alpha_0 \approx 0.4$ dB cm$^{-1}$ MHz$^{-1}$
- Thermal damage threshold: $\sim$50 °C

### 4.11.4 PVCP (PVC plastisol) phantoms

PVCP (polyvinyl chloride plastisol) allows continuous tuning of acoustic properties through
the plasticizer/PVC ratio:

- Sound speed: 1380–1510 m s$^{-1}$ (increases with less plasticizer)
- Absorption: 0.3–1.5 dB cm$^{-1}$ MHz$^{-1}$
- $B/A \approx 7$–11 (higher nonlinearity than soft tissue — useful for nonlinear studies)
- Suitable for fat and cartilage mimicking at appropriate formulation ratios

### 4.11.5 Algorithm: Phantom validation

```text
Algorithm 4.1 — Tissue-mimicking phantom acoustic validation
Input:  Phantom sample, reference hydrophone, pulse-echo system
Output: (c₀, ρ₀, α₀, y, B/A) with uncertainties

1. Time-of-flight: transmit 1 MHz tone-burst, measure round-trip time t_r
   c₀ = 2L / t_r  where L = sample thickness (measured with calipers, ±0.02 mm)

2. Impedance: Z₀ = R_meas × Z_water / (1 - R_meas)
   R_meas = (p_r / p_i) from reflection measurement at normal incidence

3. Density: ρ₀ = Z₀ / c₀

4. Absorption spectrum:
   For f in {0.5, 1.0, 1.5, 2.0, 2.5, 3.0} MHz:
     transmit tone-burst, measure amplitude A(f)
   Fit α(f) = α₀ f^y to {(f, -ln(A(f)/A₀)/(2L))} by nonlinear least squares

5. Nonlinearity B/A:
   Use finite-amplitude insertion method (Beyer 1960):
   Measure second-harmonic amplitude p₂ at distance r from source
   B/A = 4 ρ₀ c₀³ p₂ / (ω p₁² r)

6. Report: (c₀ ± δc, ρ₀ ± δρ, α₀ ± δα₀, y ± δy, B/A ± δ(B/A))
```

---

## 4.12 Homogeneous Medium Optimization in kwavers

### 4.12.1 Architecture

`kwavers_medium::homogeneous::HomogeneousMedium` is the canonical representation
for spatially uniform media. Its internal layout is:

```rust,ignore
pub struct HomogeneousMedium {
    // Scalar acoustic parameters (authoritative)
    density:          f64,
    sound_speed:      f64,
    absorption_alpha: f64,
    absorption_power: f64,
    nonlinearity:     f64,

    // Pre-broadcast caches: Array3<f64> filled with the scalar value
    density_cache:       Array3<f64>,  // shape (Nx, Ny, Nz)
    sound_speed_cache:   Array3<f64>,
    absorption_cache:    Array3<f64>,
    nonlinearity_cache:  Array3<f64>,
    ..
}
```

The solver accesses properties through the `Medium` trait, which returns slices over
`Array3<f64>`. For a homogeneous medium these slices refer to pre-allocated constant arrays,
avoiding per-voxel dispatch at solver time.

### 4.12.2 Construction and validation

```rust,ignore
// kwavers/src/domain/medium/homogeneous/implementation/mod.rs
impl HomogeneousMedium {
    pub fn new(density: f64, sound_speed: f64, mu_a: f64, mu_s: f64, grid: &Grid) -> Self {
        // Pre-broadcast scalar into every voxel at construction time
        Self {
            density_cache:     Array3::from_elem((grid.nx, grid.ny, grid.nz), density),
            sound_speed_cache: Array3::from_elem((grid.nx, grid.ny, grid.nz), sound_speed),
            nonlinearity:      5.0,   // default: water B/A
            ..
        }
    }
}
```

The method `set_acoustic_properties` validates all scalar inputs (finite, non-negative) before
broadcasting to the cache arrays:

```rust,ignore
pub fn set_acoustic_properties(
    &mut self, alpha: f64, y: f64, ba: f64,
) -> KwaversResult<()> {
    // Domain validation (returns Err on invalid input)
    validate_finite_nonneg("alpha", alpha)?;
    validate_finite_nonneg("y", y)?;
    validate_finite_nonneg("ba", ba)?;

    self.absorption_alpha = alpha;
    self.absorption_power = y;
    self.nonlinearity     = ba;

    // Broadcast: O(N³) one-time cost at setup, O(1) per solver step
    let alpha_at_ref = alpha * (self.reference_frequency / 1e6).powf(y);
    self.absorption_cache     = Array3::from_elem(self.grid_shape, alpha_at_ref);
    self.nonlinearity_cache   = Array3::from_elem(self.grid_shape, ba);
    Ok(())
}
```

### 4.12.3 Zero-cost per-step access

The PSTD time loop reads `medium.density_map()` and `medium.sound_speed_map()` at every
time step. For `HomogeneousMedium` these methods return shared references to the pre-filled
`Array3` — no branching, no dynamic dispatch, and the array data is cache-resident after the
first step because it is entirely spatially uniform.

**Theorem 4.7 (Correctness of cache pre-broadcast).** Let $f: \mathbb{R}^{N^3} \to \mathbb{R}$
be any function computed by the PSTD solver that depends only on $(\rho_0(\mathbf{x}),
c_0(\mathbf{x}))$. If $\rho_0(\mathbf{x}) = \rho_0$ and $c_0(\mathbf{x}) = c_0$ are
constant, then filling every entry of the corresponding `Array3` with the scalar value and
presenting the array to the solver produces the same result as computing $f$ with the scalar.

*Proof.* The solver applies $f$ element-wise or via linear algebra operations that are
distributive over uniform arrays. For any $N \in \mathbb{N}$ and scalar $v$:
$f(\mathbf{1}_N v) = f(\mathbf{1}_N v)$ by tautology; the cache pre-broadcast is a bijection
from the scalar to the uniform array, and the solver's element-wise operations preserve
element uniformity. The result is identical to scalar evaluation at every point. $\square$

### 4.12.4 Heterogeneous medium routing

When a heterogeneous medium is detected (non-uniform properties), the solver transparently
switches to `HeterogeneousMedium` through the same trait interface. No solver code changes:
the trait implementations differ, but the call sites are identical. This satisfies the
Dependency Inversion Principle: high-level solver logic depends on the `Medium` trait
abstraction, not on concrete types.

---

## 4.13 Worked Example: Liver HIFU Simulation

To illustrate the interplay of the models in this chapter, consider a 1.1 MHz focused
ultrasound simulation targeting a 30 mm deep liver lesion through 10 mm of subcutaneous fat.

**Step 1 — Medium construction.**

```rust,ignore
use kwavers_medium::heterogeneous::{HeterogeneousFactory, TissueFactory};
use kwavers_medium::properties::tissue::{FAT, LIVER};

let medium = TissueFactory::two_layer(
    &grid,
    FAT,   // outer layer, depth 0–10 mm
    LIVER, // inner layer, depth 10–60 mm
)?;
```

**Step 2 — Verify phase error.**

The fat layer introduces a one-way phase shift (Theorem 4.6):

$$
\Delta\phi = 2\pi \times 1.1\times10^6 \times 10^{-2}
  \times \frac{1540 - 1450}{1450 \times 1540}
\approx 0.33\;\text{rad}.
$$

A beamformer that assumes $c = 1540$ m s$^{-1}$ throughout will mis-focus by
$\Delta z = c_0 \Delta\phi / (2\pi f) = 1540 \times 0.33 / (2\pi \times 1.1\times10^6)
\approx 74\;\mu$m, well within the $\sim$1 mm focal zone at this frequency.

**Step 3 — Acoustic heat deposition.**

In the liver target zone: $\alpha = 0.4$ dB/cm/MHz $= 0.4 \times 0.1151 \times 100 \times 1.1
= 5.06$ Np/m. For a focused intensity $I = 1000$ W cm$^{-2}$ at focus:

$$
Q = 2 \times 5.06 \times 10^7 = 1.01\times10^8 \;\text{W\,m}^{-3}.
$$

**Step 4 — Temperature rise (adiabatic, 5 s sonication).**

$$
\Delta T = \frac{Q \times t}{\rho_t c_t}
= \frac{1.01\times10^8 \times 5}{1070 \times 3590}
\approx 131\;\text{K},
$$

comfortably above the thermal ablation threshold ($\Delta T > 20$ K for irreversible lesion
formation), confirming the dosimetry target.

---

## 4.14 Summary

This chapter established:

1. **Tissue parameter catalog** (Table 4.1): $\rho_0$, $c_0$, $\alpha_0$, $B/A$ for nine
   major tissues, sourced from Duck (1990), Goss et al. (1978), and ICRU Report 61.

2. **Equation of state** (§4.3): second-order Taylor expansion linking pressure to density
   condensation; $B/A$ quantifies the nonlinear stiffness of the medium.

3. **Power-law absorption** (§4.4): $\alpha \propto f^y$ emerges from viscous relaxation
   ($y=2$) or a distribution of relaxation times ($y<2$); memory effects are mandatory for
   $y<2$.

4. **Fractional Laplacian** (§4.4.3; Foundations §1.9.3, Theorem 1.7): Treeby & Cox (2010)
   give the unique causal, power-law absorbing form implementable exactly in k-space; the
   PSTD solver applies this operator per time step.

5. **Heterogeneous wave equation** (§4.6, Theorem 4.4): $\nabla\cdot(1/\rho_0\,\nabla p)$
   is the correct divergence form; the scalar Laplacian introduces an $O(10\%)$ error at
   tissue interfaces.

6. **Pennes bioheat equation** (§4.7): thermal field evolves on time scales $\gg 1/f$;
   acoustic heat deposition $Q = 2\alpha I$ couples the acoustic and thermal fields.

7. **Voigt viscoelastic model** (§4.8, Theorem 4.5): produces $\alpha \propto \omega^2$ for
   a single relaxation time; generalizes to power-law absorption through a distribution of
   relaxation times.

8. **Skull acoustics** (§4.9): three-layer model; Biot fast-wave speed governs trabecular
   diplöe; Christoffel equation handles cortical anisotropy.

9. **Fat layer aberration** (§4.10, Theorem 4.6): a 10 mm fat layer at 2 MHz creates
   $\Delta\phi \approx 0.60$ rad; adaptive beamforming is required above $\sim$0.5 rad.

10. **Phantom recipes** (§4.11): agar 2%, PAA, and PVCP formulations with acoustic
    parameters matching the target tissue range.

11. **kwavers HomogeneousMedium** (§4.12): scalar pre-broadcast at construction time
    eliminates per-voxel dispatch; heterogeneous routing is transparent through the
    `Medium` trait.

---

## References

- Aubry, J.-F., Tanter, M., Pernot, M., Thomas, J.-L. & Fink, M. (2003). "Experimental
  demonstration of noninvasive transskull adaptive focusing based on prior computed
  tomography scans." *J. Acoust. Soc. Am.* 113(1), 84–93.
- Biot, M.A. (1956). "Theory of propagation of elastic waves in a fluid-saturated porous
  solid." *J. Acoust. Soc. Am.* 28(2), 168–178.
- Bjørnø, L. (1986). "Acoustic nonlinearity of bubbly liquids." *Appl. Sci. Res.* 43, 31–41.
- Duck, F.A. (1990). *Physical Properties of Tissue.* Academic Press, London.
- Everbach, E.C. & Apfel, R.E. (1995). "An interferometric technique for B/A measurement."
  *J. Acoust. Soc. Am.* 98(6), 3428–3438.
- Fung, Y.C. (1993). *Biomechanics: Mechanical Properties of Living Tissues.* 2nd ed.
  Springer, New York.
- Goss, S.A., Johnston, R.L. & Dunn, F. (1978). "Comprehensive compilation of empirical
  ultrasonic properties of mammalian tissues." *J. Acoust. Soc. Am.* 64(2), 423–457.
- ICRU Report 61 (1998). *Tissue Substitutes, Phantoms and Computational Modelling in
  Medical Ultrasound.* International Commission on Radiation Units and Measurements,
  Bethesda, MD.
- Hill, R. (1952). "The elastic behaviour of a crystalline aggregate." *Proc. Phys. Soc. A*
  65(5), 349–354.
- Liu, D.L. & Waag, R.C. (1998). "Propagation and backpropagation for ultrasonic wavefront
  aberration correction." *IEEE Trans. Ultrason. Ferroelect. Freq. Contr.* 45(3), 645–659.
- Marquet, F., Pernot, M., Aubry, J.-F., Montaldo, G., Marsac, L., Tanter, M. & Fink, M.
  (2009). "Non-invasive transcranial ultrasound therapy based on a 3D CT scan: protocol
  validation and in vitro results." *Phys. Med. Biol.* 54(9), 2597–2613.
- Mast, T.D. (2000). "Empirical relationships between acoustic parameters in human soft
  tissues." *Acoust. Res. Lett. Online* 1(2), 37–42.
- O'Brien, W.D. (2007). "Ultrasound–biophysics mechanisms." *Prog. Biophys. Mol. Biol.*
  93(1–3), 212–255.
- Pennes, H.H. (1948). "Analysis of tissue and arterial blood temperatures in the resting
  human forearm." *J. Appl. Physiol.* 1(2), 93–122.
- Schneider, U., Pedroni, E. & Lomax, A. (1996). "The calibration of CT Hounsfield units for
  radiotherapy treatment planning." *Phys. Med. Biol.* 41(1), 111–124.
- Szabo, T.L. (1994). "Time domain wave equations for lossy media obeying a frequency power
  law." *J. Acoust. Soc. Am.* 96(1), 491–500.
- Treeby, B.E. & Cox, B.T. (2010). "Modeling power law absorption and dispersion for
  acoustic propagation using the fractional Laplacian." *J. Acoust. Soc. Am.* 127(5),
  2712–2719.
- Webb, T.D., Leung, S.A., Rosenberg, J., Ghanouni, P., Dahl, J.J., Pelc, N.J. & Pauly, K.B.
  (2018). "Measurements of the relationship between CT Hounsfield units and acoustic velocity
  and how it changes with photon energy and reconstruction method." *IEEE Trans. Ultrason.
  Ferroelectr. Freq. Control* 65(7), 1111–1124.
