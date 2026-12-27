//! Footprint definitions and constrained orientation math.
//!
//! A footprint is a courtyard rectangle plus pads at offsets from its centre. Placement is
//! axis-aligned: components translate freely, but rotations are filtered by each footprint's
//! `RotationPolicy` (see [`super::rotation`]) so mechanical mating, pin-1 escape, and assembly
//! orientation constraints are not lost during annealing.
//!
//! The 4-variant `Rot` ZST marker and the `RotationPolicy` placement-freedom enum
//! (and their impls) were carved out into [`super::rotation`] per the spec's
//! `place/{mod, anneal, energy, footprint, import, rotation, tests}.rs` layout. This file
//! keeps the footprint-shape and placement-class concerns: `Role`, `IsolationDomain`,
//! `PadDef`, `FootprintDef` + its builder methods, and the `Model3D` type alias.

use aequitas_014::systems::si::quantities::{Capacitance, ElectricCurrent, Length};

pub use super::rotation::RotationPolicy;
use crate::board::LayerId;
use crate::geom::{Nm, Point};
pub use crate::rules::DielectricGrade;
pub use electra_board::place::{IsolationDomain, PackageFormFactor, PadDef, Role};

/// A 3D body model attachment:
/// `(model path, (dx,dy,dz) mm offset, (rx,ry,rz) deg rotation, optional (w,h) mm envelope)`.
pub type Model3D = (String, (f64, f64, f64), (f64, f64, f64), Option<(f64, f64)>);

/// A footprint: courtyard size and pads. Net assignment is per *instance*, not here.
#[derive(Debug, Clone, PartialEq)]
pub struct FootprintDef {
    /// Human-readable name (e.g. `"HV7355K6-G"`).
    pub name: String,
    /// Courtyard `(width, height)` at `R0`.
    pub courtyard: (Nm, Nm),
    /// Placement role.
    pub role: Role,
    /// Rotation freedom allowed during automated placement.
    pub rotation_policy: RotationPolicy,
    /// Pads, at offsets from the centre.
    pub pads: Vec<PadDef>,
    /// Pad names/numbers parallel to `pads` (the real footprint's pin identifiers, e.g. `"1"`, `"A1"`,
    /// `"EP"`). Empty for synthesized abstractions (which are indexed positionally); populated by the
    /// `.kicad_mod` importer so nets can be wired by pin name against the exact manufacturer footprint.
    pub pad_names: Vec<String>,
    /// Optional 3D body model for rendering. Emitted as a KiCad `(model …)` so `kicad-cli pcb
    /// render` shows the real component body.
    pub model: Option<Model3D>,
    /// Ball pitch (mm, as `Nm`) if this is a **BGA** — pads are a ball grid that needs escape
    /// routing (via-in-pad fanout to an inner layer). `None` for ordinary leaded/QFN/connector
    /// footprints whose pads route directly on the top layer.
    pub ball_pitch: Option<Nm>,
    /// Datasheet **steady-state supply current** (A) this active IC draws during its worst-case
    /// switching window — the peak `I_dd` the rail must deliver. Drives the per-IC power-integrity
    /// budget in `detect_charge_reservoir_violations`: each IC's
    /// `Σ C_k·dV/dt` (across all associated decoupling caps) must meet this rating or the rail
    /// collapses during the switching edge. `0.0` (default) ⇒ IC has no datasheet rating set and
    /// the charge-reservoir detector treats it as vacuous (silently skipped), matching the
    /// pass-vacuous pattern in [`crate::validate::microvia_aspect_check`]. Set per-IC: a 0 is the
    /// right default because every active IC family has its own I_dd (it is a part-level value,
    /// not a board-uniform one — see [`crate::rules::DesignRules::ic_switching_dv_v`] /
    /// [`crate::rules::DesignRules::ic_switching_risetime_s`] for the board-uniform edge
    /// parameters that combine with each cap's `capacitance_f`). For a `Role::Power` footprint (buck converter) the same field carries the buck's own
    /// input-side switching current draw — `assoc_ic` is expected to tie only the
    /// input-side bulk reservoir; output-cap hold-up sizing is delegated to [`crate::physics::pdn::holdup_capacitance_f`].
    pub i_dd_a: f64,
    /// Capacitance (F) of this **decoupling capacitor footprint** — the total reservoir of charge
    /// each cap can supply during an IC's switching edge. Drives
    /// `detect_charge_reservoir_violations` via
    /// [`crate::physics::emi::capacitive_drive_current_a`] (`I_per_cap = C·dV/dt`). `0.0` (default) ⇒
    /// caps whose footprint has no value set contribute zero to the per-IC sum, so a board
    /// that hasn't yet wired datasheet cap values into its library is automatically flagged
    /// as under-provisioned (`Σ_i_i_cap = 0 ≪ I_dd`) so the operator notices the gap.
    /// Pass `with_capacitance_f(f64)` on the footprint builder to silence.
    pub capacitance_f: f64,
    /// Ceramic dielectric material grade (TI SLYP173 §5-17/5-20). Default
    /// [`DielectricGrade::Unknown`] makes the grade check vacuous — set only for caps whose
    /// datasheet grade is known. The audit flags decoupling caps whose grade is worse than
    /// [`crate::rules::DesignRules::min_decoupling_cap_grade`].
    pub dielectric_grade: DielectricGrade,
    /// Physical package form factor. Default [`PackageFormFactor::Unknown`] makes the through-hole
    /// check vacuous — set to [`PackageFormFactor::ThroughHole`] for DIP, TO-220, axial, and
    /// radial leaded components so `detect_through_hole_high_speed_violations` can flag them when
    /// connected to high-speed nets (TI SLYP173 §5-20/5-21, §5-30).
    pub package_form_factor: PackageFormFactor,
}

impl FootprintDef {
    /// Build a rectangular footprint with an explicit pad list.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        courtyard: (Nm, Nm),
        role: Role,
        pads: Vec<PadDef>,
    ) -> Self {
        FootprintDef {
            name: name.into(),
            courtyard,
            role,
            rotation_policy: RotationPolicy::for_role(role),
            pads,
            pad_names: Vec::new(),
            model: None,
            ball_pitch: None,
            // Per-part electrical specs default to `0.0` / enum defaults so existing
            // FootprintDef::new(…) call sites continue to compile unchanged.
            i_dd_a: 0.0,
            capacitance_f: 0.0,
            dielectric_grade: DielectricGrade::Unknown,
            package_form_factor: PackageFormFactor::Unknown,
        }
    }

    /// Set the active-IC datasheet steady-state `I_dd` (A) for the charge-reservoir audit.
    /// Builder style so the `new(...)` call site doesn't break.
    #[must_use]
    pub fn with_i_dd_a(mut self, i_dd_a: f64) -> Self {
        self.i_dd_a = i_dd_a;
        self
    }

    /// Assign human-readable pad identifiers (schematic pin numbers / names) in pad-index order.
    /// Used by the SVG renderer for pad tooltips and by [`Self::pad_index`] for net-by-name wiring.
    /// The length should equal `self.pads.len()`; missing trailing names are shown as `?`.
    #[must_use]
    pub fn with_pad_names(mut self, names: Vec<String>) -> Self {
        self.pad_names = names;
        self
    }

    /// Set the decoupling-cap capacitance (F) for the charge-reservoir audit. Builder style so
    /// the `new(...)` call site doesn't break.
    #[must_use]
    pub fn with_capacitance_f(mut self, c_f: f64) -> Self {
        self.capacitance_f = c_f;
        self
    }

    /// Set the ceramic capacitor dielectric grade for the grade-quality audit.
    #[must_use]
    pub fn with_dielectric_grade(mut self, grade: DielectricGrade) -> Self {
        self.dielectric_grade = grade;
        self
    }

    /// Set the physical package form factor for the through-hole detection audit.
    #[must_use]
    pub fn with_package_form_factor(mut self, form: PackageFormFactor) -> Self {
        self.package_form_factor = form;
        self
    }

    /// Index of the pad named `name` (the real footprint's pin identifier), or `None`. Used to wire a
    /// net to a pin by name on an imported manufacturer footprint.
    #[must_use]
    pub fn pad_index(&self, name: &str) -> Option<usize> {
        self.pad_names.iter().position(|n| n == name)
    }

    /// Override the role-derived rotation policy.
    #[must_use]
    pub fn with_rotation_policy(mut self, policy: RotationPolicy) -> Self {
        self.rotation_policy = policy;
        self
    }

    /// Override the courtyard size of the footprint.
    #[must_use]
    pub fn with_courtyard(mut self, width: Nm, height: Nm) -> Self {
        self.courtyard = (width, height);
        self
    }

    /// Smallest centre-to-centre distance between any two pads (the footprint's pad pitch). `None` for
    /// a footprint with fewer than two pads. Drives fine-pitch escape detection ([`Self::needs_escape`]).
    #[must_use]
    pub fn min_pad_pitch(&self) -> Option<Nm> {
        let mut best: Option<i64> = None;
        for (i, a) in self.pads.iter().enumerate() {
            for b in self.pads.iter().skip(i + 1) {
                let d = (a.offset.euclid(b.offset).into_base() * 1.0e9).round() as i64;
                best = Some(best.map_or(d, |m| m.min(d)));
            }
        }
        best.map(Nm)
    }

    /// Whether this footprint's pads are too fine-pitch to escape on the top layer and must instead
    /// fan out **via-in-pad to an inner layer** (the BGA escape path, generalised). A pad row whose
    /// pitch is below `direct_pitch` cannot fit a track + two clearances in the channel between
    /// adjacent pads, so a perimeter QFN/QSOP/fine-QFP needs the same escape a BGA does. A part
    /// explicitly marked BGA (`ball_pitch`) always escapes.
    #[must_use]
    pub fn needs_escape(&self, direct_pitch: Nm) -> bool {
        self.ball_pitch.is_some() || self.min_pad_pitch().is_some_and(|p| p < direct_pitch)
    }

    /// Mark an **already-imported** manufacturer footprint as a BGA with the given ball pitch. The
    /// geometry file itself does not declare a pitch (the .kicad_mod only carries per-ball positions);
    /// without an explicit pitch the importer cannot know every ball is on a uniform grid, so by
    /// default `ball_pitch = None` and the BGA falls back to top-layer routing — and a 1 mm pitch
    /// 484-ball package cannot route its buried balls on top. Calling `with_bga_pitch(1.0 mm)` after
    /// `import_kicad_mod` flips `needs_escape(FINE_PITCH_ESCAPE)` to true and `place_to_board`
    /// fans each used ball out via-in-pad (VIPPO) to the first inner layer where the router
    /// escapes it through the channels between the ball vias. Corner-depopulated grids (e.g.
    /// FG(G)BGA484 on a 22×22 grid missing a handful of corners) are still routed correctly because
    /// `needs_escape` only governs the *escape* policy, not the pad count.
    #[must_use]
    pub fn with_bga_pitch(mut self, pitch: Nm) -> Self {
        self.ball_pitch = Some(pitch);
        self
    }

    /// Build a **BGA** footprint: a `rows × cols` ball grid at `pitch`, centred on the origin. The
    /// resulting footprint is marked for escape routing (`ball_pitch = Some(pitch)`), so the router
    /// fans each used ball out via-in-pad to an inner layer instead of trying to reach it on the
    /// congested top layer. `power` indexes (row-major) the supply balls.
    #[must_use]
    pub fn bga(
        name: impl Into<String>,
        rows: usize,
        cols: usize,
        pitch: Nm,
        power: &[usize],
    ) -> Self {
        let (x0, y0) = (
            -(pitch.0 * (cols as i64 - 1)) / 2,
            -(pitch.0 * (rows as i64 - 1)) / 2,
        );
        let mut pads = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let k = r * cols + c;
                pads.push(PadDef {
                    offset: Point::new(Nm(x0 + pitch.0 * c as i64), Nm(y0 + pitch.0 * r as i64)),
                    size: (Nm::from_mm(0.4), Nm::from_mm(0.4)),
                    layers: vec![LayerId(0)],
                    power_pin: power.contains(&k),
                });
            }
        }
        let span = (Nm(pitch.0 * cols as i64), Nm(pitch.0 * rows as i64));
        let mut fp = FootprintDef::new(name, span, Role::ActiveIc, pads);
        fp.ball_pitch = Some(pitch);
        fp
    }

    /// Attach a 3D body model (path + offset mm + rotation deg) for rendering. Builder style so the
    /// `new`/`two_row_header` call sites need no change.
    #[must_use]
    pub fn with_model(
        mut self,
        path: impl Into<String>,
        offset: (f64, f64, f64),
        rotate: (f64, f64, f64),
    ) -> Self {
        self.model = Some((path.into(), offset, rotate, None));
        self
    }

    /// Attach a 3D body model plus a package envelope when the KiCad model filename does not encode
    /// body size. The envelope is an assembly-verification input only; KiCad emission still uses the
    /// path, offset, and rotation fields.
    #[must_use]
    pub fn with_model_envelope(
        mut self,
        path: impl Into<String>,
        offset: (f64, f64, f64),
        rotate: (f64, f64, f64),
        envelope_mm: (f64, f64),
    ) -> Self {
        self.model = Some((path.into(), offset, rotate, Some(envelope_mm)));
        self
    }

    /// Build a two-row 0.1″-class pin header (the board-to-board **stacking** connector). `per_row`
    /// pins on each of two rows at `pitch`; pad index order is column-major
    /// (`row0col0, row1col0, row0col1, …`) so a `(signal, GND)` pinout interleaves a ground return
    /// beside every signal pin. Through-hole pads (all layers) so the bus passes through stacked
    /// tiles. `power_pins` marks the supply pads for the placement's power-fanout heuristic.
    #[must_use]
    pub fn two_row_header(
        name: impl Into<String>,
        per_row: usize,
        pitch: Nm,
        power_pins: &[usize],
    ) -> Self {
        let rows = 2;
        let w = pitch.0 * (per_row as i64 - 1) + Nm::from_mm(2.0).0;
        let h = pitch.0 * (rows as i64 - 1) + Nm::from_mm(2.0).0;
        let (x0, y0) = (-(w / 2) + Nm::from_mm(1.0).0, -(h / 2) + Nm::from_mm(1.0).0);
        let mut pads = Vec::with_capacity(rows * per_row);
        for col in 0..per_row {
            for row in 0..rows {
                pads.push(PadDef {
                    offset: Point::new(
                        Nm(x0 + pitch.0 * col as i64),
                        Nm(y0 + pitch.0 * row as i64),
                    ),
                    size: (Nm::from_mm(1.0), Nm::from_mm(1.0)),
                    layers: vec![LayerId(0), LayerId(1)],
                    power_pin: power_pins.contains(&(col * rows + row)),
                });
            }
        }
        FootprintDef::new(name, (Nm(w), Nm(h)), Role::Connector, pads)
            .with_pad_names((1..=(rows * per_row)).map(|i| i.to_string()).collect())
    }
}

impl FootprintDef {
    /// Convert this footprint definition into [`electra_board::place::FootprintDef`].
    #[must_use]
    pub(crate) fn to_electra(&self) -> electra_board::place::FootprintDef {
        electra_board::place::FootprintDef {
            name: self.name.clone(),
            courtyard: self.courtyard,
            role: self.role,
            rotation_policy: self.rotation_policy,
            pads: self.pads.clone(),
            pad_names: self.pad_names.clone(),
            model: self.model.as_ref().map(|(path, offset, rot, env)| {
                (
                    path.clone(),
                    *offset,
                    *rot,
                    env.map(|(w, h)| {
                        (Length::from_base(w * 1.0e-3), Length::from_base(h * 1.0e-3))
                    }),
                )
            }),
            ball_pitch: self.ball_pitch,
            i_dd: ElectricCurrent::from_base(self.i_dd_a),
            capacitance: Capacitance::from_base(self.capacitance_f),
            dielectric_grade: self.dielectric_grade,
            package_form_factor: self.package_form_factor,
        }
    }

    /// Convert an [`electra_board::place::FootprintDef`] into this crate's [`FootprintDef`].
    #[must_use]
    pub(crate) fn from_electra(ef: electra_board::place::FootprintDef) -> Self {
        Self {
            name: ef.name,
            courtyard: ef.courtyard,
            role: ef.role,
            rotation_policy: ef.rotation_policy,
            pads: ef.pads,
            pad_names: ef.pad_names,
            model: ef.model.map(|(path, offset, rot, env)| {
                (
                    path,
                    offset,
                    rot,
                    env.map(|(w, h)| (w.into_base() * 1.0e3, h.into_base() * 1.0e3)),
                )
            }),
            ball_pitch: ef.ball_pitch,
            i_dd_a: ef.i_dd.into_base(),
            capacitance_f: ef.capacitance.into_base(),
            dielectric_grade: ef.dielectric_grade,
            package_form_factor: ef.package_form_factor,
        }
    }
}
