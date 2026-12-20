//! The drive waveform's output-level scheme: [`SwitchingScheme`] names how many levels a pulser
//! steps the load through and how well its intermediate rails recycle charge, so every dynamic-loss
//! figure in the crate goes through the one stepwise-charging formula
//! [`crate::dynamic_switching_loss_w`] with an explicit waveform instead of an assumed one (#1875).

use super::dwell::DwellPattern;
use crate::five_level::dynamic_switching_loss_w;

/// Output-level scheme of a pulser drive waveform.
///
/// Charging a capacitance `C` by a step `ΔV` through any resistance dissipates `½·C·ΔV²`, so a
/// full `V_pp` swing taken in `N − 1` equal steps dissipates `½·C·V_pp²/(N − 1)` and one drive
/// cycle (two swings) `C·V_pp²/(N − 1)` when every intermediate level returns the charge it
/// absorbs (Svensson & Koller 1994, "Driving a capacitive load without dissipating fCV²", Proc.
/// IEEE Symp. Low Power Electronics; the stepwise-charging limit, which the ground
/// level of a return-to-zero drive reaches without extra hardware).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SwitchingScheme {
    /// Two levels: unipolar `0 ↔ +V` (e.g. HV7355) or direct bipolar `+V ↔ −V` switching. Two
    /// `V_pp` edges per cycle: `C·V_pp²`.
    TwoLevel,
    /// Three levels, return to zero `0 → +V → 0 → −V → 0` (`V_pp = 2V`): four `V_pp/2` edges per
    /// cycle, `C·V_pp²/2`. The ground level absorbs and returns charge at no cost.
    ReturnToZero,
    /// Four or more equally spaced levels whose intermediate rails recycle charge; built only
    /// through the checked [`MultiLevelDrive::new`] (#1909).
    MultiLevel(MultiLevelDrive),
}

/// A validated multi-level drive: `levels` equally spaced levels (5 for `±V, ±V/2, 0`) whose
/// intermediate rails return the charge they absorb with efficiency `cr_efficiency` (0 = none,
/// which stays at the return-to-zero loss; 1 = ideal, `C·V_pp²/(levels − 1)`).
///
/// The fields are private so every value holds `levels ≥ 4` (two and three levels are
/// [`SwitchingScheme::TwoLevel`] and [`SwitchingScheme::ReturnToZero`], one representation
/// each) and a finite `cr_efficiency` in `[0, 1]` (#1909).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiLevelDrive {
    levels: usize,
    cr_efficiency: f64,
}

impl MultiLevelDrive {
    /// Fewest levels a [`MultiLevelDrive`] steps through.
    pub const MIN_LEVELS: usize = 4;

    /// `levels` levels with charge-recycling efficiency `cr_efficiency`, or `None` for fewer
    /// than [`Self::MIN_LEVELS`] levels or an efficiency outside `[0, 1]` (NaN included).
    #[must_use]
    pub const fn new(levels: usize, cr_efficiency: f64) -> Option<Self> {
        if levels >= Self::MIN_LEVELS && cr_efficiency >= 0.0 && cr_efficiency <= 1.0 {
            Some(Self {
                levels,
                cr_efficiency,
            })
        } else {
            None
        }
    }

    /// Number of output levels, at least [`Self::MIN_LEVELS`].
    #[must_use]
    pub const fn levels(self) -> usize {
        self.levels
    }

    /// Charge-recycling efficiency of the intermediate rails, in `[0, 1]`.
    #[must_use]
    pub const fn cr_efficiency(self) -> f64 {
        self.cr_efficiency
    }
}

impl SwitchingScheme {
    /// Five levels `±V, ±V/2, 0` with charge-recycling efficiency `cr_efficiency`, or `None`
    /// when the efficiency is outside `[0, 1]` ([`MultiLevelDrive::new`]).
    #[must_use]
    pub const fn five_level(cr_efficiency: f64) -> Option<Self> {
        match MultiLevelDrive::new(5, cr_efficiency) {
            Some(drive) => Some(Self::MultiLevel(drive)),
            None => None,
        }
    }

    /// Whether the waveform is symmetric about ground (`±V_pp/2`): return-to-zero and
    /// multi-level drives take equally spaced levels centred on 0 V (an odd level count includes
    /// 0 V itself, an even one such as `±V, ±V/3` straddles it); a two-level drive may sit
    /// anywhere in the rails.
    #[must_use]
    pub const fn is_ground_symmetric(self) -> bool {
        !matches!(self, Self::TwoLevel)
    }

    /// Number of output levels the waveform steps through.
    #[must_use]
    pub const fn n_levels(self) -> usize {
        match self {
            Self::TwoLevel => 2,
            Self::ReturnToZero => 3,
            Self::MultiLevel(drive) => drive.levels(),
        }
    }

    /// Charge-recycling efficiency of the intermediate rails (0 for two and three levels).
    #[must_use]
    pub const fn cr_efficiency(self) -> f64 {
        match self {
            Self::TwoLevel | Self::ReturnToZero => 0.0,
            Self::MultiLevel(drive) => drive.cr_efficiency(),
        }
    }

    /// Dynamic (charge/discharge) loss (W) of this waveform driving `c_load_f` through `v_pp`
    /// at `freq_hz` and `duty`: [`crate::dynamic_switching_loss_w`], the crate's one formula.
    /// `NaN` for fewer than two levels.
    #[must_use]
    pub fn dynamic_loss_w(self, c_load_f: f64, v_pp: f64, freq_hz: f64, duty: f64) -> f64 {
        dynamic_switching_loss_w(
            c_load_f,
            v_pp,
            freq_hz,
            duty,
            self.n_levels(),
            self.cr_efficiency(),
        )
    }

    /// Voltage step (V) of one edge of this waveform at `v_pp`: `V_pp/(N − 1)`, every level
    /// being equally spaced (the whole swing for two levels, half for return-to-zero, a quarter
    /// for five levels). It sets the current an edge asks of the output (#1920). `NaN` for fewer
    /// than two levels.
    #[must_use]
    pub fn edge_step(self, v_pp: f64) -> f64 {
        match self.n_levels() {
            n if n >= 2 => v_pp / (n - 1) as f64,
            _ => f64::NAN,
        }
    }

    /// Time (s) the shortest-held level of this waveform gives the edge into it at `freq_hz`,
    /// before the next level is commanded: `dwell`'s [`DwellPattern::shortest_dwell_fraction`]
    /// of the period (#1920). Levels are not held equally long in general: the sine-following
    /// default holds 0 V for `T/6` in a return-to-zero wave and about `T/12.4` in a five-level
    /// one, against the `T/4` and `T/8` an equal split would give. An edge that has not settled
    /// by then never reaches its level. `NaN` for fewer than two levels or a pattern that does
    /// not fit the level count.
    #[must_use]
    pub fn step_time_s(self, freq_hz: f64, dwell: DwellPattern) -> f64 {
        dwell.shortest_dwell_fraction(self.n_levels()) / freq_hz
    }

    /// Dynamic loss as a fraction of the two-level `C·V_pp²` per cycle: 1, ½, or
    /// `½·(1 − η_cr·(1 − 2/(N − 1)))`.
    #[must_use]
    pub fn loss_factor(self) -> f64 {
        self.dynamic_loss_w(1.0, 1.0, 1.0, 1.0)
    }
}

/// Which of an IC's supported [`SwitchingScheme`]s a design drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LevelChoice {
    /// The IC's lowest-loss supported scheme (fewest levels on a tie).
    #[default]
    LowestLoss,
    /// The IC's supported scheme with exactly this many levels; ICs without one are skipped.
    Levels(usize),
}

/// Pick the scheme `choice` names from `supported` (ordered by level count); `None` if none fits.
#[must_use]
pub(crate) fn select_scheme(
    supported: impl IntoIterator<Item = SwitchingScheme>,
    choice: LevelChoice,
) -> Option<SwitchingScheme> {
    let mut supported = supported.into_iter();
    match choice {
        LevelChoice::LowestLoss => supported.reduce(|best, s| {
            if s.loss_factor() < best.loss_factor() {
                s
            } else {
                best
            }
        }),
        LevelChoice::Levels(n) => supported.find(|s| s.n_levels() == n),
    }
}
