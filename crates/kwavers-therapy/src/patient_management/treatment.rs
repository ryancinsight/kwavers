use super::encounter::EncounterId;
use crate::civil_time::plan_end;
use horae_civil_time::UtcTimestamp;
use kwavers_core::error::{KwaversError, KwaversResult};

/// Treatment plan status
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreatmentStatus {
    /// Plan created, not yet started
    Planned,
    /// In progress
    Active,
    /// Completed successfully
    Completed,
    /// Cancelled or abandoned
    Cancelled,
    /// On hold pending review
    OnHold,
}

impl TreatmentStatus {
    /// Get string representation
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Planned => "Planned",
            Self::Active => "Active",
            Self::Completed => "Completed",
            Self::Cancelled => "Cancelled",
            Self::OnHold => "On Hold",
        }
    }
}

/// Treatment plan
#[derive(Debug, Clone)]
pub struct PatientTreatmentPlan {
    /// Unique plan identifier
    pub plan_id: String,
    /// Associated encounter
    pub encounter_id: EncounterId,
    /// Treatment description
    pub treatment_description: String,
    /// Target indication (diagnosis)
    pub target_indication: String,
    /// Expected duration (days)
    pub expected_duration_days: u32,
    /// Start date (ISO 8601)
    pub start_date: String,
    /// Planned end date (ISO 8601)
    pub planned_end_date: String,
    /// Status
    pub status: TreatmentStatus,
    /// Number of planned sessions
    pub planned_sessions: u32,
    /// Completed sessions
    pub completed_sessions: u32,
    /// Clinical objectives
    pub objectives: Vec<String>,
    /// Success criteria
    pub success_criteria: Vec<String>,
}

impl PatientTreatmentPlan {
    /// Create a new treatment plan.
    ///
    /// # Panics
    /// Panics if the system clock or proposed plan extends outside the
    /// supported UTC calendar, or its duration cannot be stored in days.
    pub fn new(
        encounter_id: EncounterId,
        treatment_description: impl Into<String>,
        target_indication: impl Into<String>,
        planned_sessions: u32,
    ) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let duration_days = planned_sessions
            .checked_mul(7)
            .expect("planned treatment duration must fit in u32 days");
        let start = UtcTimestamp::now()
            .expect("system clock must be within the supported four-digit UTC calendar");
        let end = plan_end(start, duration_days)
            .expect("planned treatment end must be within the supported UTC calendar");

        Self {
            plan_id: format!("PLAN_{:08}", id),
            encounter_id,
            treatment_description: treatment_description.into(),
            target_indication: target_indication.into(),
            expected_duration_days: duration_days, // Estimate one session per week.
            start_date: start.to_string(),
            planned_end_date: end.to_string(),
            status: TreatmentStatus::Planned,
            planned_sessions,
            completed_sessions: 0,
            objectives: Vec::new(),
            success_criteria: Vec::new(),
        }
    }

    /// Add an objective
    pub fn add_objective(&mut self, objective: impl Into<String>) {
        self.objectives.push(objective.into());
    }

    /// Add success criteria
    pub fn add_success_criteria(&mut self, criteria: impl Into<String>) {
        self.success_criteria.push(criteria.into());
    }

    /// Mark a session as completed
    /// # Errors
    /// - Returns `KwaversError::InvalidInput` if the precondition for invalid or out-of-range input parameters is violated.
    ///
    pub fn complete_session(&mut self) -> KwaversResult<()> {
        if self.completed_sessions >= self.planned_sessions {
            return Err(KwaversError::InvalidInput(
                "All planned sessions already completed".to_owned(),
            ));
        }

        self.completed_sessions += 1;

        if self.completed_sessions == self.planned_sessions {
            self.status = TreatmentStatus::Completed;
        } else if self.status == TreatmentStatus::Planned {
            self.status = TreatmentStatus::Active;
        }

        Ok(())
    }
}

#[cfg(test)]
mod civil_time_contract {
    use super::*;

    #[test]
    fn public_plan_stamps_one_anchor_for_start_and_end() {
        let plan = PatientTreatmentPlan::new(EncounterId::new("test"), "Test", "Test", 2);
        let start: UtcTimestamp = plan.start_date.parse().unwrap();
        let end: UtcTimestamp = plan.planned_end_date.parse().unwrap();
        assert_eq!(end.unix_seconds() - start.unix_seconds(), 14 * 86_400);
        assert_eq!(end.subsec_nanoseconds(), start.subsec_nanoseconds());
    }
}
