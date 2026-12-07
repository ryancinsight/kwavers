use horae_civil_time::UtcTimestamp;

const SECONDS_PER_DAY: i64 = 86_400;

/// Stamp an event with the full UTC instant rather than today's midnight.
pub(crate) fn iso8601_now() -> String {
    UtcTimestamp::now()
        .expect("system clock must be within the supported four-digit UTC calendar")
        .to_string()
}

/// The plan advances by whole UTC days from its recorded starting instant.
pub(crate) fn plan_end(start: UtcTimestamp, days: u32) -> Option<UtcTimestamp> {
    let seconds = start
        .unix_seconds()
        .checked_add(i64::from(days) * SECONDS_PER_DAY)?;
    UtcTimestamp::from_unix_parts(seconds, start.subsec_nanoseconds()).ok()
}

/// A legacy date-only limit expires at the start of that UTC day.
pub(crate) fn expiration(text: &str) -> Option<UtcTimestamp> {
    let instant: UtcTimestamp = if text.len() == 10 {
        format!("{text}T00:00:00Z").parse().ok()?
    } else {
        text.parse().ok()?
    };
    // The SystemTime clock cannot represent leap seconds; reject these inputs
    // rather than treating any parsed insertion as a valid expiry.
    (!instant.is_leap_second()).then_some(instant)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planning_rolls_over_leap_days_and_year_end_without_losing_time() {
        for (start, end) in [
            ("2024-02-28T21:15:20.5Z", "2024-02-29T21:15:20.5Z"),
            ("2026-12-31T21:15:20.5Z", "2027-01-01T21:15:20.5Z"),
        ] {
            let actual = plan_end(start.parse().unwrap(), 1).unwrap();
            assert_eq!(actual, end.parse().unwrap());
        }
    }

    #[test]
    fn plans_outside_the_storable_calendar_are_refused() {
        let last_day = "9999-12-31T23:00:00Z".parse().unwrap();
        assert!(plan_end(last_day, 1).is_none());
    }

    #[test]
    fn dates_are_exclusive_at_utc_midnight() {
        assert_eq!(
            expiration("2024-02-29"),
            Some("2024-02-29T00:00:00Z".parse().unwrap())
        );
        assert!(expiration("2026-02-29").is_none());
        assert!(expiration("2026-12-04T23:30:00").is_none());
    }
}
