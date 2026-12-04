use std::time::{Duration, Instant};

/// Wall time per phase for `--timings`; each lap is the time since the previous one.
pub struct Timings {
    enabled: bool,
    start: Instant,
    last: Instant,
    laps: Vec<(String, Duration)>,
}

impl Timings {
    pub fn new(enabled: bool) -> Self {
        let now = Instant::now();
        Self {
            enabled,
            start: now,
            last: now,
            laps: Vec::new(),
        }
    }

    pub fn lap(&mut self, label: &str) {
        let now = Instant::now();
        if self.enabled {
            self.laps.push((label.to_owned(), now - self.last));
        }
        self.last = now;
    }

    /// Adds the laps another thread timed while this one ran, labelled with that thread.
    pub fn absorb(&mut self, thread: &str, other: Timings) {
        let laps = other
            .laps
            .into_iter()
            .map(|(label, d)| (format!("  {thread}: {label}"), d));
        self.laps.extend(laps);
    }

    pub fn report(&self) {
        if !self.enabled {
            return;
        }
        for (label, elapsed) in &self.laps {
            eprintln!("{label:<34} {:>8.2} ms", elapsed.as_secs_f64() * 1e3);
        }
        let total = (self.last - self.start).as_secs_f64() * 1e3;
        eprintln!("{:<34} {total:>8.2} ms", "total (in process)");
    }
}
