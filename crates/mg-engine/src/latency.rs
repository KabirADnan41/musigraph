//! CPU-side latency histogram: analysis-publish (audio thread) to consume (render thread), nothing else.
//! It does NOT include WASAPI buffering, the FFT window, GPU present or display latency. Fixed buckets, no
//! per-frame allocation; the one summary line is printed once at exit (never per frame).

use std::time::Duration;

/// 0.5 ms buckets up to 32 ms; the last bucket collects everything slower.
const BUCKETS: usize = 64;
const STEP_US: u64 = 500;

pub struct LatencyHist {
    counts: [u32; BUCKETS],
    n: u64,
    max_us: u64,
}

impl Default for LatencyHist {
    fn default() -> Self {
        Self {
            counts: [0; BUCKETS],
            n: 0,
            max_us: 0,
        }
    }
}

impl LatencyHist {
    pub fn record(&mut self, d: Duration) {
        let us = u64::try_from(d.as_micros()).unwrap_or(u64::MAX);
        let b = usize::try_from(us / STEP_US).map_or(BUCKETS - 1, |b| b.min(BUCKETS - 1));
        self.counts[b] = self.counts[b].saturating_add(1);
        self.n += 1;
        self.max_us = self.max_us.max(us);
    }

    /// Upper edge (ms) of the bucket holding the percentile `p` in 0..1 (0 when empty).
    fn pct_ms(&self, p: f64) -> f32 {
        let target = ((self.n as f64 - 1.0).max(0.0) * p).round() as u64;
        let mut acc = 0u64;
        for (i, &c) in self.counts.iter().enumerate() {
            acc += u64::from(c);
            if acc > target {
                return (i as u64 + 1) as f32 * STEP_US as f32 / 1000.0;
            }
        }
        0.0
    }

    pub fn line(&self) -> String {
        format!(
            "LATENCY cpu publish_to_consume (analysis publish -> render consume; excludes capture buffer, FFT window, GPU and display): samples={} p50_ms<={:.1} p95_ms<={:.1} p99_ms<={:.1} max_ms={:.2}",
            self.n,
            self.pct_ms(0.5),
            self.pct_ms(0.95),
            self.pct_ms(0.99),
            self.max_us as f64 / 1000.0
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_follow_the_recorded_delays_and_the_tail_is_clamped() {
        let mut h = LatencyHist::default();
        assert_eq!(h.pct_ms(0.5), 0.0);
        for _ in 0..90 {
            h.record(Duration::from_micros(1200)); // bucket 2 -> edge 1.5 ms
        }
        for _ in 0..10 {
            h.record(Duration::from_millis(500)); // clamped into the last bucket
        }
        assert_eq!(h.pct_ms(0.5), 1.5);
        assert_eq!(h.pct_ms(0.99), 32.0);
        assert!(h.line().contains("samples=100") && h.line().contains("max_ms=500.00"));
    }
}
