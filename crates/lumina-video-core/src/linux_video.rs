use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Metrics for tracking zero-copy fallback events.
///
/// When the zero-copy path fails and falls back to CPU copy, this struct
/// tracks the count and reason for regression monitoring.
#[derive(Debug, Default)]
pub struct ZeroCopyMetrics {
    /// Total number of frames processed via zero-copy path.
    pub zero_copy_frames: AtomicU64,
    /// Total number of frames that fell back to CPU copy.
    pub fallback_frames: AtomicU64,
    /// Whether we've already logged a warning about fallback (avoid spam).
    logged_fallback: AtomicBool,
}

impl ZeroCopyMetrics {
    /// Records a successful zero-copy frame and returns the new count.
    pub fn record_zero_copy(&self) -> u64 {
        self.zero_copy_frames.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Records a fallback to CPU copy with diagnostic information.
    #[allow(clippy::manual_is_multiple_of)] // Use modulo for stable Rust compatibility
    pub fn record_fallback(&self, reason: &str, modifier: u64, driver: &str) {
        self.fallback_frames.fetch_add(1, Ordering::Relaxed);

        let count = self.fallback_frames.load(Ordering::Relaxed);
        if !self.logged_fallback.swap(true, Ordering::Relaxed) || count % 100 == 0 {
            tracing::warn!(
                "Zero-copy fallback #{}: {} (modifier=0x{:016x}, driver={})",
                count,
                reason,
                modifier,
                driver
            );
        }
    }

    /// Returns the fallback rate as a percentage.
    pub fn fallback_rate(&self) -> f64 {
        let zero_copy = self.zero_copy_frames.load(Ordering::Relaxed) as f64;
        let fallback = self.fallback_frames.load(Ordering::Relaxed) as f64;
        let total = zero_copy + fallback;
        if total > 0.0 {
            (fallback / total) * 100.0
        } else {
            0.0
        }
    }

    /// Returns a snapshot of zero-copy metrics at this point in time.
    pub fn snapshot(&self) -> LinuxZeroCopyMetricsSnapshot {
        LinuxZeroCopyMetricsSnapshot {
            zero_copy_frames: self.zero_copy_frames.load(Ordering::Relaxed),
            fallback_frames: self.fallback_frames.load(Ordering::Relaxed),
        }
    }
}

/// Snapshot of Linux zero-copy metrics at a point in time.
///
/// This provides visibility into whether zero-copy DMABuf → Vulkan rendering
/// is working correctly, or if the system is falling back to CPU copy.
#[derive(Debug, Clone, Default)]
pub struct LinuxZeroCopyMetricsSnapshot {
    /// Total frames rendered via zero-copy DMABuf → Vulkan path.
    pub zero_copy_frames: u64,
    /// Total frames that fell back to CPU copy (VA-API unavailable or DMABuf import failed).
    pub fallback_frames: u64,
}

impl LinuxZeroCopyMetricsSnapshot {
    /// Returns the total number of frames processed.
    pub fn total_frames(&self) -> u64 {
        self.zero_copy_frames + self.fallback_frames
    }

    /// Returns the zero-copy success rate as a percentage (0-100).
    ///
    /// 100% means all frames used zero-copy, 0% means all used CPU fallback.
    pub fn zero_copy_percentage(&self) -> f64 {
        let total = self.total_frames() as f64;
        if total > 0.0 {
            (self.zero_copy_frames as f64 / total) * 100.0
        } else {
            0.0
        }
    }

    /// Returns the fallback rate as a percentage (0-100).
    ///
    /// This is the inverse of `zero_copy_percentage()`.
    /// Returns 0.0 when no frames have been processed.
    pub fn fallback_percentage(&self) -> f64 {
        let total = self.total_frames() as f64;
        if total > 0.0 {
            (self.fallback_frames as f64 / total) * 100.0
        } else {
            0.0
        }
    }

    /// Returns true if zero-copy is working (no fallbacks).
    pub fn is_zero_copy_active(&self) -> bool {
        self.zero_copy_frames > 0 && self.fallback_frames == 0
    }

    /// Returns a human-readable status string.
    pub fn status_string(&self) -> String {
        if self.total_frames() == 0 {
            "No frames rendered yet".to_string()
        } else if self.is_zero_copy_active() {
            format!(
                "✓ Zero-copy active ({} frames, 100%)",
                self.zero_copy_frames
            )
        } else {
            format!(
                "⚠ Partial fallback: {}/{} zero-copy ({:.1}%)",
                self.zero_copy_frames,
                self.total_frames(),
                self.zero_copy_percentage()
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_reports_zero_copy_and_fallback_rates() {
        let metrics = ZeroCopyMetrics::default();
        assert_eq!(metrics.snapshot().total_frames(), 0);
        assert_eq!(metrics.snapshot().status_string(), "No frames rendered yet");
        for _ in 0..3 {
            metrics.record_zero_copy();
        }
        assert!(metrics.snapshot().is_zero_copy_active());
        metrics.record_fallback("test", 0, "none");
        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.total_frames(), 4);
        assert!((snapshot.zero_copy_percentage() - 75.0).abs() < 1e-9);
        assert!((snapshot.fallback_percentage() - 25.0).abs() < 1e-9);
        assert!((metrics.fallback_rate() - 25.0).abs() < 1e-9);
        assert!(!snapshot.is_zero_copy_active());
    }
}
