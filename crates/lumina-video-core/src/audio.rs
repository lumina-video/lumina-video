//! Audio playback for video player.
//!
//! This module handles audio decoding and playback for video files.
//! It provides A/V synchronization, volume control, and mute toggle.
//!
//! # Architecture
//!
//! The audio system consists of:
//! - `AudioDecoder`: Extracts audio frames from video stream via FFmpeg
//! - `AudioPlayer`: Handles audio output via cpal with a lock-free ring buffer
//! - `AudioSync`: Synchronizes audio playback with video presentation
//!
//! Audio serves as the master clock for A/V sync - video frames are
//! presented relative to the audio playback position.

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Audio playback state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioState {
    /// Audio is not initialized
    Uninitialized,
    /// Audio is playing
    Playing,
    /// Audio is paused
    Paused,
    /// Audio playback error
    Error,
}

/// Configuration for audio playback.
#[derive(Debug, Clone)]
pub struct AudioConfig {
    /// Sample rate in Hz
    pub sample_rate: u32,
    /// Number of channels (1 = mono, 2 = stereo)
    pub channels: u16,
    /// Buffer size in samples
    pub buffer_size: u32,
}

/// Audio player handle for volume and mute control.
///
/// This is a lightweight handle that can be cloned and shared
/// between the video player and UI controls.
#[derive(Clone)]
pub struct AudioHandle {
    inner: Arc<AudioHandleInner>,
}

pub trait WallClock: Send + Sync {
    fn now_us(&self) -> u64;
}

struct SystemWallClock;

impl WallClock for SystemWallClock {
    fn now_us(&self) -> u64 {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_micros() as u64
    }
}

struct AudioHandleInner {
    wall: Arc<dyn WallClock>,
    clock_anchor_us: AtomicU64,
    wall_bounded: AtomicBool,
    paced_anchor_wall_us: AtomicU64,
    paced_anchor_pos_us: AtomicU64,
    largest_callback_us: AtomicU64,
    fastest_speed_bits: AtomicU32,
    /// Volume level (0-100)
    volume: AtomicU32,
    /// Whether audio is muted
    muted: AtomicBool,
    /// Whether audio is available for this video
    available: AtomicBool,
    /// Shared playback epoch (microseconds since UNIX epoch, 0 = not started)
    /// Set by video system when first frame is displayed, used by audio for position calculation
    playback_epoch_us: AtomicU64,
    /// Total samples played (consumed by audio callback) - for accurate position tracking
    samples_played: AtomicU64,
    /// Sample rate for converting samples to time
    sample_rate: AtomicU32,
    /// Number of channels (for sample-to-frame conversion)
    channels: AtomicU32,
    /// Base PTS of audio stream (first queued sample's PTS) + 1, for position calculation.
    /// Stored as value+1 so that PTS=0 is distinguishable from "unset" (which is 0).
    audio_base_pts_us_plus1: AtomicU64,
    audio_lead_us: AtomicU64,
    /// Stream PTS offset in microseconds: (audio_start_time - video_start_time).
    /// Used to normalize audio position when comparing against video PTS.
    /// Positive = audio stream starts after video, negative = audio starts before video.
    stream_pts_offset_us: AtomicI64,
    /// Video stream start time (stored as us+1, 0 = not set).
    /// Set by video player after video decoder init.
    video_start_time_us_plus1: AtomicU64,
    timeline_origin_us_plus1: AtomicU64,
    /// Direct position override in microseconds (for native platforms like macOS).
    /// When non-zero, position() returns this value instead of calculating from samples.
    /// This allows native players (AVPlayer, ExoPlayer) to directly report their position.
    native_position_us: AtomicU64,
    /// True when cpal callback detects sustained ring buffer underrun.
    /// Set by cpal callback (audio thread), read by FrameScheduler (UI thread).
    audio_stalled: AtomicBool,
    sink_silent: AtomicBool,
    bitstream: AtomicBool,
    speed_bits: AtomicU32,
    media_elapsed_q16: AtomicU64,
    output_delay_us: AtomicU64,
    user_delay_us: AtomicI64,
    underruns: AtomicU64,
    meter_frames: AtomicU64,
    meter_rms_milli: AtomicU32,
    meter_peak_milli: AtomicU32,
    output_name: std::sync::Mutex<Option<String>>,
    status: std::sync::Mutex<AudioStatus>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudioStatus {
    pub error: Option<String>,
    pub ended: bool,
    pub codec: Option<String>,
    pub source_rate: u32,
    pub source_channels: u32,
    pub bitrate: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AudioMeterReading {
    pub frames: u64,
    pub rms: f32,
    pub peak: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudioOutputReport {
    pub device: String,
    pub underruns: u64,
    pub queued_ms: u32,
}

impl AudioHandle {
    /// Creates a new audio handle.
    pub fn new() -> Self {
        Self::with_wall_clock(Arc::new(SystemWallClock))
    }

    pub fn with_wall_clock(wall: Arc<dyn WallClock>) -> Self {
        Self {
            inner: Arc::new(AudioHandleInner {
                wall,
                clock_anchor_us: AtomicU64::new(0),
                wall_bounded: AtomicBool::new(false),
                paced_anchor_wall_us: AtomicU64::new(0),
                paced_anchor_pos_us: AtomicU64::new(0),
                largest_callback_us: AtomicU64::new(0),
                fastest_speed_bits: AtomicU32::new(1.0f32.to_bits()),
                volume: AtomicU32::new(100),
                muted: AtomicBool::new(false),
                available: AtomicBool::new(false),
                playback_epoch_us: AtomicU64::new(0),
                samples_played: AtomicU64::new(0),
                sample_rate: AtomicU32::new(0),
                channels: AtomicU32::new(0),
                audio_base_pts_us_plus1: AtomicU64::new(0),
                audio_lead_us: AtomicU64::new(0),
                stream_pts_offset_us: AtomicI64::new(0),
                video_start_time_us_plus1: AtomicU64::new(0),
                timeline_origin_us_plus1: AtomicU64::new(0),
                native_position_us: AtomicU64::new(0),
                audio_stalled: AtomicBool::new(false),
                sink_silent: AtomicBool::new(false),
                bitstream: AtomicBool::new(false),
                speed_bits: AtomicU32::new(1.0f32.to_bits()),
                media_elapsed_q16: AtomicU64::new(0),
                output_delay_us: AtomicU64::new(0),
                user_delay_us: AtomicI64::new(0),
                underruns: AtomicU64::new(0),
                meter_frames: AtomicU64::new(0),
                meter_rms_milli: AtomicU32::new(0),
                meter_peak_milli: AtomicU32::new(0),
                output_name: std::sync::Mutex::new(None),
                status: std::sync::Mutex::new(AudioStatus::default()),
            }),
        }
    }

    /// Returns the current volume (0-100).
    pub fn volume(&self) -> u32 {
        self.inner.volume.load(Ordering::Relaxed)
    }

    /// Sets the volume (0-100).
    pub fn set_volume(&self, volume: u32) {
        self.inner.volume.store(volume.min(100), Ordering::Relaxed);
    }

    /// Returns whether audio is muted.
    pub fn is_muted(&self) -> bool {
        self.inner.muted.load(Ordering::Relaxed)
    }

    /// Sets the mute state.
    pub fn set_muted(&self, muted: bool) {
        self.inner.muted.store(muted, Ordering::Relaxed);
    }

    /// Toggles the mute state.
    pub fn toggle_mute(&self) {
        // Use fetch_xor for atomic toggle to avoid TOCTOU race condition
        self.inner.muted.fetch_xor(true, Ordering::Relaxed);
    }

    /// Returns the effective volume (0.0-1.0) accounting for mute.
    pub fn volume_applies(&self) -> bool {
        !self.inner.bitstream.load(Ordering::Relaxed)
    }

    pub fn set_bitstream(&self, bitstream: bool) {
        self.inner.bitstream.store(bitstream, Ordering::Relaxed);
    }

    pub fn effective_volume(&self) -> f32 {
        if self.is_muted() {
            0.0
        } else {
            self.volume() as f32 / 100.0
        }
    }

    /// Returns the current playback position.
    ///
    /// For native platforms (macOS AVPlayer), uses directly set position.
    /// For FFmpeg+cpal path, computes as: base_pts + samples_played_duration.
    /// Returns Duration::ZERO if playback epoch hasn't started (video not ready)
    /// or if base PTS hasn't been set yet.
    pub fn position(&self) -> Duration {
        // Gate on playback epoch - don't advance until video starts
        if self.inner.playback_epoch_us.load(Ordering::Acquire) == 0 {
            return Duration::ZERO;
        }

        // For native platforms, use directly set position if available
        let native_pos = self.inner.native_position_us.load(Ordering::Relaxed);
        if native_pos > 0 {
            return Duration::from_micros(native_pos);
        }

        // base_pts stored as value+1, so 0 means "unset" and PTS=0 works correctly
        let base_plus1 = self.inner.audio_base_pts_us_plus1.load(Ordering::Relaxed);
        if base_plus1 == 0 {
            return Duration::ZERO;
        }

        let base = Duration::from_micros(base_plus1 - 1);
        let position = base + self.media_elapsed();
        let user = self.inner.user_delay_us.load(Ordering::Relaxed);
        if user >= 0 {
            position + Duration::from_micros(user as u64)
        } else {
            position.saturating_sub(Duration::from_micros(user.unsigned_abs()))
        }
    }

    pub fn user_delay_ms(&self) -> i32 {
        (self.inner.user_delay_us.load(Ordering::Relaxed) / 1000) as i32
    }

    pub fn set_user_delay_ms(&self, ms: i32) {
        self.inner
            .user_delay_us
            .store(i64::from(ms) * 1000, Ordering::Relaxed);
    }

    pub fn device_reading(&self) -> Option<crate::media_clock::DeviceReading> {
        if !self.is_available() {
            return None;
        }
        self.consumed_reading()
    }

    pub fn consumed_reading(&self) -> Option<crate::media_clock::DeviceReading> {
        if self.playback_epoch().is_none() {
            return None;
        }
        let consumed = self.is_using_native_position() || self.samples_played() > 0;
        if !consumed || (self.audio_base_pts().is_none() && !self.is_using_native_position()) {
            return None;
        }
        Some(crate::media_clock::DeviceReading {
            position: self.position_for_sync(),
            drained: self.status().ended && self.is_audio_stalled(),
        })
    }

    pub fn underruns(&self) -> u64 {
        self.inner.underruns.load(Ordering::Relaxed)
    }

    pub fn set_underruns(&self, count: u64) {
        self.inner.underruns.store(count, Ordering::Relaxed);
    }

    pub fn set_output_name(&self, name: Option<String>) {
        *self.inner.output_name.lock().unwrap_or_else(|e| e.into_inner()) = name;
    }

    pub fn output_report(&self) -> Option<AudioOutputReport> {
        let device = self
            .inner
            .output_name
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()?;
        Some(AudioOutputReport {
            device,
            underruns: self.underruns(),
            queued_ms: self.output_delay().as_millis() as u32,
        })
    }

    pub fn status(&self) -> AudioStatus {
        self.inner.status.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn update_status(&self, f: impl FnOnce(&mut AudioStatus)) {
        f(&mut self.inner.status.lock().unwrap_or_else(|e| e.into_inner()));
    }

    pub fn report_start_failure(&self, reason: impl Into<String>) {
        self.update_status(|s| {
            if s.error.is_none() {
                s.error = Some(reason.into());
            }
        });
    }

    pub fn start_failed(&self) -> bool {
        let s = self.status();
        s.error.is_some() || s.ended || self.inner.sink_silent.load(Ordering::Relaxed)
    }

    pub fn set_sink_silent(&self, silent: bool) {
        self.inner.sink_silent.store(silent, Ordering::Relaxed);
    }

    pub fn feed_meter(&self, samples: &[f32], channels: u16) {
        if samples.is_empty() {
            return;
        }
        let mut peak = 0f32;
        let mut sum = 0f64;
        for s in samples {
            peak = peak.max(s.abs());
            sum += f64::from(*s) * f64::from(*s);
        }
        let rms = (sum / samples.len() as f64).sqrt();
        self.inner
            .meter_frames
            .fetch_add((samples.len() / usize::from(channels.max(1))) as u64, Ordering::Relaxed);
        self.inner
            .meter_rms_milli
            .store((rms * 1000.0) as u32, Ordering::Relaxed);
        self.inner
            .meter_peak_milli
            .fetch_max((peak.min(1.0) * 1000.0) as u32, Ordering::Relaxed);
    }

    pub fn meter(&self) -> AudioMeterReading {
        AudioMeterReading {
            frames: self.inner.meter_frames.load(Ordering::Relaxed),
            rms: self.inner.meter_rms_milli.load(Ordering::Relaxed) as f32 / 1000.0,
            peak: self.inner.meter_peak_milli.load(Ordering::Relaxed) as f32 / 1000.0,
        }
    }

    pub fn bound_to_wall_clock(&self) {
        self.inner.wall_bounded.store(true, Ordering::Relaxed);
    }

    pub fn note_callback_frames(&self, frames: usize) {
        let rate = u64::from(self.inner.sample_rate.load(Ordering::Relaxed));
        if rate == 0 {
            return;
        }
        let us = frames as u64 * 1_000_000 / rate;
        self.inner.largest_callback_us.fetch_max(us, Ordering::Relaxed);
    }

    pub fn clock_tolerance(&self) -> Duration {
        let callback = Duration::from_micros(self.inner.largest_callback_us.load(Ordering::Relaxed));
        callback * 2 + self.output_delay()
    }

    fn media_elapsed(&self) -> Duration {
        let raw = self.unbounded_media_elapsed();
        let anchor = self.inner.clock_anchor_us.load(Ordering::Acquire);
        if anchor == 0 || !self.inner.wall_bounded.load(Ordering::Relaxed) {
            return raw;
        }
        let wall_us = self.inner.wall.now_us().saturating_sub(anchor) as f64;
        let fastest = f32::from_bits(self.inner.fastest_speed_bits.load(Ordering::Relaxed)) as f64;
        let bound = Duration::from_micros((wall_us * fastest) as u64) + self.clock_tolerance();
        raw.min(bound)
    }

    fn unbounded_media_elapsed(&self) -> Duration {
        let sample_rate = self.inner.sample_rate.load(Ordering::Relaxed) as u128;
        let channels = self.inner.channels.load(Ordering::Relaxed) as u128;
        if sample_rate == 0 || channels == 0 {
            return Duration::ZERO;
        }
        let q16 = self.inner.media_elapsed_q16.load(Ordering::Relaxed) as u128;
        let us = q16 * 1_000_000 / ((sample_rate * channels) << 16);
        Duration::from_micros(us.min(u64::MAX as u128) as u64)
    }

    pub fn speed(&self) -> f32 {
        f32::from_bits(self.inner.speed_bits.load(Ordering::Relaxed))
    }

    pub fn set_speed(&self, speed: f32) {
        if crate::media_info::validate_speed(speed).is_ok() {
            self.inner
                .speed_bits
                .store(speed.to_bits(), Ordering::Relaxed);
            let fastest = f32::from_bits(self.inner.fastest_speed_bits.load(Ordering::Relaxed));
            if speed > fastest {
                self.inner
                    .fastest_speed_bits
                    .store(speed.to_bits(), Ordering::Relaxed);
            }
        }
    }

    fn reset_speed_anchor(&self) {
        self.inner.media_elapsed_q16.store(0, Ordering::Relaxed);
    }

    /// Returns true if position is coming from native player (AVPlayer, ExoPlayer).
    ///
    /// Native players set position directly via set_native_position().
    /// FFmpeg audio calculates position from samples_played.
    pub fn is_using_native_position(&self) -> bool {
        self.inner.native_position_us.load(Ordering::Relaxed) > 0
    }

    /// Sets the audio position directly (for native platforms like macOS).
    ///
    /// Native video players handle audio internally, so we can't track samples played.
    /// Instead, the video player updates this position based on its internal clock.
    /// For AVPlayer, this should be set from video frame PTS since AVPlayer keeps A/V in sync.
    pub fn set_native_position(&self, position: Duration) {
        self.inner
            .native_position_us
            .store(position.as_micros() as u64, Ordering::Relaxed);
    }

    /// Clears the native position (for seek/stop).
    pub fn clear_native_position(&self) {
        self.inner.native_position_us.store(0, Ordering::Relaxed);
        self.inner.paced_anchor_wall_us.store(0, Ordering::Relaxed);
    }

    pub fn set_paced_position(&self, position: Duration, lead: Duration) {
        let now = self.inner.wall.now_us();
        let pos_us = position.as_micros() as u64;
        if self.inner.paced_anchor_wall_us.load(Ordering::Relaxed) == 0 {
            self.inner.paced_anchor_pos_us.store(pos_us, Ordering::Relaxed);
            self.inner.paced_anchor_wall_us.store(now.max(1), Ordering::Relaxed);
        }
        let anchor_wall = self.inner.paced_anchor_wall_us.load(Ordering::Relaxed);
        let anchor_pos = self.inner.paced_anchor_pos_us.load(Ordering::Relaxed);
        let limit = anchor_pos
            + now.saturating_sub(anchor_wall)
            + lead.as_micros() as u64
            + self.output_delay().as_micros() as u64;
        self.set_native_position(Duration::from_micros(pos_us.min(limit)).max(Duration::from_micros(1)));
    }

    /// Sets the base PTS for audio position calculation (first sample's PTS).
    pub fn set_audio_base_pts(&self, pts: Duration) {
        let us = pts.as_micros() as u64;
        self.inner
            .audio_base_pts_us_plus1
            .store(us.saturating_add(1), Ordering::Relaxed);
    }

    pub fn set_audio_lead(&self, lead: Duration) {
        self.inner
            .audio_lead_us
            .store(lead.as_micros() as u64, Ordering::Relaxed);
    }

    pub fn audio_lead(&self) -> Duration {
        Duration::from_micros(self.inner.audio_lead_us.load(Ordering::Relaxed))
    }

    /// Returns the base PTS if set, or None.
    pub fn audio_base_pts(&self) -> Option<Duration> {
        let v = self.inner.audio_base_pts_us_plus1.load(Ordering::Relaxed);
        if v == 0 {
            None
        } else {
            Some(Duration::from_micros(v - 1))
        }
    }

    /// Clears the base PTS (for seek/stop).
    pub fn clear_audio_base_pts(&self) {
        self.inner
            .audio_base_pts_us_plus1
            .store(0, Ordering::Relaxed);
    }

    /// Sets the stream PTS offset (audio_start_time - video_start_time).
    ///
    /// This offset is used to normalize audio position when comparing against video PTS
    /// for A/V sync calculation. Call this after opening both audio and video streams.
    ///
    /// # Arguments
    /// * `audio_start` - Start time of the audio stream (first PTS)
    /// * `video_start` - Start time of the video stream (first PTS)
    pub fn set_stream_pts_offset(
        &self,
        audio_start: Option<Duration>,
        video_start: Option<Duration>,
    ) {
        let offset_us = match (audio_start, video_start) {
            (Some(a), Some(v)) => a.as_micros() as i64 - v.as_micros() as i64,
            _ => 0, // No offset if either stream lacks start time
        };
        self.inner
            .stream_pts_offset_us
            .store(offset_us, Ordering::Relaxed);

        if offset_us != 0 {
            tracing::info!(
                "Stream PTS offset: {}ms (audio_start={:?}, video_start={:?})",
                offset_us / 1000,
                audio_start,
                video_start
            );
        }
    }

    /// Returns the stream PTS offset in microseconds.
    pub fn stream_pts_offset_us(&self) -> i64 {
        self.inner.stream_pts_offset_us.load(Ordering::Relaxed)
    }

    /// Returns the audio position normalized to the video timeline.
    ///
    /// This adjusts the raw audio position by subtracting the stream PTS offset,
    /// making it directly comparable to video PTS for drift calculation.
    /// Use this for A/V sync comparison instead of raw `position()`.
    pub fn position_for_sync(&self) -> Duration {
        let raw_pos = self.position();
        let offset_us = self.inner.stream_pts_offset_us.load(Ordering::Relaxed);

        if offset_us == 0 {
            return raw_pos;
        }

        // Normalize: audio_position - offset = position_in_video_timeline
        let raw_us = raw_pos.as_micros() as i64;
        let normalized_us = raw_us - offset_us;
        Duration::from_micros(normalized_us.max(0) as u64)
    }

    /// Clears the stream PTS offset (for new video).
    pub fn clear_stream_pts_offset(&self) {
        self.inner.stream_pts_offset_us.store(0, Ordering::Relaxed);
    }

    /// Sets the video stream start time (call from video player after decoder init).
    ///
    /// This is stored so the audio thread can compute the PTS offset when it
    /// has the audio start time.
    pub fn set_video_start_time(&self, start_time: Option<Duration>) {
        let us_plus1 = start_time.map(|d| d.as_micros() as u64 + 1).unwrap_or(0);
        self.inner
            .video_start_time_us_plus1
            .store(us_plus1, Ordering::Relaxed);
    }

    pub fn set_timeline_origin(&self, origin: Option<Duration>) {
        let us_plus1 = origin.map(|d| d.as_micros() as u64 + 1).unwrap_or(0);
        self.inner
            .timeline_origin_us_plus1
            .store(us_plus1, Ordering::Relaxed);
    }

    pub fn timeline_origin(&self) -> Option<Duration> {
        match self.inner.timeline_origin_us_plus1.load(Ordering::Relaxed) {
            0 => None,
            v => Some(Duration::from_micros(v - 1)),
        }
    }

    /// Finalizes the stream PTS offset using the stored video start time.
    ///
    /// Call this from the audio thread after the audio decoder is initialized.
    /// This computes offset = audio_start - video_start.
    pub fn finalize_stream_pts_offset(&self, audio_start: Option<Duration>) {
        let video_us_plus1 = self.inner.video_start_time_us_plus1.load(Ordering::Relaxed);
        let video_start = if video_us_plus1 > 0 {
            Some(Duration::from_micros(video_us_plus1 - 1))
        } else {
            None
        };

        self.set_stream_pts_offset(audio_start, video_start);
    }

    /// Returns whether audio is available for this video.
    pub fn is_available(&self) -> bool {
        self.inner.available.load(Ordering::Relaxed)
    }

    /// Sets whether audio is available (internal use).
    pub fn set_available(&self, available: bool) {
        self.inner.available.store(available, Ordering::Relaxed);
    }

    /// Returns true when cpal callback detects sustained ring buffer underrun.
    pub fn output_delay(&self) -> Duration {
        Duration::from_micros(self.inner.output_delay_us.load(Ordering::Relaxed))
    }

    pub fn set_output_delay(&self, delay: Duration) {
        self.inner
            .output_delay_us
            .store(delay.as_micros() as u64, Ordering::Relaxed);
    }

    pub fn is_audio_stalled(&self) -> bool {
        self.inner.audio_stalled.load(Ordering::Acquire)
    }

    /// Sets the audio stall state (called from cpal callback or lifecycle resets).
    pub fn set_audio_stalled(&self, stalled: bool) {
        self.inner.audio_stalled.store(stalled, Ordering::Release);
    }

    /// Starts the shared playback epoch (call when first video frame is displayed).
    /// This coordinates audio and video clocks so they start from the same moment.
    ///
    /// Resets samples_played to 0 so we only count samples from this point forward,
    /// avoiding drift from samples played while waiting for video's first frame.
    pub fn start_playback_epoch(&self) {
        self.inner.samples_played.store(0, Ordering::Release);
        self.reset_speed_anchor();

        let now_us = self.inner.wall.now_us();
        self.inner.fastest_speed_bits.store(self.speed().to_bits(), Ordering::Relaxed);
        self.inner.clock_anchor_us.store(now_us, Ordering::Release);
        self.inner
            .playback_epoch_us
            .store(now_us, Ordering::Release);
    }

    /// Enables the playback epoch gate without resetting samples_played.
    ///
    /// Use this for late-binding (e.g., MoQ audio handle acquired after video
    /// already started). The cpal callback has been incrementing samples_played
    /// since audio began — resetting would erase real playback time and create
    /// a permanent offset.
    pub fn enable_playback_epoch(&self) {
        use std::time::{SystemTime, UNIX_EPOCH};

        // Don't reset samples_played — preserve the count from cpal callback
        if self.inner.playback_epoch_us.load(Ordering::Acquire) == 0 {
            let now_us = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_micros() as u64;
            self.inner
                .playback_epoch_us
                .store(now_us, Ordering::Release);
        }
    }

    /// Returns the playback epoch as an Instant-like duration since UNIX epoch.
    /// Returns None if epoch hasn't been set yet.
    pub fn playback_epoch(&self) -> Option<u64> {
        let epoch_us = self.inner.playback_epoch_us.load(Ordering::Acquire);
        if epoch_us == 0 {
            None
        } else {
            Some(epoch_us)
        }
    }

    /// Clears the playback epoch (for seek/stop).
    pub fn clear_playback_epoch(&self) {
        self.inner.playback_epoch_us.store(0, Ordering::Release);
    }

    // ========================================================================
    // Sample-based position tracking (callback-accurate)
    // ========================================================================

    /// Sets the audio format for sample-to-time conversion.
    pub fn set_audio_format(&self, sample_rate: u32, channels: u32) {
        self.inner.sample_rate.store(sample_rate, Ordering::Relaxed);
        self.inner.channels.store(channels, Ordering::Relaxed);
    }

    /// Returns the current audio channel count used for sample accounting.
    pub fn channels(&self) -> u32 {
        self.inner.channels.load(Ordering::Relaxed)
    }

    /// Increments the samples-played counter (called by audio callback).
    /// This should be called for each sample consumed by the audio device.
    #[inline]
    pub fn add_samples_played(&self, samples: u64) {
        self.inner
            .samples_played
            .fetch_add(samples, Ordering::Relaxed);
        let speed_q16 = (self.speed().max(0.0) as f64 * 65536.0) as u64;
        self.inner
            .media_elapsed_q16
            .fetch_add(samples.saturating_mul(speed_q16), Ordering::Relaxed);
    }

    /// Returns the total samples played since start/seek.
    pub fn samples_played(&self) -> u64 {
        self.inner.samples_played.load(Ordering::Relaxed)
    }

    /// Resets the samples-played counter (for seek/stop).
    pub fn reset_samples_played(&self) {
        self.inner.samples_played.store(0, Ordering::Relaxed);
        self.reset_speed_anchor();
    }

    pub fn samples_played_duration(&self) -> Duration {
        self.samples_duration(self.inner.samples_played.load(Ordering::Relaxed))
    }

    fn samples_duration(&self, samples: u64) -> Duration {
        let sample_rate = self.inner.sample_rate.load(Ordering::Relaxed) as u64;
        let channels = self.inner.channels.load(Ordering::Relaxed) as u64;

        if sample_rate == 0 || channels == 0 {
            return Duration::ZERO;
        }

        // samples is total individual samples, divide by channels for frames
        let frames = samples / channels;
        // Convert frames to microseconds: frames * 1_000_000 / sample_rate
        let us = frames * 1_000_000 / sample_rate;
        Duration::from_micros(us)
    }
}

impl Default for AudioHandle {
    fn default() -> Self {
        Self::new()
    }
}

/// Audio synchronization helper.
///
/// Uses audio playback position as the master clock for video frame timing.
/// When audio is not available, falls back to wall-clock time.
pub struct AudioSync {
    /// Audio handle for getting playback position
    audio: AudioHandle,
    /// Whether to use audio as master clock
    use_audio_clock: bool,
    /// Fallback start time when audio is not available
    fallback_start: std::time::Instant,
}

impl AudioSync {
    /// Creates a new audio sync helper.
    pub fn new(audio: AudioHandle) -> Self {
        Self {
            audio,
            use_audio_clock: true,
            fallback_start: std::time::Instant::now(),
        }
    }

    /// Returns the current playback position for frame timing.
    pub fn position(&self) -> Duration {
        if self.use_audio_clock && self.audio.is_available() {
            self.audio.position()
        } else {
            // Fallback to wall-clock time from start
            self.fallback_start.elapsed()
        }
    }

    /// Sets whether to use audio as the master clock.
    pub fn set_use_audio_clock(&mut self, use_audio: bool) {
        self.use_audio_clock = use_audio;
    }

    /// Returns whether audio clock is being used.
    pub fn using_audio_clock(&self) -> bool {
        self.use_audio_clock && self.audio.is_available()
    }
}

/// Decoded audio samples ready for playback.
#[derive(Clone)]
pub struct AudioSamples {
    /// Interleaved samples (f32, -1.0 to 1.0)
    pub data: Vec<f32>,
    /// Sample rate
    pub sample_rate: u32,
    /// Number of channels
    pub channels: u16,
    /// Presentation timestamp
    pub pts: Duration,
}

impl std::fmt::Debug for AudioSamples {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AudioSamples")
            .field("data_len", &self.data.len())
            .field("sample_rate", &self.sample_rate)
            .field("channels", &self.channels)
            .field("pts", &self.pts)
            .finish()
    }
}

// ============================================================================
// cpal-based audio player (macOS, Linux, Android)
// ============================================================================

#[cfg(any(
    target_os = "macos",
    target_os = "android",
    target_os = "windows",
    all(target_os = "linux", feature = "device-audio")
))]
mod cpal_impl {
    use super::*;
    use crate::audio_pump::OutputPump;
    use crate::audio_ring_buffer::{
        audio_ring_buffer, RingBufferConfig, RingBufferConsumer, RingBufferProducer,
    };
    use cpal::traits::{DeviceTrait, StreamTrait};
    use cpal::{FromSample, SampleFormat, SizedSample, I24};

    /// cpal-based audio player backed by a ring buffer.
    pub struct AudioPlayer {
        /// Shared audio handle for volume/mute/position control.
        handle: AudioHandle,
        session: crate::audio_buffer::TuningSession<cpal::Stream>,
        began: std::time::Instant,
        /// Device output sample rate in Hz.
        device_sample_rate: u32,
        channels: u16,
        /// Current playback state.
        state: AudioState,
        /// Shared flag: true while playback is active (read by cpal callback).
        playing: Arc<AtomicBool>,
    }

    impl AudioPlayer {
        /// Creates a new audio player backed by a ring buffer.
        ///
        /// `output_sample_rate` overrides the stream sample rate. When `Some(rate)`,
        /// the cpal stream runs at that rate and the OS audio system (CoreAudio,
        /// PulseAudio) resamples to the device's native rate transparently. Use this
        /// for MoQ where decoded audio is at the stream's rate. When `None`, the
        /// device's default rate is used (appropriate for VOD where FFmpeg already
        /// resamples to the device rate).
        ///
        /// Returns `(AudioPlayer, RingBufferProducer)` — the caller writes decoded PCM
        /// samples to the producer; the cpal callback reads from the consumer.
        ///
        /// The callback is dispatched to the device's native sample format at runtime
        /// (f32/i16/u16/etc.) based on `default_output_config().sample_format()`.
        pub fn new_ring_buffer(
            ring_config: RingBufferConfig,
            external_handle: Option<AudioHandle>,
            output_sample_rate: Option<u32>,
            policy: &crate::audio_buffer::AudioBufferPolicy,
        ) -> Result<(Self, RingBufferProducer), String> {
            Self::new_ring_buffer_with_channels(
                ring_config,
                external_handle,
                output_sample_rate,
                2,
                policy,
            )
        }

        pub fn device_max_channels() -> Result<u16, String> {
            let host = crate::audio_output::system_host();
            let device = crate::audio_output::open_output_device(&host)?;
            let default = device
                .default_output_config()
                .map_err(|e| format!("Failed to get default output config: {e}"))?;
            let max = device
                .supported_output_configs()
                .map(|configs| {
                    configs
                        .filter(|c| c.sample_format() == default.sample_format())
                        .map(|c| c.channels())
                        .max()
                        .unwrap_or(default.channels())
                })
                .unwrap_or(default.channels());
            Ok(max.max(default.channels()))
        }

        pub fn new_ring_buffer_with_channels(
            ring_config: RingBufferConfig,
            external_handle: Option<AudioHandle>,
            output_sample_rate: Option<u32>,
            wanted_channels: u16,
            policy: &crate::audio_buffer::AudioBufferPolicy,
        ) -> Result<(Self, RingBufferProducer), String> {
            let host = crate::audio_output::system_host();
            let device = crate::audio_output::open_output_device(&host)?;
            Self::new_ring_buffer_on_device(
                device,
                ring_config,
                external_handle,
                output_sample_rate,
                wanted_channels,
                policy,
            )
        }

        pub fn new_ring_buffer_on_device(
            device: cpal::Device,
            ring_config: RingBufferConfig,
            external_handle: Option<AudioHandle>,
            output_sample_rate: Option<u32>,
            wanted_channels: u16,
            policy: &crate::audio_buffer::AudioBufferPolicy,
        ) -> Result<(Self, RingBufferProducer), String> {
            let supported_config = device
                .default_output_config()
                .map_err(|e| format!("Failed to get default output config: {e}"))?;

            let device_sample_rate = supported_config.sample_rate();
            let sample_format = supported_config.sample_format();
            let device_channels = if wanted_channels > 2
                && is_sample_rate_supported(
                    &device,
                    wanted_channels,
                    sample_format,
                    output_sample_rate.unwrap_or(device_sample_rate),
                ) {
                wanted_channels
            } else {
                supported_config.channels().clamp(1, 2)
            };
            let mut stream_sample_rate = output_sample_rate.unwrap_or(device_sample_rate);

            if stream_sample_rate != device_sample_rate
                && !is_sample_rate_supported(
                    &device,
                    device_channels,
                    sample_format,
                    stream_sample_rate,
                )
            {
                tracing::warn!(
                    "Requested stream sample rate {}Hz not supported for {:?}/{}ch, falling back to device rate {}Hz",
                    stream_sample_rate,
                    sample_format,
                    device_channels,
                    device_sample_rate,
                );
                stream_sample_rate = device_sample_rate;
            }

            if device_channels < 2 {
                tracing::warn!(
                    "Audio device supports only {} channel(s), stereo will be downmixed",
                    device_channels
                );
            }

            // Build stream config: use device channels (clamped to 1-2).
            // Sample rate is either the caller's override (MoQ content rate) or device native.
            // cpal/OS audio handles resampling if stream rate != device native rate.
            let device_name = crate::audio_output::device_name_of(&device);
            let host_name = device.id().ok().map(|i| i.host().name()).unwrap_or("unknown");
            let server_host = crate::audio_buffer::is_server_host(host_name);
            let policy = &policy.with_server_floor(server_host.then(|| {
                crate::audio_buffer::first_window_floor(ring_config.prefill_samples, device_channels)
            }));
            let handle = external_handle.unwrap_or_default();
            handle.set_available(true);
            handle.set_output_name(Some(device_name.clone()));
            let playing = Arc::new(AtomicBool::new(false));
            let buffer_range = match supported_config.buffer_size() {
                cpal::SupportedBufferSize::Range { min, max } => Some((*min, *max)),
                cpal::SupportedBufferSize::Unknown => None,
            };
            let mut first_attempt = true;
            let (producer, stream, template, chosen) = loop {
                let stream_config = output_stream_config(
                    device_channels,
                    stream_sample_rate,
                    supported_config.buffer_size(),
                    &device_name,
                    policy,
                    first_attempt,
                );
                first_attempt = false;
                tracing::info!("Audio buffer size: {:?}", stream_config.buffer_size);
                let (producer, consumer) = audio_ring_buffer(ring_config.clone());
                let template = consumer.successor();
                match build_cpal_stream(
                    &device,
                    &stream_config,
                    sample_format,
                    consumer,
                    handle.clone(),
                    playing.clone(),
                    policy,
                ) {
                    Ok(stream) => {
                        let chosen = match stream_config.buffer_size {
                            cpal::BufferSize::Fixed(f) => crate::audio_buffer::BufferChoice::Fixed(f),
                            cpal::BufferSize::Default => crate::audio_buffer::BufferChoice::DeviceDefault,
                        };
                        break (producer, stream, template, chosen);
                    }
                    Err(error) => {
                        let cpal::BufferSize::Fixed(frames) = stream_config.buffer_size else {
                            if server_host {
                                policy.note_default_refused(&device_name, &error);
                                continue;
                            }
                            return Err(error);
                        };
                        if !is_buffer_size_error(&error) {
                            return Err(error);
                        }
                        tracing::warn!(
                            "Audio buffer {frames} frames refused on {device_name} ({error}), re-planning"
                        );
                        policy.note_refused(&device_name, frames, &error);
                    }
                }
            };

            let rebuild_device = device.clone();
            let rebuild_handle = handle.clone();
            let rebuild_playing = playing.clone();
            let rebuild_policy = policy.clone();
            let rebuild_name = device_name.clone();
            let session = crate::audio_buffer::TuningSession::new(
                &device_name,
                buffer_range,
                crate::audio_buffer::StreamTiming {
                    rate: stream_sample_rate,
                    ring_span: Duration::from_secs_f64(
                        ring_config.capacity_samples as f64
                            / (f64::from(stream_sample_rate) * f64::from(device_channels.max(1))),
                    ),
                },
                policy.clone(),
                chosen,
                stream,
                Box::new(move |choice| {
                    let was_playing = rebuild_playing.swap(false, Ordering::AcqRel);
                    let config = cpal::StreamConfig {
                        channels: device_channels,
                        sample_rate: stream_sample_rate,
                        buffer_size: match choice {
                            crate::audio_buffer::BufferChoice::Fixed(f) => cpal::BufferSize::Fixed(f),
                            crate::audio_buffer::BufferChoice::DeviceDefault => cpal::BufferSize::Default,
                        },
                    };
                    let built = build_cpal_stream(
                        &rebuild_device,
                        &config,
                        sample_format,
                        template.successor(),
                        rebuild_handle.clone(),
                        rebuild_playing.clone(),
                        &rebuild_policy,
                    );
                    match built {
                        Ok(stream) => {
                            tracing::info!("Audio stream on {rebuild_name} rebuilt with {choice:?}");
                            if was_playing {
                                if let Err(e) = stream.play() {
                                    return Err(format!("cpal stream play failed: {e}"));
                                }
                            }
                            rebuild_playing.store(was_playing, Ordering::Release);
                            Ok(stream)
                        }
                        Err(e) => {
                            rebuild_playing.store(was_playing, Ordering::Release);
                            Err(e)
                        }
                    }
                }),
            );

            if stream_sample_rate != device_sample_rate {
                tracing::info!(
                    "Audio player initialized (cpal, stream={}Hz, device={}Hz, {}ch, OS resampling)",
                    stream_sample_rate,
                    device_sample_rate,
                    device_channels,
                );
            } else {
                tracing::info!(
                    "Audio player initialized (cpal, {}Hz, {}ch)",
                    device_sample_rate,
                    device_channels,
                );
            }

            let player = Self {
                handle,
                session,
                began: std::time::Instant::now(),
                device_sample_rate: stream_sample_rate,
                channels: device_channels,
                state: AudioState::Paused,
                playing,
            };

            Ok((player, producer))
        }

        /// Queries the default output device sample rate without creating a stream.
        pub fn query_device_sample_rate() -> Result<u32, String> {
            let host = crate::audio_output::system_host();
            let device = crate::audio_output::open_output_device(&host)?;
            let config = device
                .default_output_config()
                .map_err(|e| format!("Failed to get default output config: {e}"))?;
            Ok(config.sample_rate())
        }

        /// Returns the device sample rate.
        pub fn device_sample_rate(&self) -> u32 {
            self.device_sample_rate
        }

        pub fn channels(&self) -> u16 {
            self.channels
        }

        /// Returns the audio handle for control.
        pub fn handle(&self) -> AudioHandle {
            self.handle.clone()
        }

        /// Returns the current state.
        pub fn state(&self) -> AudioState {
            self.state
        }

        pub fn tune(&mut self, refill_gap: Option<crate::audio_buffer::RefillGap>) -> Option<String> {
            let note = self
                .session
                .tick(self.began.elapsed(), self.handle.underruns(), refill_gap);
            if let Some(note) = &note {
                tracing::info!("Audio buffer tuning: {note}");
            }
            note
        }

        /// Starts audio playback.
        pub fn play(&mut self) {
            self.playing.store(true, Ordering::Release);
            if let Err(e) = self.session.sink().play() {
                tracing::error!("cpal stream play failed: {e}");
                self.handle
                    .report_start_failure(format!("cpal stream play failed: {e}"));
            }
            self.state = AudioState::Playing;
        }

        /// Pauses audio playback.
        pub fn pause(&mut self) {
            self.playing.store(false, Ordering::Release);
            // pause() may not be supported on all platforms — the playing atomic
            // in the callback handles it by filling silence
            let _ = self.session.sink().pause();
            self.state = AudioState::Paused;
        }
    }

    fn build_cpal_stream(
        device: &cpal::Device,
        config: &cpal::StreamConfig,
        sample_format: SampleFormat,
        consumer: RingBufferConsumer,
        handle: AudioHandle,
        playing: Arc<AtomicBool>,
        policy: &crate::audio_buffer::AudioBufferPolicy,
    ) -> Result<cpal::Stream, String> {
        match sample_format {
            SampleFormat::I8 => {
                build_cpal_stream_typed::<i8>(device, config, consumer, handle, playing, policy)
            }
            SampleFormat::I16 => {
                build_cpal_stream_typed::<i16>(device, config, consumer, handle, playing, policy)
            }
            SampleFormat::I24 => {
                build_cpal_stream_typed::<I24>(device, config, consumer, handle, playing, policy)
            }
            SampleFormat::I32 => {
                build_cpal_stream_typed::<i32>(device, config, consumer, handle, playing, policy)
            }
            SampleFormat::I64 => {
                build_cpal_stream_typed::<i64>(device, config, consumer, handle, playing, policy)
            }
            SampleFormat::U8 => {
                build_cpal_stream_typed::<u8>(device, config, consumer, handle, playing, policy)
            }
            SampleFormat::U16 => {
                build_cpal_stream_typed::<u16>(device, config, consumer, handle, playing, policy)
            }
            SampleFormat::U32 => {
                build_cpal_stream_typed::<u32>(device, config, consumer, handle, playing, policy)
            }
            SampleFormat::U64 => {
                build_cpal_stream_typed::<u64>(device, config, consumer, handle, playing, policy)
            }
            SampleFormat::F32 => {
                build_cpal_stream_typed::<f32>(device, config, consumer, handle, playing, policy)
            }
            SampleFormat::F64 => {
                build_cpal_stream_typed::<f64>(device, config, consumer, handle, playing, policy)
            }
            other => Err(format!("Unsupported output sample format: {other:?}")),
        }
    }

    fn build_cpal_stream_typed<T>(
        device: &cpal::Device,
        config: &cpal::StreamConfig,
        consumer: RingBufferConsumer,
        handle: AudioHandle,
        playing: Arc<AtomicBool>,
        policy: &crate::audio_buffer::AudioBufferPolicy,
    ) -> Result<cpal::Stream, String>
    where
        T: SizedSample + FromSample<f32>,
    {
        let mut pump = OutputPump::new(consumer, handle.clone(), config.channels as usize);
        handle.bound_to_wall_clock();
        let error_handle = handle;
        let config_channels = config.channels;
        let callback_policy = policy.clone();
        let samples_per_sec = u64::from(config.sample_rate) * u64::from(config.channels);

        let stream = device
            .build_output_stream(
                *config,
                move |data: &mut [T], info: &cpal::OutputCallbackInfo| {
                    callback_policy.note_callback_frames(data.len() / usize::from(config_channels.max(1)));
                    let ts = info.timestamp();
                    let delay = ts.playback.saturating_duration_since(ts.callback);
                    pump.set_device_delay(delay, device_delay_samples(delay, samples_per_sec));
                    pump.fill_with(data, playing.load(Ordering::Acquire), T::from_sample);
                },
                move |err| {
                    tracing::error!("cpal audio error: {err}");
                    error_handle.report_start_failure(format!("cpal audio error: {err}"));
                },
                None,
            )
            .map_err(|e| format!("Failed to build cpal stream: {e}"))?;

        stream.pause().ok(); // Start paused
        Ok(stream)
    }

    pub(crate) fn output_stream_config(
        channels: u16,
        sample_rate: u32,
        supported: &cpal::SupportedBufferSize,
        device_name: &str,
        policy: &crate::audio_buffer::AudioBufferPolicy,
        log_plan: bool,
    ) -> cpal::StreamConfig {
        cpal::StreamConfig {
            channels,
            sample_rate,
            buffer_size: device_buffer_size(supported, device_name, policy, log_plan),
        }
    }

    pub(crate) fn device_buffer_size(
        supported: &cpal::SupportedBufferSize,
        device_name: &str,
        policy: &crate::audio_buffer::AudioBufferPolicy,
        log_plan: bool,
    ) -> cpal::BufferSize {
        use crate::audio_buffer::BufferChoice;
        let range = match supported {
            cpal::SupportedBufferSize::Range { min, max } => Some((*min, *max)),
            cpal::SupportedBufferSize::Unknown => None,
        };
        let decision = policy.choose(device_name, range);
        if log_plan {
            for line in policy.describe_plan(device_name, range) {
                tracing::info!("Audio buffer plan: {line}");
            }
        }
        tracing::info!("Audio buffer: {}", decision.reason);
        match decision.choice {
            BufferChoice::Fixed(frames) => cpal::BufferSize::Fixed(frames),
            BufferChoice::DeviceDefault => cpal::BufferSize::Default,
        }
    }

    fn is_buffer_size_error(error: &str) -> bool {
        error.to_ascii_lowercase().contains("buffer size")
    }

    fn device_delay_samples(delay: Duration, samples_per_sec: u64) -> u64 {
        (delay.as_micros() as u64).saturating_mul(samples_per_sec) / 1_000_000
    }

    fn is_sample_rate_supported(
        device: &cpal::Device,
        channels: u16,
        sample_format: SampleFormat,
        sample_rate: u32,
    ) -> bool {
        let Ok(configs) = device.supported_output_configs() else {
            return false;
        };

        configs.into_iter().any(|cfg| {
            cfg.channels() == channels
                && cfg.sample_format() == sample_format
                && sample_rate >= cfg.min_sample_rate()
                && sample_rate <= cfg.max_sample_rate()
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn range(min: u32, max: u32) -> cpal::SupportedBufferSize {
            cpal::SupportedBufferSize::Range { min, max }
        }

        #[test]
        fn a_device_with_no_measured_history_starts_at_the_smallest_size_it_reports_and_a_rangeless_one_gets_its_default() {
            let policy = crate::audio_buffer::AudioBufferPolicy::default();
            let config =
                output_stream_config(2, 48_000, &range(128, 256), "unmeasured sink", &policy, false);
            assert_eq!(config.buffer_size, cpal::BufferSize::Fixed(128));
            assert_eq!(
                device_buffer_size(&cpal::SupportedBufferSize::Unknown, "unmeasured sink", &policy, false),
                cpal::BufferSize::Default
            );
        }

        #[test]
        fn a_forced_size_from_the_measurement_is_used_as_given() {
            let policy = crate::audio_buffer::AudioBufferPolicy::forcing(
                crate::audio_buffer::BufferChoice::Fixed(384),
            );
            assert_eq!(
                device_buffer_size(&range(1, 8192), "sink", &policy, false),
                cpal::BufferSize::Fixed(384)
            );
        }

        #[test]
        fn the_cpal_buffer_error_is_recognised_for_the_retry() {
            assert!(is_buffer_size_error(
                "Failed to build cpal stream: Buffer size 1024 is not in the supported range 128..=256"
            ));
            assert!(!is_buffer_size_error("Failed to build cpal stream: device busy"));
        }

        #[test]
        fn the_device_delay_counts_interleaved_samples_still_queued_in_the_server() {
            assert_eq!(
                device_delay_samples(Duration::from_millis(250), 96_000),
                24_000
            );
            assert_eq!(device_delay_samples(Duration::ZERO, 96_000), 0);
            assert_eq!(device_delay_samples(Duration::from_micros(10), 2), 0);
        }
    }
}

// ============================================================================
// Placeholder implementation (platforms without cpal support)
// ============================================================================

#[cfg(not(any(
    target_os = "macos",
    target_os = "android",
    target_os = "windows",
    all(target_os = "linux", feature = "device-audio")
)))]
mod placeholder_impl {
    use super::*;

    /// Placeholder audio player for unsupported platforms.
    pub struct AudioPlayer {
        handle: AudioHandle,
        #[allow(dead_code)]
        state: AudioState,
    }

    impl AudioPlayer {
        /// Returns the device sample rate (placeholder: returns 48000Hz).
        pub fn device_sample_rate(&self) -> u32 {
            48000
        }

        /// Returns the audio handle for control.
        pub fn handle(&self) -> AudioHandle {
            self.handle.clone()
        }

        /// Starts audio playback (no-op).
        pub fn play(&mut self) {}

        /// Pauses audio playback (no-op).
        pub fn pause(&mut self) {}

        /// Returns the current state.
        pub fn state(&self) -> AudioState {
            AudioState::Uninitialized
        }
    }
}

// Re-export the appropriate implementation
#[cfg(any(
    target_os = "macos",
    target_os = "android",
    target_os = "windows",
    all(target_os = "linux", feature = "device-audio")
))]
pub use cpal_impl::AudioPlayer;

#[cfg(not(any(
    target_os = "macos",
    target_os = "android",
    target_os = "windows",
    all(target_os = "linux", feature = "device-audio")
)))]
pub use placeholder_impl::AudioPlayer;

pub fn fill_interleaved<T: Copy>(
    data: &mut [T],
    channels: usize,
    convert: impl Fn(f32) -> T,
    mut next: impl FnMut() -> Option<f32>,
) -> bool {
    let silence = convert(0.0);
    let mut any_whole = false;
    for frame in data.chunks_mut(channels.max(1)) {
        let mut whole = true;
        for sample in frame.iter_mut() {
            match next() {
                Some(s) => *sample = convert(s),
                None => {
                    whole = false;
                    break;
                }
            }
        }
        if !whole {
            frame.fill(silence);
        }
        any_whole |= whole;
    }
    any_whole
}

#[cfg(test)]
mod tests {
    use super::*;

    struct StepWall(AtomicU64);

    impl WallClock for StepWall {
        fn now_us(&self) -> u64 {
            self.0.load(Ordering::Relaxed)
        }
    }

    #[test]
    fn a_passthrough_sink_that_reports_a_burst_cannot_move_the_clock_past_wall_time_plus_its_lead() {
        let wall = Arc::new(StepWall(AtomicU64::new(5_000_000)));
        let h = AudioHandle::with_wall_clock(wall.clone());
        h.start_playback_epoch();
        let lead = Duration::from_millis(120);
        h.set_paced_position(Duration::from_secs(100), lead);
        assert_eq!(h.position(), Duration::from_secs(100));
        wall.0.fetch_add(1_000_000, Ordering::Relaxed);
        h.set_paced_position(Duration::from_secs(160), lead);
        assert_eq!(h.position(), Duration::from_millis(101_120));
        wall.0.fetch_add(1_000_000, Ordering::Relaxed);
        h.set_paced_position(Duration::from_millis(102_050), lead);
        assert_eq!(h.position(), Duration::from_millis(102_050));
        h.clear_native_position();
        h.set_paced_position(Duration::from_secs(10), lead);
        assert_eq!(h.position(), Duration::from_secs(10));
    }

    #[test]
    fn the_user_delay_moves_the_clock_later_or_earlier() {
        let h = AudioHandle::new();
        h.set_audio_format(48_000, 2);
        h.set_audio_base_pts(Duration::from_secs(10));
        h.enable_playback_epoch();
        h.set_user_delay_ms(200);
        assert_eq!(h.position(), Duration::from_millis(10_200));
        h.set_user_delay_ms(-300);
        assert_eq!(h.position(), Duration::from_millis(9_700));
        h.set_user_delay_ms(0);
        assert_eq!(h.position(), Duration::from_secs(10));
    }

    #[test]
    fn a_200_ms_delay_moves_the_av_offset_by_200_ms_within_one_audio_period() {
        let period = Duration::from_secs_f64(256.0 / 48_000.0);
        let h = AudioHandle::new();
        h.set_audio_format(48_000, 2);
        h.set_audio_base_pts(Duration::from_secs(10));
        h.enable_playback_epoch();
        h.add_samples_played(48_000 * 2);
        let video_pts = Duration::from_secs(11);
        let before = h.position().abs_diff(video_pts);
        h.set_user_delay_ms(200);
        let after = h.position().abs_diff(video_pts);
        let moved = after.abs_diff(before);
        assert!(moved.abs_diff(Duration::from_millis(200)) <= period, "{moved:?}");
        h.add_samples_played(256 * 2);
        assert!(h.position() > video_pts + Duration::from_millis(200));
    }

    #[test]
    fn the_meter_counts_frames_and_keeps_the_peak() {
        let h = AudioHandle::new();
        h.feed_meter(&[0.5, -0.5, 0.25, 0.25], 2);
        let r = h.meter();
        assert_eq!(r.frames, 2);
        assert_eq!(r.peak, 0.5);
        assert!(r.rms > 0.3 && r.rms < 0.45, "{}", r.rms);
    }

    #[test]
    fn the_output_report_names_the_device_and_counts_underruns() {
        let h = AudioHandle::new();
        assert_eq!(h.output_report(), None);
        h.set_output_name(Some("HDMI".into()));
        h.set_underruns(3);
        h.set_output_delay(Duration::from_millis(40));
        let r = h.output_report().unwrap();
        assert_eq!((r.device.as_str(), r.underruns, r.queued_ms), ("HDMI", 3, 40));
    }

    #[test]
    fn speed_scales_the_audio_clock() {
        let h = AudioHandle::new();
        h.set_audio_format(48_000, 2);
        h.set_audio_base_pts(Duration::from_secs(10));
        h.enable_playback_epoch();
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_secs(11));
        h.set_speed(2.0);
        assert_eq!(h.speed(), 2.0);
        assert_eq!(h.position(), Duration::from_secs(11));
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_secs(13));
        h.set_speed(f32::NAN);
        h.set_speed(0.0);
        h.set_speed(-1.0);
        assert_eq!(h.speed(), 2.0);
    }

    #[test]
    fn the_audio_clock_stays_continuous_when_speed_changes() {
        let h = AudioHandle::new();
        h.set_audio_format(48_000, 2);
        h.set_audio_base_pts(Duration::from_secs(10));
        h.enable_playback_epoch();
        h.add_samples_played(48_000 * 2 * 60);
        assert_eq!(h.position(), Duration::from_secs(70));
        h.set_speed(2.0);
        assert_eq!(h.position(), Duration::from_secs(70));
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_secs(72));
        h.set_speed(1.0);
        assert_eq!(h.position(), Duration::from_secs(72));
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_secs(73));
        h.set_speed(0.5);
        assert_eq!(h.position(), Duration::from_secs(73));
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_millis(73_500));
    }

    #[test]
    fn a_seek_at_double_speed_keeps_the_clock_at_double_speed() {
        let h = AudioHandle::new();
        h.set_speed(2.0);
        h.reset_samples_played();
        h.set_audio_format(48_000, 2);
        h.set_audio_base_pts(Duration::from_secs(10));
        h.enable_playback_epoch();
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_secs(12));
    }

    #[test]
    fn starting_the_playback_epoch_drops_the_speed_history() {
        let h = AudioHandle::new();
        h.set_audio_format(48_000, 2);
        h.set_audio_base_pts(Duration::from_secs(10));
        h.enable_playback_epoch();
        h.add_samples_played(48_000 * 2 * 5);
        h.set_speed(2.0);
        h.start_playback_epoch();
        h.set_audio_base_pts(Duration::from_secs(100));
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_secs(102));
    }

    #[test]
    fn speeds_outside_the_supported_range_are_ignored() {
        let h = AudioHandle::new();
        h.set_audio_format(48_000, 2);
        h.set_audio_base_pts(Duration::ZERO);
        h.enable_playback_epoch();
        h.set_speed(f32::MAX);
        h.set_speed(4.5);
        h.set_speed(0.2);
        assert_eq!(h.speed(), 1.0);
        h.add_samples_played(48_000 * 2 * 2);
        assert_eq!(h.position(), Duration::from_secs(2));
        h.set_speed(4.0);
        h.set_speed(0.25);
        assert_eq!(h.speed(), 0.25);
    }

    #[test]
    fn a_reset_during_a_speed_change_cannot_leave_a_stale_clock() {
        let h = AudioHandle::new();
        h.set_audio_format(48_000, 2);
        h.set_audio_base_pts(Duration::from_secs(10));
        h.enable_playback_epoch();
        h.add_samples_played(48_000 * 2 * 60);
        h.set_speed(2.0);
        h.reset_samples_played();
        h.set_speed(1.0);
        assert_eq!(h.position(), Duration::from_secs(10));
        h.add_samples_played(48_000 * 2);
        assert_eq!(h.position(), Duration::from_secs(11));
    }

    #[test]
    fn wide_frames_are_copied_in_order_with_volume() {
        let mut source = (1..=12).map(|v| v as f32);
        let mut out = [0.0f32; 12];
        assert!(fill_interleaved(&mut out, 6, |s| s * 0.5, || source.next()));
        assert_eq!(
            out,
            [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
        );
    }

    #[test]
    fn a_short_wide_frame_is_silenced_and_stops_reading() {
        let mut source = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0].into_iter();
        let mut reads = 0;
        let mut out = [9.0f32; 12];
        assert!(fill_interleaved(
            &mut out,
            6,
            |s| s,
            || {
                reads += 1;
                source.next()
            }
        ));
        assert_eq!(&out[..6], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(&out[6..], &[0.0; 6]);
        assert_eq!(reads, 9);
        let mut empty = std::iter::empty::<f32>();
        let mut wide = [1.0f32; 16];
        assert!(!fill_interleaved(&mut wide, 8, |s| s, || empty.next()));
        assert_eq!(wide, [0.0; 16]);
    }

    #[test]
    fn volume_does_not_apply_to_a_bitstream() {
        let h = AudioHandle::new();
        assert!(h.volume_applies());
        h.set_bitstream(true);
        assert!(!h.volume_applies());
        h.set_bitstream(false);
        assert!(h.volume_applies());
    }

    #[test]
    fn test_audio_handle_volume() {
        let handle = AudioHandle::new();
        assert_eq!(handle.volume(), 100);

        handle.set_volume(50);
        assert_eq!(handle.volume(), 50);

        handle.set_volume(150); // Should clamp to 100
        assert_eq!(handle.volume(), 100);
    }

    #[test]
    fn test_audio_handle_mute() {
        let handle = AudioHandle::new();
        assert!(!handle.is_muted());
        assert_eq!(handle.effective_volume(), 1.0);

        handle.set_muted(true);
        assert!(handle.is_muted());
        assert_eq!(handle.effective_volume(), 0.0);

        handle.toggle_mute();
        assert!(!handle.is_muted());
    }
}
