use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{
    AudioOutputCaps, AudioPlan, BitstreamReader, PassthroughPlayer, PassthroughSink, Pump,
};
use crate::audio::AudioHandle;
use crate::frame_queue::DecodeCommand;
use crate::media_backend::MediaProviders;

pub struct PassthroughOutput {
    pub sink: Box<dyn PassthroughSink>,
    pub lip_sync_offset: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PassthroughExit {
    Stop,
    Pcm {
        track: Option<u32>,
        position: Duration,
        speed: f32,
        playing: bool,
    },
}

const MAX_LEAD: Duration = Duration::from_millis(120);
const IDLE_PAUSE: Duration = Duration::from_millis(32);

pub struct PassthroughThread<'a> {
    pub url: &'a str,
    pub providers: &'a MediaProviders,
    pub caps: &'a AudioOutputCaps,
    pub handle: &'a AudioHandle,
    pub commands: &'a crossbeam_channel::Receiver<DecodeCommand>,
    pub stop: &'a Arc<AtomicBool>,
}

fn open(
    reader: BitstreamReader,
    caps: &AudioOutputCaps,
    output: PassthroughOutput,
) -> Option<PassthroughPlayer<Box<dyn PassthroughSink>>> {
    if !matches!(
        super::plan_audio(&reader.source(), caps),
        AudioPlan::Passthrough { .. }
    ) {
        return None;
    }
    match PassthroughPlayer::open(reader, caps, output.sink) {
        Ok(mut player) => {
            player.set_lip_sync_offset(output.lip_sync_offset);
            Some(player)
        }
        Err(e) => {
            tracing::warn!("Audio passthrough refused, decoding to PCM: {e}");
            None
        }
    }
}

impl PassthroughThread<'_> {
    pub fn run(&self, output: PassthroughOutput) -> PassthroughExit {
        let pcm_from_start = PassthroughExit::Pcm {
            track: None,
            position: Duration::ZERO,
            speed: 1.0,
            playing: false,
        };
        let reader = match BitstreamReader::open_cancellable(
            self.url,
            self.providers,
            true,
            self.stop.clone(),
        ) {
            Ok(mut r) => {
                if let Some(origin) = self.handle.timeline_origin() {
                    r.adopt_origin(origin);
                }
                r
            }
            Err(e) => {
                tracing::warn!("Audio passthrough open failed: {e}");
                return pcm_from_start;
            }
        };
        let start_time = reader.stream().start_time;
        let Some(mut player) = open(reader, self.caps, output) else {
            return pcm_from_start;
        };
        self.handle.finalize_stream_pts_offset(start_time);
        self.handle.set_bitstream(true);
        tracing::info!(
            "Audio passthrough: {:?} on {:?}",
            player.codec(),
            player.carrier()
        );
        let exit = self.pump_loop(&mut player);
        self.handle.set_bitstream(false);
        self.handle.clear_native_position();
        drop(player.into_parts());
        exit
    }

    fn pump_loop(
        &self,
        player: &mut PassthroughPlayer<Box<dyn PassthroughSink>>,
    ) -> PassthroughExit {
        let mut playing = false;
        let mut wall: Option<(Instant, Duration)> = None;
        let mut track = None;
        let mut pending_seek: Option<Duration> = None;
        let resume_at =
            |pending: Option<Duration>| pending.unwrap_or_else(|| self.handle.position_for_sync());
        loop {
            if self.stop.load(Ordering::Acquire) {
                return PassthroughExit::Stop;
            }
            while let Ok(cmd) = self.commands.try_recv() {
                match cmd {
                    DecodeCommand::Stop => return PassthroughExit::Stop,
                    DecodeCommand::Play => playing = true,
                    DecodeCommand::Pause => {
                        playing = false;
                        wall = None;
                    }
                    DecodeCommand::Seek(position) => {
                        self.handle.clear_native_position();
                        wall = None;
                        pending_seek = Some(position);
                        if let Err(e) = player.seek(position) {
                            tracing::warn!("Audio passthrough seek failed: {e}");
                        }
                    }
                    DecodeCommand::SelectAudio(t) => {
                        let resume = resume_at(pending_seek);
                        match player.select_track(t, self.caps) {
                            Ok(AudioPlan::Passthrough { .. }) => {
                                track = Some(t);
                                wall = None;
                                self.handle.clear_native_position();
                            }
                            Ok(AudioPlan::Pcm { .. }) | Err(_) => {
                                return PassthroughExit::Pcm {
                                    track: Some(t),
                                    position: resume,
                                    speed: 1.0,
                                    playing,
                                };
                            }
                        }
                    }
                    DecodeCommand::SetSpeed(speed) if (speed - 1.0).abs() > f32::EPSILON => {
                        return PassthroughExit::Pcm {
                            track,
                            position: resume_at(pending_seek),
                            speed,
                            playing,
                        };
                    }
                    _ => {}
                }
            }
            player.set_muted(self.handle.is_muted());
            if !playing || self.handle.playback_epoch().is_none() {
                if let Err(e) = player.idle(IDLE_PAUSE) {
                    tracing::warn!("Audio passthrough sink: {e}");
                    std::thread::sleep(IDLE_PAUSE);
                }
                continue;
            }
            match player.pump() {
                Ok(Pump::Wrote) => {}
                Ok(Pump::Finished) => {
                    playing = false;
                    continue;
                }
                Err(e) => {
                    tracing::warn!("Audio passthrough: {e}");
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                }
            }
            let Some(position) = player.position() else {
                continue;
            };
            pending_seek = None;
            self.handle
                .set_paced_position(position.max(Duration::from_micros(1)), MAX_LEAD);
            let (since, from) = *wall.get_or_insert((Instant::now(), position));
            let ahead = position
                .saturating_sub(from)
                .saturating_sub(since.elapsed());
            if ahead > MAX_LEAD {
                std::thread::sleep(ahead - MAX_LEAD);
            }
        }
    }
}
