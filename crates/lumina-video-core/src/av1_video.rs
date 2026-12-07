use std::collections::VecDeque;
use std::ptr::NonNull;
use std::time::Duration;

use matroska_demuxer::{Frame, TrackType};
use rav1d::include::dav1d::data::Dav1dData;
use rav1d::include::dav1d::dav1d::{Dav1dContext, Dav1dSettings};
use rav1d::include::dav1d::headers::DAV1D_PIXEL_LAYOUT_I420;
use rav1d::include::dav1d::picture::Dav1dPicture;
use rav1d::src::lib::{
    dav1d_close, dav1d_data_create, dav1d_data_unref, dav1d_default_settings, dav1d_flush,
    dav1d_get_picture, dav1d_open, dav1d_picture_unref, dav1d_send_data,
};

use crate::mkv::{self, MkvFile};
use crate::video::{
    CpuFrame, DecodedFrame, HwAccelType, PixelFormat, Plane, VideoDecoderBackend, VideoError,
    VideoFrame, VideoMetadata,
};

#[cfg(target_os = "macos")]
const EAGAIN: i32 = -35;
#[cfg(not(target_os = "macos"))]
const EAGAIN: i32 = -11;

pub struct Av1Decoder {
    file: MkvFile,
    track: u64,
    scale_ns: u64,
    ctx: Option<Dav1dContext>,
    frame: Frame,
    ready: VecDeque<VideoFrame>,
    metadata: VideoMetadata,
    eof: bool,
}

unsafe impl Send for Av1Decoder {}

impl Av1Decoder {
    pub fn new(url: &str) -> Result<Self, VideoError> {
        let file = mkv::open(url).map_err(|e| VideoError::DecoderInit(e.0))?;
        Self::from_file(file)
    }

    pub fn from_file(file: MkvFile) -> Result<Self, VideoError> {
        let track = mkv::first_track(&file, TrackType::Video, &["V_AV1"])
            .ok_or_else(|| VideoError::UnsupportedFormat("no AV1 video track".into()))?;
        let video = track
            .video()
            .ok_or_else(|| VideoError::DecoderInit("video track without video settings".into()))?;
        let scale_ns = file.info().timestamp_scale().get();
        let threads = 4;
        let delay: i32 = 1;
        let mut settings = std::mem::MaybeUninit::<Dav1dSettings>::uninit();
        let mut ctx: Option<Dav1dContext> = None;
        let status = unsafe {
            dav1d_default_settings(NonNull::new_unchecked(settings.as_mut_ptr()));
            let mut settings = settings.assume_init();
            settings.n_threads = threads;
            settings.max_frame_delay = delay;
            dav1d_open(
                Some(NonNull::from(&mut ctx)),
                Some(NonNull::from(&mut settings)),
            )
        };
        if status.0 != 0 || ctx.is_none() {
            return Err(VideoError::DecoderInit(format!(
                "rav1d open failed: {}",
                status.0
            )));
        }
        let frame_rate = track
            .default_duration()
            .map(|d| 1_000_000_000.0 / d.get() as f32)
            .filter(|f| f.is_finite() && *f > 0.0)
            .unwrap_or(30.0);
        let metadata = VideoMetadata {
            width: video.pixel_width().get() as u32,
            height: video.pixel_height().get() as u32,
            duration: mkv::container_duration(&file),
            frame_rate,
            codec: "av1".to_string(),
            pixel_aspect_ratio: 1.0,
            start_time: Some(Duration::ZERO),
        };
        let mut decoder = Self {
            file,
            track: track.track_number().get(),
            scale_ns,
            ctx,
            frame: Frame::default(),
            ready: VecDeque::new(),
            metadata,
            eof: false,
        };
        if let Some(private) = track.codec_private() {
            if private.len() > 4 {
                decoder.send(&private[4..], 0)?;
            }
        }
        Ok(decoder)
    }

    fn context(&self) -> Result<Dav1dContext, VideoError> {
        self.ctx
            .ok_or_else(|| VideoError::DecodeFailed("rav1d context closed".into()))
    }

    fn send(&mut self, bytes: &[u8], timestamp: i64) -> Result<(), VideoError> {
        let ctx = self.context()?;
        let mut data = std::mem::MaybeUninit::<Dav1dData>::zeroed();
        let ptr = data.as_mut_ptr();
        unsafe {
            let dst = dav1d_data_create(NonNull::new(ptr), bytes.len());
            if dst.is_null() {
                return Err(VideoError::DecodeFailed("rav1d data alloc failed".into()));
            }
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            (*ptr).m.timestamp = timestamp;
        }
        loop {
            let status = unsafe { dav1d_send_data(Some(ctx), NonNull::new(ptr)) };
            if status.0 == 0 {
                return Ok(());
            }
            if status.0 == EAGAIN {
                match self.try_picture()? {
                    Some(frame) => self.ready.push_back(frame),
                    None => continue,
                }
                continue;
            }
            unsafe { dav1d_data_unref(NonNull::new(ptr)) };
            return Err(VideoError::DecodeFailed(format!(
                "rav1d send failed: {}",
                status.0
            )));
        }
    }

    fn try_picture(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        let ctx = self.context()?;
        let mut picture = std::mem::MaybeUninit::<Dav1dPicture>::zeroed();
        let status = unsafe { dav1d_get_picture(Some(ctx), NonNull::new(picture.as_mut_ptr())) };
        if status.0 == EAGAIN {
            return Ok(None);
        }
        if status.0 != 0 {
            return Err(VideoError::DecodeFailed(format!(
                "rav1d picture failed: {}",
                status.0
            )));
        }
        let mut picture = unsafe { picture.assume_init() };
        let frame = self.convert(&picture);
        unsafe { dav1d_picture_unref(Some(NonNull::from(&mut picture))) };
        frame.map(Some)
    }

    fn convert(&self, picture: &Dav1dPicture) -> Result<VideoFrame, VideoError> {
        let w = picture.p.w as usize;
        let h = picture.p.h as usize;
        if picture.p.layout != DAV1D_PIXEL_LAYOUT_I420 {
            return Err(VideoError::UnsupportedFormat(format!(
                "AV1 chroma layout {:?} is not supported, only 4:2:0",
                picture.p.layout
            )));
        }
        let bytes_per_sample = match picture.p.bpc {
            8 => 1,
            10 | 12 => 2,
            other => {
                return Err(VideoError::UnsupportedFormat(format!(
                    "AV1 bit depth {other} is not supported"
                )))
            }
        };
        let shift = picture.p.bpc.saturating_sub(8) as u32;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mut planes = Vec::with_capacity(3);
        for (i, (pw, ph)) in [(w, h), (cw, ch), (cw, ch)].into_iter().enumerate() {
            let src = picture.data[i]
                .ok_or_else(|| VideoError::DecodeFailed("rav1d plane missing".into()))?
                .as_ptr() as *const u8;
            let stride = picture.stride[usize::from(i > 0)];
            let mut data = Vec::with_capacity(pw * ph);
            for row in 0..ph {
                let line = unsafe {
                    std::slice::from_raw_parts(
                        src.offset(row as isize * stride),
                        pw * bytes_per_sample,
                    )
                };
                if bytes_per_sample == 1 {
                    data.extend_from_slice(line);
                } else {
                    data.extend(
                        line.iter()
                            .step_by(2)
                            .zip(line.iter().skip(1).step_by(2))
                            .map(|(lo, hi)| (u16::from_le_bytes([*lo, *hi]) >> shift) as u8),
                    );
                }
            }
            planes.push(Plane { data, stride: pw });
        }
        let pts = mkv::ticks_to_duration(picture.m.timestamp.max(0) as u64, self.scale_ns);
        Ok(VideoFrame::new(
            pts,
            DecodedFrame::Cpu(CpuFrame::new(
                PixelFormat::Yuv420p,
                w as u32,
                h as u32,
                planes,
            )),
        ))
    }
}

impl Drop for Av1Decoder {
    fn drop(&mut self) {
        let mut ctx = self.ctx.take();
        unsafe { dav1d_close(Some(NonNull::from(&mut ctx))) };
    }
}

impl VideoDecoderBackend for Av1Decoder {
    fn open(url: &str) -> Result<Self, VideoError>
    where
        Self: Sized,
    {
        Self::new(url)
    }

    fn decode_next(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        loop {
            if let Some(frame) = self.ready.pop_front() {
                return Ok(Some(frame));
            }
            if let Some(frame) = self.try_picture()? {
                return Ok(Some(frame));
            }
            if self.eof {
                return Ok(None);
            }
            let more = mkv::next_frame_of(&mut self.file, self.track, &mut self.frame)
                .map_err(|e| VideoError::DecodeFailed(e.0))?;
            if !more {
                self.eof = true;
                continue;
            }
            let data = std::mem::take(&mut self.frame.data);
            let ts = self.frame.timestamp as i64;
            let sent = self.send(&data, ts);
            self.frame.data = data;
            sent?;
        }
    }

    fn seek(&mut self, position: Duration) -> Result<(), VideoError> {
        let ticks = mkv::duration_to_ticks(position, self.scale_ns);
        self.file
            .seek_keyframe(self.track, ticks)
            .map_err(|e| VideoError::SeekFailed(e.0))?;
        if let Some(ctx) = self.ctx {
            unsafe { dav1d_flush(ctx) };
        }
        self.ready.clear();
        self.eof = false;
        Ok(())
    }

    fn metadata(&self) -> &VideoMetadata {
        &self.metadata
    }

    fn hw_accel_type(&self) -> HwAccelType {
        HwAccelType::None
    }

    fn is_eof(&self) -> bool {
        self.eof && self.ready.is_empty()
    }
}
