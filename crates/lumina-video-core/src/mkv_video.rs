use std::collections::BTreeMap;
use std::ffi::{c_void, CString};
use std::ptr;
use std::sync::Arc;
use std::time::Duration;

use matroska_demuxer::{Frame, TrackEntry, TrackType};
use parking_lot::Mutex;

use crate::mkv::{self, MkvFile};
use crate::video::{
    CpuFrame, DecodedFrame, HwAccelType, MacOSGpuSurface, PixelFormat, Plane, VideoDecoderBackend,
    VideoError, VideoFrame, VideoMetadata,
};

const VIDEO_CODECS: &[&str] = &["V_MPEG4/ISO/AVC", "V_MPEGH/ISO/HEVC", "V_VP9"];
const FOURCC_VP9: u32 = 0x7670_3039;
const BGRA: i32 = 0x4247_5241;

#[repr(C)]
#[derive(Clone, Copy)]
struct CMTime {
    value: i64,
    timescale: i32,
    flags: u32,
    epoch: i64,
}

impl CMTime {
    fn new(value: i64, timescale: i32) -> Self {
        Self {
            value,
            timescale,
            flags: 1,
            epoch: 0,
        }
    }

    fn invalid() -> Self {
        Self {
            value: 0,
            timescale: 0,
            flags: 0,
            epoch: 0,
        }
    }
}

#[repr(C)]
struct CMSampleTimingInfo {
    duration: CMTime,
    presentation_time_stamp: CMTime,
    decode_time_stamp: CMTime,
}

type OutputCallback =
    extern "C" fn(*mut c_void, *mut c_void, i32, u32, *mut c_void, CMTime, CMTime);

#[repr(C)]
struct CallbackRecord {
    callback: Option<OutputCallback>,
    refcon: *mut c_void,
}

#[repr(C)]
struct CFDictionaryKeyCallBacks {
    _opaque: [usize; 5],
}

#[repr(C)]
struct CFDictionaryValueCallBacks {
    _opaque: [usize; 5],
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFRelease(cf: *const c_void);
    fn CFRetain(cf: *const c_void) -> *const c_void;
    fn CFNumberCreate(
        allocator: *const c_void,
        the_type: isize,
        value: *const c_void,
    ) -> *const c_void;
    fn CFDataCreate(allocator: *const c_void, bytes: *const u8, length: isize) -> *const c_void;
    fn CFStringCreateWithCString(
        allocator: *const c_void,
        c_str: *const i8,
        encoding: u32,
    ) -> *const c_void;
    fn CFDictionaryCreateMutable(
        allocator: *const c_void,
        capacity: isize,
        key_callbacks: *const CFDictionaryKeyCallBacks,
        value_callbacks: *const CFDictionaryValueCallBacks,
    ) -> *mut c_void;
    fn CFDictionarySetValue(dict: *mut c_void, key: *const c_void, value: *const c_void);
    static kCFTypeDictionaryKeyCallBacks: CFDictionaryKeyCallBacks;
    static kCFTypeDictionaryValueCallBacks: CFDictionaryValueCallBacks;
    static kCFAllocatorNull: *const c_void;
    static kCFBooleanTrue: *const c_void;
}

#[link(name = "CoreVideo", kind = "framework")]
extern "C" {
    fn CVPixelBufferGetIOSurface(pixel_buffer: *const c_void) -> *mut c_void;
    static kCVPixelBufferPixelFormatTypeKey: *const c_void;
    static kCVPixelBufferIOSurfacePropertiesKey: *const c_void;
    static kCVPixelBufferMetalCompatibilityKey: *const c_void;
}

#[link(name = "CoreMedia", kind = "framework")]
extern "C" {
    fn CMVideoFormatDescriptionCreateFromH264ParameterSets(
        allocator: *const c_void,
        count: usize,
        pointers: *const *const u8,
        sizes: *const usize,
        nal_length: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn CMVideoFormatDescriptionCreateFromHEVCParameterSets(
        allocator: *const c_void,
        count: usize,
        pointers: *const *const u8,
        sizes: *const usize,
        nal_length: i32,
        extensions: *const c_void,
        out: *mut *mut c_void,
    ) -> i32;
    fn CMVideoFormatDescriptionCreate(
        allocator: *const c_void,
        codec_type: u32,
        width: i32,
        height: i32,
        extensions: *const c_void,
        out: *mut *mut c_void,
    ) -> i32;
    fn CMBlockBufferCreateWithMemoryBlock(
        structure_allocator: *const c_void,
        memory_block: *mut c_void,
        block_length: usize,
        block_allocator: *const c_void,
        custom_block_source: *const c_void,
        offset: usize,
        data_length: usize,
        flags: u32,
        out: *mut *mut c_void,
    ) -> i32;
    fn CMSampleBufferCreate(
        allocator: *const c_void,
        data_buffer: *mut c_void,
        data_ready: bool,
        make_ready: *const c_void,
        make_ready_refcon: *mut c_void,
        format: *mut c_void,
        num_samples: i64,
        num_timing: i64,
        timing: *const CMSampleTimingInfo,
        num_sizes: i64,
        sizes: *const usize,
        out: *mut *mut c_void,
    ) -> i32;
}

#[link(name = "VideoToolbox", kind = "framework")]
extern "C" {
    fn VTDecompressionSessionCreate(
        allocator: *const c_void,
        format: *mut c_void,
        specification: *const c_void,
        destination_attributes: *const c_void,
        callback: *const CallbackRecord,
        out: *mut *mut c_void,
    ) -> i32;
    fn VTDecompressionSessionDecodeFrame(
        session: *mut c_void,
        sample: *mut c_void,
        flags: u32,
        source_refcon: *mut c_void,
        info_out: *mut u32,
    ) -> i32;
    fn VTDecompressionSessionWaitForAsynchronousFrames(session: *mut c_void) -> i32;
    fn VTDecompressionSessionInvalidate(session: *mut c_void);
    fn VTRegisterSupplementalVideoDecoderIfAvailable(codec_type: u32);
}

struct PixelBuffer(*mut c_void);

// SAFETY: a CVPixelBuffer is immutable once produced and CoreFoundation retain counts are atomic.
unsafe impl Send for PixelBuffer {}
unsafe impl Sync for PixelBuffer {}

impl Drop for PixelBuffer {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: the pointer was retained when this wrapper was made.
            unsafe { CFRelease(self.0) };
        }
    }
}

#[derive(Default)]
struct Shared {
    frames: Mutex<Vec<(u64, PixelBuffer)>>,
    error: Mutex<Option<i32>>,
}

extern "C" fn on_frame(
    refcon: *mut c_void,
    _source: *mut c_void,
    status: i32,
    _flags: u32,
    image: *mut c_void,
    pts: CMTime,
    _duration: CMTime,
) {
    // SAFETY: refcon is the Arc<Shared> pointer handed to the session and kept alive until
    // the session is invalidated in Drop.
    let shared = unsafe { &*(refcon as *const Shared) };
    if status != 0 {
        *shared.error.lock() = Some(status);
        return;
    }
    if image.is_null() {
        return;
    }
    // SAFETY: image is a valid CVPixelBufferRef for the duration of the callback.
    unsafe { CFRetain(image) };
    let nanos = if pts.timescale > 0 {
        (pts.value as i128 * 1_000_000_000 / pts.timescale as i128).max(0) as u64
    } else {
        0
    };
    shared.frames.lock().push((nanos, PixelBuffer(image)));
}

fn be16(data: &[u8], pos: usize) -> Option<usize> {
    Some(u16::from_be_bytes([*data.get(pos)?, *data.get(pos + 1)?]) as usize)
}

fn avcc_sets(private: &[u8]) -> Option<(Vec<&[u8]>, i32)> {
    let nal_length = (private.get(4)? & 3) as i32 + 1;
    let mut pos = 5;
    let mut sets = Vec::new();
    let sps = (private.get(pos)? & 0x1f) as usize;
    pos += 1;
    for _ in 0..sps {
        let len = be16(private, pos)?;
        sets.push(private.get(pos + 2..pos + 2 + len)?);
        pos += 2 + len;
    }
    let pps = *private.get(pos)? as usize;
    pos += 1;
    for _ in 0..pps {
        let len = be16(private, pos)?;
        sets.push(private.get(pos + 2..pos + 2 + len)?);
        pos += 2 + len;
    }
    Some((sets, nal_length))
}

fn hvcc_sets(private: &[u8]) -> Option<(Vec<&[u8]>, i32)> {
    let nal_length = (private.get(21)? & 3) as i32 + 1;
    let arrays = *private.get(22)? as usize;
    let mut pos = 23;
    let mut sets = Vec::new();
    for _ in 0..arrays {
        let kind = private.get(pos)? & 0x3f;
        let count = be16(private, pos + 1)?;
        pos += 3;
        for _ in 0..count {
            let len = be16(private, pos)?;
            let nal = private.get(pos + 2..pos + 2 + len)?;
            if matches!(kind, 32..=34) {
                sets.push(nal);
            }
            pos += 2 + len;
        }
    }
    Some((sets, nal_length))
}

fn vpcc_box(_track: &TrackEntry) -> Vec<u8> {
    let mut body = vec![1u8, 0, 0, 0];
    body.push(0);
    body.push(0);
    body.push(8 << 4 | 1 << 1);
    body.extend_from_slice(&[1, 1, 1]);
    body.extend_from_slice(&0u16.to_be_bytes());
    body
}

fn cf_string(s: &str) -> *const c_void {
    let c = CString::new(s).unwrap_or_default();
    // SAFETY: c is a valid NUL terminated string; 0x0800_0100 is kCFStringEncodingUTF8.
    unsafe { CFStringCreateWithCString(ptr::null(), c.as_ptr(), 0x0800_0100) }
}

fn new_dict() -> *mut c_void {
    // SAFETY: the callback tables are CoreFoundation statics.
    unsafe {
        CFDictionaryCreateMutable(
            ptr::null(),
            0,
            &kCFTypeDictionaryKeyCallBacks,
            &kCFTypeDictionaryValueCallBacks,
        )
    }
}

fn format_description(
    track: &TrackEntry,
    width: u32,
    height: u32,
) -> Result<*mut c_void, VideoError> {
    let private = track.codec_private().unwrap_or(&[]);
    let mut out: *mut c_void = ptr::null_mut();
    let fail =
        |what: &str, status: i32| VideoError::DecoderInit(format!("{what}: OSStatus {status}"));
    match track.codec_id() {
        "V_MPEG4/ISO/AVC" => {
            let (sets, nal) =
                avcc_sets(private).ok_or_else(|| VideoError::DecoderInit("bad avcC".into()))?;
            let pointers: Vec<*const u8> = sets.iter().map(|s| s.as_ptr()).collect();
            let sizes: Vec<usize> = sets.iter().map(|s| s.len()).collect();
            // SAFETY: pointers and sizes describe slices that outlive the call.
            let status = unsafe {
                CMVideoFormatDescriptionCreateFromH264ParameterSets(
                    ptr::null(),
                    sets.len(),
                    pointers.as_ptr(),
                    sizes.as_ptr(),
                    nal,
                    &mut out,
                )
            };
            if status != 0 {
                return Err(fail("h264 format description", status));
            }
        }
        "V_MPEGH/ISO/HEVC" => {
            let (sets, nal) =
                hvcc_sets(private).ok_or_else(|| VideoError::DecoderInit("bad hvcC".into()))?;
            let pointers: Vec<*const u8> = sets.iter().map(|s| s.as_ptr()).collect();
            let sizes: Vec<usize> = sets.iter().map(|s| s.len()).collect();
            // SAFETY: pointers and sizes describe slices that outlive the call.
            let status = unsafe {
                CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                    ptr::null(),
                    sets.len(),
                    pointers.as_ptr(),
                    sizes.as_ptr(),
                    nal,
                    ptr::null(),
                    &mut out,
                )
            };
            if status != 0 {
                return Err(fail("hevc format description", status));
            }
        }
        "V_VP9" => {
            let vpcc = vpcc_box(track);
            // SAFETY: all CF objects created here are released below.
            let status = unsafe {
                VTRegisterSupplementalVideoDecoderIfAvailable(FOURCC_VP9);
                let atoms = new_dict();
                let key = cf_string("vpcC");
                let data = CFDataCreate(ptr::null(), vpcc.as_ptr(), vpcc.len() as isize);
                CFDictionarySetValue(atoms, key, data);
                let extensions = new_dict();
                let atoms_key = cf_string("SampleDescriptionExtensionAtoms");
                CFDictionarySetValue(extensions, atoms_key, atoms);
                let status = CMVideoFormatDescriptionCreate(
                    ptr::null(),
                    FOURCC_VP9,
                    width as i32,
                    height as i32,
                    extensions,
                    &mut out,
                );
                CFRelease(extensions);
                CFRelease(atoms_key);
                CFRelease(atoms);
                CFRelease(data);
                CFRelease(key);
                status
            };
            if status != 0 {
                return Err(fail("vp9 format description", status));
            }
        }
        other => {
            return Err(VideoError::DecoderInit(format!(
                "codec {other} has no VideoToolbox decoder"
            )))
        }
    }
    if out.is_null() {
        return Err(VideoError::DecoderInit("null format description".into()));
    }
    Ok(out)
}

fn destination_attributes() -> *mut c_void {
    // SAFETY: every value is released after being stored (the dictionary retains them).
    unsafe {
        let dict = new_dict();
        let format = BGRA;
        let number = CFNumberCreate(ptr::null(), 3, &format as *const i32 as *const c_void);
        CFDictionarySetValue(dict, kCVPixelBufferPixelFormatTypeKey, number);
        CFRelease(number);
        let surface = new_dict();
        CFDictionarySetValue(dict, kCVPixelBufferIOSurfacePropertiesKey, surface);
        CFRelease(surface);
        CFDictionarySetValue(dict, kCVPixelBufferMetalCompatibilityKey, kCFBooleanTrue);
        dict
    }
}

pub struct MkvVideoDecoder {
    file: MkvFile,
    track: u64,
    scale_ns: u64,
    session: *mut c_void,
    format: *mut c_void,
    shared: Arc<Shared>,
    refcon: *const Shared,
    reorder: BTreeMap<u64, Vec<PixelBuffer>>,
    reorder_len: usize,
    reorder_depth: usize,
    frame: Frame,
    metadata: VideoMetadata,
    eof: bool,
    flushed: bool,
}

// SAFETY: the decoder is moved to the decode thread and used from one thread at a time. The
// session pointer is only touched through &mut self.
unsafe impl Send for MkvVideoDecoder {}

fn probe_reorder_depth(file: &mut MkvFile, track: u64) -> usize {
    let mut seen: Vec<u64> = Vec::new();
    let mut depth = 0;
    let mut frame = Frame::default();
    while seen.len() < 48 {
        match mkv::next_frame_of(file, track, &mut frame) {
            Ok(true) => {
                let ahead = seen.iter().filter(|p| **p > frame.timestamp).count();
                depth = depth.max(ahead);
                seen.push(frame.timestamp);
            }
            _ => break,
        }
    }
    let _ = file.seek_keyframe(0);
    depth
}

impl MkvVideoDecoder {
    pub fn new(url: &str) -> Result<Self, VideoError> {
        let mut file = mkv::open(url).map_err(|e| VideoError::DecoderInit(e.0))?;
        let track = mkv::first_track(&file, TrackType::Video, VIDEO_CODECS).ok_or_else(|| {
            let ids: Vec<&str> = file.tracks().iter().map(|t| t.codec_id()).collect();
            VideoError::DecoderInit(format!("no VideoToolbox decodable video track in {ids:?}"))
        })?;
        let video = track
            .video()
            .ok_or_else(|| VideoError::DecoderInit("video track without video settings".into()))?;
        let width = video.pixel_width().get() as u32;
        let height = video.pixel_height().get() as u32;
        let format = format_description(&track, width, height)?;
        let shared = Arc::new(Shared::default());
        let refcon = Arc::into_raw(Arc::clone(&shared));
        let record = CallbackRecord {
            callback: Some(on_frame),
            refcon: refcon as *mut c_void,
        };
        let attributes = destination_attributes();
        let mut session: *mut c_void = ptr::null_mut();
        // SAFETY: format and attributes are valid CF objects, record outlives the call.
        let status = unsafe {
            VTDecompressionSessionCreate(
                ptr::null(),
                format,
                ptr::null(),
                attributes,
                &record,
                &mut session,
            )
        };
        // SAFETY: attributes was created above and the session retains what it needs.
        unsafe { CFRelease(attributes) };
        if status != 0 || session.is_null() {
            // SAFETY: balances Arc::into_raw above and releases the format description.
            unsafe {
                drop(Arc::from_raw(refcon));
                CFRelease(format);
            }
            return Err(VideoError::DecoderInit(format!(
                "VTDecompressionSessionCreate: OSStatus {status}"
            )));
        }
        let scale_ns = file.info().timestamp_scale().get();
        let reorder_depth = probe_reorder_depth(&mut file, track.track_number().get());
        let frame_rate = track
            .default_duration()
            .map(|d| 1_000_000_000.0 / d.get() as f32)
            .filter(|f| f.is_finite() && *f > 0.0)
            .unwrap_or(30.0);
        let display_ratio = match (video.display_width(), video.display_height()) {
            (Some(w), Some(h)) if w.get() * height as u64 != 0 => {
                (w.get() as f32 / h.get() as f32) / (width as f32 / height as f32)
            }
            _ => 1.0,
        };
        let metadata = VideoMetadata {
            width,
            height,
            duration: mkv::container_duration(&file),
            frame_rate,
            codec: match track.codec_id() {
                "V_MPEG4/ISO/AVC" => "h264",
                "V_MPEGH/ISO/HEVC" => "hevc",
                _ => "vp9",
            }
            .to_string(),
            pixel_aspect_ratio: display_ratio,
            start_time: Some(Duration::ZERO),
        };
        Ok(Self {
            file,
            track: track.track_number().get(),
            scale_ns,
            session,
            format,
            shared,
            refcon,
            reorder: BTreeMap::new(),
            reorder_len: 0,
            reorder_depth,
            frame: Frame::default(),
            metadata,
            eof: false,
            flushed: false,
        })
    }

    fn submit(&mut self) -> Result<(), VideoError> {
        let data = &self.frame.data;
        if data.is_empty() {
            return Ok(());
        }
        let mut block: *mut c_void = ptr::null_mut();
        // SAFETY: the block references self.frame.data, which is not touched until the
        // asynchronous wait below has returned.
        let status = unsafe {
            CMBlockBufferCreateWithMemoryBlock(
                ptr::null(),
                data.as_ptr() as *mut c_void,
                data.len(),
                kCFAllocatorNull,
                ptr::null(),
                0,
                data.len(),
                0,
                &mut block,
            )
        };
        if status != 0 || block.is_null() {
            return Err(VideoError::DecodeFailed(format!(
                "CMBlockBufferCreate: OSStatus {status}"
            )));
        }
        let timing = CMSampleTimingInfo {
            duration: CMTime::invalid(),
            presentation_time_stamp: CMTime::new(
                (self.frame.timestamp as i128 * self.scale_ns as i128) as i64,
                1_000_000_000,
            ),
            decode_time_stamp: CMTime::invalid(),
        };
        let size = data.len();
        let mut sample: *mut c_void = ptr::null_mut();
        // SAFETY: block and format are valid, timing and size outlive the call.
        let status = unsafe {
            CMSampleBufferCreate(
                ptr::null(),
                block,
                true,
                ptr::null(),
                ptr::null_mut(),
                self.format,
                1,
                1,
                &timing,
                1,
                &size,
                &mut sample,
            )
        };
        // SAFETY: the sample buffer retains the block buffer.
        unsafe { CFRelease(block) };
        if status != 0 || sample.is_null() {
            return Err(VideoError::DecodeFailed(format!(
                "CMSampleBufferCreate: OSStatus {status}"
            )));
        }
        let mut info = 0u32;
        // SAFETY: session and sample are valid; the wait completes before sample is released.
        let (decode_status, wait_status) = unsafe {
            let s = VTDecompressionSessionDecodeFrame(
                self.session,
                sample,
                0,
                ptr::null_mut(),
                &mut info,
            );
            let w = VTDecompressionSessionWaitForAsynchronousFrames(self.session);
            CFRelease(sample);
            (s, w)
        };
        if decode_status != 0 {
            return Err(VideoError::DecodeFailed(format!(
                "VTDecompressionSessionDecodeFrame: OSStatus {decode_status}"
            )));
        }
        if wait_status != 0 {
            tracing::warn!("VT wait returned OSStatus {wait_status}");
        }
        if let Some(code) = self.shared.error.lock().take() {
            return Err(VideoError::DecodeFailed(format!(
                "VT callback error: OSStatus {code}"
            )));
        }
        self.collect();
        Ok(())
    }

    fn collect(&mut self) {
        let mut frames = self.shared.frames.lock();
        for (pts, buffer) in frames.drain(..) {
            self.reorder.entry(pts).or_default().push(buffer);
            self.reorder_len += 1;
        }
    }

    fn pop_oldest(&mut self) -> Option<(u64, PixelBuffer)> {
        let pts = *self.reorder.keys().next()?;
        let list = self.reorder.get_mut(&pts)?;
        let buffer = list.remove(0);
        if list.is_empty() {
            self.reorder.remove(&pts);
        }
        self.reorder_len -= 1;
        Some((pts, buffer))
    }

    fn into_frame(&self, pts: u64, buffer: PixelBuffer) -> VideoFrame {
        let pts = Duration::from_nanos(pts);
        // SAFETY: the buffer is a retained CVPixelBuffer; the IOSurface it owns stays valid
        // for as long as the buffer, which the surface keeps alive through its owner.
        let io_surface = unsafe { CVPixelBufferGetIOSurface(buffer.0) };
        if io_surface.is_null() {
            return VideoFrame::new(
                pts,
                DecodedFrame::Cpu(CpuFrame::new(
                    PixelFormat::Bgra,
                    self.metadata.width,
                    self.metadata.height,
                    vec![Plane {
                        data: Vec::new(),
                        stride: self.metadata.width as usize * 4,
                    }],
                )),
            );
        }
        let owner: Arc<dyn std::any::Any + Send + Sync> = Arc::new(buffer);
        // SAFETY: io_surface comes from CVPixelBufferGetIOSurface and owner keeps its buffer alive.
        let surface = unsafe {
            MacOSGpuSurface::new(
                io_surface,
                self.metadata.width,
                self.metadata.height,
                PixelFormat::Bgra,
                None,
                owner,
            )
        };
        VideoFrame::new(pts, DecodedFrame::MacOS(surface))
    }
}

impl Drop for MkvVideoDecoder {
    fn drop(&mut self) {
        // SAFETY: session, format and refcon were created in new and are released once here.
        unsafe {
            VTDecompressionSessionWaitForAsynchronousFrames(self.session);
            VTDecompressionSessionInvalidate(self.session);
            CFRelease(self.session);
            CFRelease(self.format);
            drop(Arc::from_raw(self.refcon));
        }
    }
}

impl VideoDecoderBackend for MkvVideoDecoder {
    fn open(url: &str) -> Result<Self, VideoError>
    where
        Self: Sized,
    {
        Self::new(url)
    }

    fn decode_next(&mut self) -> Result<Option<VideoFrame>, VideoError> {
        loop {
            if self.reorder_len > self.reorder_depth || (self.eof && self.reorder_len > 0) {
                if let Some((pts, buffer)) = self.pop_oldest() {
                    return Ok(Some(self.into_frame(pts, buffer)));
                }
            }
            if self.eof {
                return Ok(None);
            }
            let more = mkv::next_frame_of(&mut self.file, self.track, &mut self.frame)
                .map_err(|e| VideoError::DecodeFailed(e.0))?;
            if !more {
                if !self.flushed {
                    self.flushed = true;
                    // SAFETY: the session is valid.
                    unsafe { VTDecompressionSessionWaitForAsynchronousFrames(self.session) };
                    self.collect();
                }
                self.eof = true;
                continue;
            }
            if let Err(e) = self.submit() {
                tracing::debug!("video packet skipped: {e}");
            }
        }
    }

    fn seek(&mut self, position: Duration) -> Result<(), VideoError> {
        let ticks = mkv::duration_to_ticks(position, self.scale_ns);
        self.file
            .seek_keyframe(ticks)
            .map_err(|e| VideoError::SeekFailed(e.0))?;
        // SAFETY: the session is valid.
        unsafe { VTDecompressionSessionWaitForAsynchronousFrames(self.session) };
        self.shared.frames.lock().clear();
        *self.shared.error.lock() = None;
        self.reorder.clear();
        self.reorder_len = 0;
        self.eof = false;
        self.flushed = false;
        Ok(())
    }

    fn metadata(&self) -> &VideoMetadata {
        &self.metadata
    }

    fn hw_accel_type(&self) -> HwAccelType {
        HwAccelType::VideoToolbox
    }

    fn is_eof(&self) -> bool {
        self.eof && self.reorder_len == 0
    }
}
