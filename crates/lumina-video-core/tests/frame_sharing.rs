use std::time::Duration;

use lumina_video_core::frame_queue::FrameQueue;
use lumina_video_core::frame_scheduler::FrameScheduler;
use lumina_video_core::video::{CpuFrame, DecodedFrame, PixelFormat, Plane, VideoFrame};

fn frame() -> VideoFrame {
    let plane = Plane {
        data: vec![7; 64 * 64],
        stride: 64,
    };
    VideoFrame::new(
        Duration::ZERO,
        DecodedFrame::Cpu(CpuFrame::new(PixelFormat::Nv12, 64, 64, vec![plane])),
    )
}

fn plane_ptr(frame: &VideoFrame) -> *const u8 {
    let cpu = frame.frame.as_cpu().expect("cpu frame expected");
    cpu.planes[0].data.as_ptr()
}

#[test]
fn repeated_polls_share_the_plane_memory() {
    let queue = FrameQueue::new(4);
    let mut scheduler = FrameScheduler::new();
    scheduler.start();
    queue.push(frame());
    let first = scheduler.get_next_frame(&queue).expect("first frame");
    let second = scheduler.get_next_frame(&queue).expect("held frame");
    let third = scheduler.get_next_frame(&queue).expect("held frame");
    assert_eq!(plane_ptr(&first), plane_ptr(&second));
    assert_eq!(plane_ptr(&second), plane_ptr(&third));
    assert!(std::sync::Arc::ptr_eq(&first, &third));
}
