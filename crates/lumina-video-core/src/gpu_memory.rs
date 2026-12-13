#![allow(unsafe_code)]

use std::ffi::{c_int, c_uint, c_void};
use std::sync::OnceLock;

use crate::decode_attempts::DeviceReport;

#[repr(C)]
#[derive(Default)]
struct MemoryInfo {
    total: u64,
    free: u64,
    used: u64,
}

struct Nvml {
    count: unsafe extern "C" fn(*mut c_uint) -> c_int,
    by_index: unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int,
    memory: unsafe extern "C" fn(*mut c_void, *mut MemoryInfo) -> c_int,
    _lib: libloading::Library,
}

fn load() -> Option<Nvml> {
    unsafe {
        let lib = libloading::Library::new("libnvidia-ml.so.1").ok()?;
        let init: libloading::Symbol<unsafe extern "C" fn() -> c_int> =
            lib.get(b"nvmlInit_v2\0").ok()?;
        if init() != 0 {
            return None;
        }
        let count = *lib
            .get::<unsafe extern "C" fn(*mut c_uint) -> c_int>(b"nvmlDeviceGetCount_v2\0")
            .ok()?;
        let by_index = *lib
            .get::<unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int>(
                b"nvmlDeviceGetHandleByIndex_v2\0",
            )
            .ok()?;
        let memory = *lib
            .get::<unsafe extern "C" fn(*mut c_void, *mut MemoryInfo) -> c_int>(
                b"nvmlDeviceGetMemoryInfo\0",
            )
            .ok()?;
        Some(Nvml {
            count,
            by_index,
            memory,
            _lib: lib,
        })
    }
}

fn nvml() -> Option<&'static Nvml> {
    static NVML: OnceLock<Option<Nvml>> = OnceLock::new();
    NVML.get_or_init(load).as_ref()
}

pub fn cuda_devices() -> Vec<DeviceReport> {
    let visible = visible_indices(std::env::var("CUDA_VISIBLE_DEVICES").ok().as_deref());
    let Some(n) = nvml() else {
        return Vec::new();
    };
    let mut count: c_uint = 0;
    if unsafe { (n.count)(&mut count) } != 0 {
        return Vec::new();
    }
    let physical: Vec<u32> = match visible {
        Some(list) => list.into_iter().filter(|i| *i < count).collect(),
        None => (0..count).collect(),
    };
    physical
        .into_iter()
        .enumerate()
        .filter_map(|(ordinal, i)| {
            let mut handle: *mut c_void = std::ptr::null_mut();
            let mut info = MemoryInfo::default();
            unsafe {
                if (n.by_index)(i, &mut handle) != 0 || (n.memory)(handle, &mut info) != 0 {
                    return None;
                }
            }
            Some(DeviceReport {
                key: format!("cuda:{ordinal}"),
                free_bytes: Some(info.free),
                total_bytes: Some(info.total),
            })
        })
        .collect()
}

pub fn visible_indices(value: Option<&str>) -> Option<Vec<u32>> {
    let value = value?.trim();
    if value.is_empty() {
        return Some(Vec::new());
    }
    value
        .split(',')
        .map(|p| p.trim().parse::<u32>().ok())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_visible_device_list_maps_cuda_ordinals_to_physical_indices() {
        assert_eq!(visible_indices(None), None);
        assert_eq!(visible_indices(Some("1")), Some(vec![1]));
        assert_eq!(visible_indices(Some("1, 0")), Some(vec![1, 0]));
        assert_eq!(visible_indices(Some("GPU-abc")), None);
        assert_eq!(visible_indices(Some("")), Some(vec![]));
    }

    #[test]
    fn every_report_has_free_below_total() {
        for d in cuda_devices() {
            assert!(d.free_bytes.unwrap() <= d.total_bytes.unwrap(), "{d:?}");
            assert!(d.key.starts_with("cuda:"));
        }
    }
}
