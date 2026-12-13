use crate::colour::{DisplayCaps, OutputEncoding};
use crate::display_probe::SurfaceHdr;

pub fn surface_offer(caps: &wgpu::SurfaceCapabilities) -> crate::playback_plan::SurfaceOffer {
    crate::playback_plan::SurfaceOffer {
        hdr: surface_hdr(caps),
        formats: caps
            .format_capabilities
            .iter()
            .map(|f| format!("{:?} {:?}", f.format, f.color_spaces))
            .collect(),
    }
}

pub fn surface_hdr(caps: &wgpu::SurfaceCapabilities) -> SurfaceHdr {
    let mut out = SurfaceHdr::default();
    for f in &caps.format_capabilities {
        let ten_bit = matches!(
            f.format,
            wgpu::TextureFormat::Rgb10a2Unorm | wgpu::TextureFormat::Rgba16Float
        );
        out.pq |= ten_bit && f.color_spaces.contains(wgpu::SurfaceColorSpaces::BT2100_PQ);
        out.hlg |= ten_bit
            && f.color_spaces
                .contains(wgpu::SurfaceColorSpaces::BT2100_HLG);
        out.scrgb |= f.format == wgpu::TextureFormat::Rgba16Float
            && f.color_spaces
                .contains(wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR);
    }
    out
}

pub fn surface_format_for(
    display: &DisplayCaps,
    caps: &wgpu::SurfaceCapabilities,
) -> Option<(wgpu::TextureFormat, wgpu::SurfaceColorSpace)> {
    let (space, flag, formats): (_, _, &[wgpu::TextureFormat]) = match display.target {
        OutputEncoding::Pq => (
            wgpu::SurfaceColorSpace::Bt2100Pq,
            wgpu::SurfaceColorSpaces::BT2100_PQ,
            &[
                wgpu::TextureFormat::Rgb10a2Unorm,
                wgpu::TextureFormat::Rgba16Float,
            ],
        ),
        OutputEncoding::Hlg => (
            wgpu::SurfaceColorSpace::Bt2100Hlg,
            wgpu::SurfaceColorSpaces::BT2100_HLG,
            &[
                wgpu::TextureFormat::Rgb10a2Unorm,
                wgpu::TextureFormat::Rgba16Float,
            ],
        ),
        OutputEncoding::ScrgbLinear => (
            wgpu::SurfaceColorSpace::ExtendedSrgbLinear,
            wgpu::SurfaceColorSpaces::EXTENDED_SRGB_LINEAR,
            &[wgpu::TextureFormat::Rgba16Float],
        ),
        OutputEncoding::Srgb => {
            let format = caps.formats.iter().copied().find(|f| {
                matches!(
                    f,
                    wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm
                )
            })?;
            return Some((format, wgpu::SurfaceColorSpace::Srgb));
        }
    };
    formats
        .iter()
        .copied()
        .find(|f| caps.color_spaces(*f).contains(flag))
        .map(|f| (f, space))
}

#[cfg(target_os = "linux")]
pub fn open_device_with_hdr_metadata(
    adapter: &wgpu::Adapter,
    desc: &wgpu::DeviceDescriptor<'_>,
) -> Option<(wgpu::Device, wgpu::Queue)> {
    use wgpu::hal::api::Vulkan;
    let name = ash::ext::hdr_metadata::NAME;
    // SAFETY: the guard only borrows the adapter for the duration of this call
    // and the hal adapter is not destroyed through it.
    let opened = unsafe { adapter.as_hal::<Vulkan>() }.and_then(|hal| {
        if !hal.physical_device_capabilities().supports_extension(name) {
            return None;
        }
        // SAFETY: the extension is reported as supported by the physical device,
        // the callback only appends it, and no features are removed.
        unsafe {
            hal.open_with_callback(
                desc.required_features,
                &desc.required_limits,
                &desc.memory_hints,
                Some(Box::new(
                    move |args: wgpu::hal::vulkan::CreateDeviceCallbackArgs<'_, '_, '_>| {
                        args.extensions.push(name);
                    },
                )),
            )
        }
        .ok()
    });
    let hal_device = opened?;
    // SAFETY: `hal_device` was opened from this adapter's hal adapter with
    // exactly the features in `desc`.
    unsafe { adapter.create_device_from_hal(hal_device, desc) }.ok()
}

#[cfg(target_os = "linux")]
pub fn set_hdr_metadata(
    device: &wgpu::Device,
    surface: &wgpu::Surface<'_>,
    meta: &crate::display_probe::OutputHdrMetadata,
) -> bool {
    use wgpu::hal::api::Vulkan;
    let xy = |p: (f32, f32)| ash::vk::XYColorEXT { x: p.0, y: p.1 };
    let info = ash::vk::HdrMetadataEXT::default()
        .display_primary_red(xy(meta.red))
        .display_primary_green(xy(meta.green))
        .display_primary_blue(xy(meta.blue))
        .white_point(xy(meta.white))
        .max_luminance(meta.max_nits)
        .min_luminance(meta.min_nits)
        .max_content_light_level(meta.max_cll)
        .max_frame_average_light_level(meta.max_fall);
    // SAFETY: both guards only borrow the wgpu objects for this call; the swapchain
    // handle is read while the surface stays configured and is not destroyed here.
    unsafe {
        let Some(hal_device) = device.as_hal::<Vulkan>() else {
            return false;
        };
        if !hal_device
            .enabled_device_extensions()
            .contains(&ash::ext::hdr_metadata::NAME)
        {
            return false;
        }
        let Some(hal_surface) = surface.as_hal::<Vulkan>() else {
            return false;
        };
        let Some(swapchain) = hal_surface.raw_native_swapchain() else {
            return false;
        };
        let shared = hal_device.shared_instance();
        let ext =
            ash::ext::hdr_metadata::Device::new(shared.raw_instance(), hal_device.raw_device());
        ext.set_hdr_metadata(&[swapchain], &[info]);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn caps_with(
        entries: &[(wgpu::TextureFormat, wgpu::SurfaceColorSpaces)],
    ) -> wgpu::SurfaceCapabilities {
        wgpu::SurfaceCapabilities {
            formats: entries
                .iter()
                .filter(|(_, s)| s.contains(wgpu::SurfaceColorSpaces::SRGB))
                .map(|(f, _)| *f)
                .collect(),
            format_capabilities: entries
                .iter()
                .map(|(format, color_spaces)| wgpu::SurfaceFormatCapabilities {
                    format: *format,
                    color_spaces: *color_spaces,
                })
                .collect(),
            ..Default::default()
        }
    }

    fn nvidia_wayland() -> wgpu::SurfaceCapabilities {
        use wgpu::SurfaceColorSpaces as S;
        use wgpu::TextureFormat as F;
        caps_with(&[
            (F::Bgra8UnormSrgb, S::SRGB | S::DISPLAY_P3),
            (F::Bgra8Unorm, S::SRGB | S::DISPLAY_P3),
            (F::Rgba16Float, S::SRGB | S::EXTENDED_SRGB_LINEAR),
            (F::Rgb10a2Unorm, S::SRGB | S::BT2100_PQ | S::BT2100_HLG),
        ])
    }

    #[test]
    fn a_surface_offering_only_bgra8_srgb_is_read_as_an_sdr_offer_that_names_it() {
        use wgpu::SurfaceColorSpaces as S;
        let caps = caps_with(&[(wgpu::TextureFormat::Bgra8Unorm, S::SRGB)]);
        let offer = surface_offer(&caps);
        assert_eq!(offer.hdr, SurfaceHdr::default());
        assert_eq!(offer.formats.len(), 1);
        assert!(offer.formats[0].contains("Bgra8Unorm"), "{:?}", offer.formats);
    }

    #[test]
    fn pq_caps_pick_a_ten_bit_pq_swapchain() {
        let got = surface_format_for(&DisplayCaps::hdr10(400.0), &nvidia_wayland());
        assert_eq!(
            got,
            Some((
                wgpu::TextureFormat::Rgb10a2Unorm,
                wgpu::SurfaceColorSpace::Bt2100Pq
            ))
        );
    }

    #[test]
    fn sdr_caps_keep_an_eight_bit_srgb_swapchain() {
        let got = surface_format_for(&DisplayCaps::sdr(), &nvidia_wayland());
        assert_eq!(
            got,
            Some((
                wgpu::TextureFormat::Bgra8Unorm,
                wgpu::SurfaceColorSpace::Srgb
            ))
        );
    }

    #[test]
    fn surface_without_hdr_spaces_reports_none() {
        use wgpu::SurfaceColorSpaces as S;
        let sdr_only = caps_with(&[(wgpu::TextureFormat::Bgra8Unorm, S::SRGB)]);
        assert_eq!(surface_hdr(&sdr_only), SurfaceHdr::default());
        assert_eq!(
            surface_format_for(&DisplayCaps::hdr10(1000.0), &sdr_only),
            None
        );
        assert_eq!(
            surface_hdr(&nvidia_wayland()),
            SurfaceHdr {
                pq: true,
                hlg: true,
                scrgb: true
            }
        );
    }
}
