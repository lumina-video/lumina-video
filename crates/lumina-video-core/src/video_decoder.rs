use crate::video::{HwAccelType, PixelFormat};

#[derive(Debug, Clone)]
pub struct HwAccelConfig {
    pub hw_type: HwAccelType,
    pub fallback_to_software: bool,
    pub preferred_output_format: Option<PixelFormat>,
}

impl Default for HwAccelConfig {
    fn default() -> Self {
        Self {
            hw_type: HwAccelType::platform_default(),
            fallback_to_software: true,
            preferred_output_format: None,
        }
    }
}

impl HwAccelConfig {
    pub fn software_only() -> Self {
        Self {
            hw_type: HwAccelType::None,
            fallback_to_software: false,
            preferred_output_format: None,
        }
    }

    pub fn with_hw_type(hw_type: HwAccelType) -> Self {
        Self {
            hw_type,
            fallback_to_software: true,
            preferred_output_format: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hw_accel_config_default_falls_back_to_software() {
        let config = HwAccelConfig::default();
        assert!(config.fallback_to_software);
        assert!(config.preferred_output_format.is_none());
    }

    #[test]
    fn software_only_requests_no_hardware() {
        let config = HwAccelConfig::software_only();
        assert_eq!(config.hw_type, HwAccelType::None);
        assert!(!config.fallback_to_software);
    }
}
