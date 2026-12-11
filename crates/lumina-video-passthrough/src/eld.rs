use std::path::{Path, PathBuf};

use lumina_video_core::audio_passthrough::Eld;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcEld {
    pub card: u32,
    pub path: PathBuf,
    pub eld: Eld,
}

impl ProcEld {
    pub fn hdmi_device_hint(&self) -> String {
        format!("hdmi:CARD={}", self.card)
    }
}

pub fn read_proc_elds(asound: &Path) -> Vec<ProcEld> {
    let Ok(cards) = std::fs::read_dir(asound) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for card in cards.flatten() {
        let name = card.file_name();
        let Some(index) = name
            .to_str()
            .and_then(|n| n.strip_prefix("card"))
            .and_then(|n| n.parse::<u32>().ok())
        else {
            continue;
        };
        let Ok(entries) = std::fs::read_dir(card.path()) else {
            continue;
        };
        for entry in entries.flatten() {
            let is_eld = entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("eld#"));
            if !is_eld {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(entry.path()) else {
                continue;
            };
            let eld = Eld::parse_proc_text(&text);
            if eld.connected {
                found.push(ProcEld {
                    card: index,
                    path: entry.path(),
                    eld,
                });
            }
        }
    }
    found.sort_by(|a, b| a.path.cmp(&b.path));
    found
}
