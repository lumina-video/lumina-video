use std::fs;
use std::path::{Path, PathBuf};

fn files_under(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            files_under(&path, out);
        } else if matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("rs") | Some("md") | Some("toml")
        ) {
            out.push(path);
        }
    }
}

#[test]
fn no_source_file_names_gstreamer() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates directory");
    let mut files = Vec::new();
    for entry in fs::read_dir(crates).expect("read crates").flatten() {
        files_under(&entry.path().join("src"), &mut files);
    }
    assert!(files.len() > 50, "scanned only {} files", files.len());
    let mut hits = Vec::new();
    for file in files {
        if file.ends_with("no_gstreamer.rs") {
            continue;
        }
        let Ok(text) = fs::read_to_string(&file) else {
            continue;
        };
        for (number, line) in text.lines().enumerate() {
            if line.to_ascii_lowercase().contains("gstreamer") {
                hits.push(format!(
                    "{}:{}: {}",
                    file.display(),
                    number + 1,
                    line.trim()
                ));
            }
        }
    }
    assert!(
        hits.is_empty(),
        "GStreamer is still named:\n{}",
        hits.join("\n")
    );
}
