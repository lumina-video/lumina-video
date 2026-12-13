use std::process::ExitCode;

use lumina_video_core::capabilities::GpuSelection;
use lumina_video_core::probe::{caps, check, measure_audio, plan, CheckOptions, ProbeOptions, Report};

const USAGE: &str = "usage: lumina-probe caps|plan SOURCE|check SOURCE|measure-audio [--seconds N] [--null-audio] [--software] [--json] [--mask-16bit] [--gpu-bus PCI] [--history FILE]";

struct Parsed {
    command: String,
    source: Option<String>,
    json: bool,
    seconds: f64,
    null_audio: bool,
    software: bool,
    history: Option<std::path::PathBuf>,
    selection: GpuSelection,
}

fn parse(args: &[String]) -> Result<Parsed, String> {
    let mut it = args.iter();
    let command = it.next().ok_or(USAGE)?.clone();
    if !matches!(command.as_str(), "caps" | "plan" | "check" | "measure-audio") {
        return Err(USAGE.into());
    }
    let mut p = Parsed {
        command,
        source: None,
        json: false,
        seconds: 3.0,
        null_audio: false,
        software: false,
        history: None,
        selection: GpuSelection::default(),
    };
    while let Some(a) = it.next() {
        match a.as_str() {
            "--json" => p.json = true,
            "--null-audio" => p.null_audio = true,
            "--software" => p.software = true,
            "--history" => {
                p.history = Some(it.next().ok_or("--history needs a file")?.into());
            }
            "--mask-16bit" => p.selection.masked |= wgpu::Features::TEXTURE_FORMAT_16BIT_NORM,
            "--seconds" => {
                p.seconds = it
                    .next()
                    .and_then(|v| v.parse().ok())
                    .filter(|s: &f64| *s > 0.0)
                    .ok_or("--seconds needs a positive number")?
            }
            "--gpu-bus" => p.selection.pci_bus = Some(it.next().ok_or("--gpu-bus needs a value")?.clone()),
            other if other.starts_with("--") => return Err(format!("unknown option {other}\n{USAGE}")),
            other => {
                if p.source.replace(other.to_string()).is_some() {
                    return Err(USAGE.into());
                }
            }
        }
    }
    if !matches!(p.command.as_str(), "caps" | "measure-audio") && p.source.is_none() {
        return Err(USAGE.into());
    }
    Ok(p)
}

fn print(report: &Report, json: bool) {
    if json {
        println!("{}", serde_json::to_string_pretty(&report.json).unwrap_or_default());
    } else {
        print!("{}", report.text());
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let p = match parse(&args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    lumina_video_core::audio_buffer::set_history_path(
        p.history
            .clone()
            .or_else(|| std::env::var_os("LUMINA_AUDIO_HISTORY").map(Into::into)),
    );
    let probe = ProbeOptions {
        selection: p.selection.clone(),
        ..ProbeOptions::default()
    };
    let source = p.source.clone().unwrap_or_default();
    let result = match p.command.as_str() {
        "caps" => Ok(caps(&probe)),
        "measure-audio" => measure_audio(p.seconds as u64, p.history.is_some()),
        "plan" => plan(&source, &probe),
        _ => check(
            &source,
            &CheckOptions {
                probe,
                seconds: p.seconds,
                null_audio: p.null_audio,
                software: p.software,
            },
        ),
    };
    match result {
        Ok(r) => {
            print(&r, p.json);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::from(1)
        }
    }
}
