const SOURCE: &str = include_str!("../src/playback_plan.rs");

const CAPABILITY_SETS: [&str; 6] = [
    "GpuCaps",
    "DecoderCaps",
    "DisplayModes",
    "SinkRange",
    "VideoSource",
    "AudioSource",
];

fn fields_of(name: &str) -> Vec<String> {
    let start = SOURCE
        .find(&format!("pub struct {name} {{"))
        .unwrap_or_else(|| panic!("{name} not found"));
    SOURCE[start..]
        .lines()
        .skip(1)
        .take_while(|l| !l.starts_with('}'))
        .filter_map(|l| l.trim().strip_prefix("pub "))
        .filter_map(|l| l.split(':').next())
        .map(str::to_string)
        .collect()
}

fn logic() -> String {
    SOURCE
        .lines()
        .filter(|l| !(l.starts_with("    pub ") && l.ends_with(',') && !l.contains("fn ")))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn every_capability_field_has_a_decision_that_reads_it() {
    let logic = logic();
    let mut unread = Vec::new();
    for set in CAPABILITY_SETS {
        for field in fields_of(set) {
            if !logic.contains(&format!(".{field}")) {
                unread.push(format!("{set}.{field}"));
            }
        }
    }
    assert_eq!(
        unread,
        Vec::<String>::new(),
        "capability fields no plan stage reads"
    );
}

#[test]
fn no_plan_stage_reads_a_numeric_literal_outside_the_named_constants() {
    let allowed = ["0", "1", "10", "8", "16"];
    let mut offenders = Vec::new();
    for (n, line) in logic().lines().enumerate() {
        let code = line.split("//").next().unwrap_or("").replace("; 2]", "]");
        let code = code.as_str();
        let mut in_string = false;
        let mut token = String::new();
        let flush = |token: &mut String, offenders: &mut Vec<String>| {
            if !token.is_empty()
                && token.chars().all(|c| c.is_ascii_digit() || c == '.')
                && !token.contains('.')
                && !allowed.contains(&token.as_str())
            {
                offenders.push(format!("line {}: {token}", n + 1));
            }
            token.clear();
        };
        for c in code.chars() {
            if c == '"' {
                in_string = !in_string;
                flush(&mut token, &mut offenders);
                continue;
            }
            if in_string {
                continue;
            }
            if c.is_ascii_alphanumeric() || c == '.' || c == '_' {
                token.push(c);
            } else {
                flush(&mut token, &mut offenders);
            }
        }
        flush(&mut token, &mut offenders);
    }
    assert_eq!(offenders, Vec::<String>::new());
}
