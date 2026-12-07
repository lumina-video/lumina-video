fn vint_size(value: u64) -> Vec<u8> {
    let mut len = 1;
    while len < 8 && value >= (1u64 << (7 * len)) - 1 {
        len += 1;
    }
    let mut out = vec![0u8; len];
    let mut v = value;
    for i in (0..len).rev() {
        out[i] = (v & 0xFF) as u8;
        v >>= 8;
    }
    out[0] |= 0x80 >> (len - 1);
    out
}

fn element(id: &[u8], body: &[u8]) -> Vec<u8> {
    let mut out = id.to_vec();
    out.extend(vint_size(body.len() as u64));
    out.extend_from_slice(body);
    out
}

fn uint(id: &[u8], value: u64) -> Vec<u8> {
    let bytes: Vec<u8> = value
        .to_be_bytes()
        .iter()
        .copied()
        .skip_while(|b| *b == 0)
        .collect();
    let bytes = if bytes.is_empty() { vec![0] } else { bytes };
    element(id, &bytes)
}

fn simple_block(track: u8, timecode: i16, payload: &[u8]) -> Vec<u8> {
    let mut body = vec![0x80 | track];
    body.extend_from_slice(&timecode.to_be_bytes());
    body.push(0x80);
    body.extend_from_slice(payload);
    element(&[0xA3], &body)
}

pub fn pcm_mka_with_gap(sample_rate: u32, packets: &[(u64, Vec<i16>)]) -> Vec<u8> {
    let mut ebml = Vec::new();
    ebml.extend(uint(&[0x42, 0x86], 1));
    ebml.extend(uint(&[0x42, 0xF7], 1));
    ebml.extend(uint(&[0x42, 0xF2], 4));
    ebml.extend(uint(&[0x42, 0xF3], 8));
    ebml.extend(element(&[0x42, 0x82], b"matroska"));
    ebml.extend(uint(&[0x42, 0x87], 4));
    ebml.extend(uint(&[0x42, 0x85], 2));
    let mut audio = Vec::new();
    audio.extend(element(&[0xB5], &(sample_rate as f64).to_be_bytes()));
    audio.extend(uint(&[0x9F], 2));
    audio.extend(uint(&[0x62, 0x64], 16));
    let mut entry = Vec::new();
    entry.extend(uint(&[0xD7], 1));
    entry.extend(uint(&[0x73, 0xC5], 1));
    entry.extend(uint(&[0x83], 2));
    entry.extend(element(&[0x86], b"A_PCM/INT/LIT"));
    entry.extend(element(&[0xE1], &audio));
    let tracks = element(&[0x16, 0x54, 0xAE, 0x6B], &element(&[0xAE], &entry));
    let info = element(
        &[0x15, 0x49, 0xA9, 0x66],
        &[
            uint(&[0x2A, 0xD7, 0xB1], 1_000_000),
            element(&[0x4D, 0x80], b"test"),
            element(&[0x57, 0x41], b"test"),
        ]
        .concat(),
    );
    let mut cluster = uint(&[0xE7], 0);
    for (ms, samples) in packets {
        let mut payload = Vec::new();
        for s in samples {
            payload.extend_from_slice(&s.to_le_bytes());
        }
        cluster.extend(simple_block(1, *ms as i16, &payload));
    }
    let cluster = element(&[0x1F, 0x43, 0xB6, 0x75], &cluster);
    let mut segment_body = Vec::new();
    segment_body.extend(info);
    segment_body.extend(tracks);
    segment_body.extend(cluster);
    let mut out = element(&[0x1A, 0x45, 0xDF, 0xA3], &ebml);
    out.extend(element(&[0x18, 0x53, 0x80, 0x67], &segment_body));
    out
}
