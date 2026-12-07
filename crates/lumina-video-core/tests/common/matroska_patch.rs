fn vint(data: &[u8], pos: usize) -> (u64, usize) {
    let first = data[pos];
    let len = first.leading_zeros() as usize + 1;
    let mut value = (first as u64) & (0xFFu64 >> len);
    for i in 1..len {
        value = (value << 8) | data[pos + i] as u64;
    }
    (value, len)
}

fn id_len(first: u8) -> usize {
    first.leading_zeros() as usize + 1
}

pub fn disable_first_track(bytes: &mut [u8]) {
    let tracks_id = [0x16, 0x54, 0xAE, 0x6B];
    let tracks_at = bytes
        .windows(4)
        .rposition(|w| w == tracks_id)
        .expect("Tracks element");
    let (tracks_size, size_len) = vint(bytes, tracks_at + 4);
    let body_start = tracks_at + 4 + size_len;
    let body_end = body_start + tracks_size as usize;
    let mut pos = body_start;
    while pos < body_end {
        let id_bytes = id_len(bytes[pos]);
        let id = &bytes[pos..pos + id_bytes];
        let is_entry = id == [0xAE];
        let (size, len) = vint(bytes, pos + id_bytes);
        let child_start = pos + id_bytes + len;
        if is_entry {
            let child_end = child_start + size as usize;
            let mut child = child_start;
            while child < child_end {
                let cid_len = id_len(bytes[child]);
                let cid = bytes[child..child + cid_len].to_vec();
                let (csize, clen) = vint(bytes, child + cid_len);
                let value_at = child + cid_len + clen;
                if cid == [0xB9] {
                    bytes[value_at] = 0;
                    return;
                }
                if cid == [0xEC] && csize >= 1 {
                    bytes[child] = 0xB9;
                    bytes[child + 1] = 0x80 | csize as u8;
                    bytes[value_at] = 0;
                    return;
                }
                child = value_at + csize as usize;
            }
            panic!("first track has no FlagEnabled element and no Void to reuse");
        }
        pos = child_start + size as usize;
    }
    panic!("no TrackEntry");
}
