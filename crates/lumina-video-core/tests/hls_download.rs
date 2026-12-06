use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;

use lumina_video_core::network::{download_hls_vod, download_hls_vod_within, fetch_variants};

type Routes = HashMap<&'static str, (u16, Vec<u8>, Option<&'static str>)>;

fn serve(routes: Routes) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let path = req.split_whitespace().nth(1).unwrap_or("/").to_string();
            let reply = match routes.get(path.as_str()) {
                Some((0, _, _)) => {
                    std::thread::sleep(std::time::Duration::from_secs(5));
                    continue;
                }
                Some((301, _, Some(location))) => format!(
                    "HTTP/1.1 301 Moved\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                )
                .into_bytes(),
                Some((status, body, _)) => {
                    let mut out = format!(
                        "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .into_bytes();
                    out.extend_from_slice(body);
                    out
                }
                None => b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    .to_vec(),
            };
            let _ = stream.write_all(&reply);
        }
    });
    port
}

fn temp(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("lumina-dl-{name}-{}.ts", std::process::id()))
}

fn playlist(lines: &str) -> Vec<u8> {
    format!("#EXTM3U\n{lines}#EXT-X-ENDLIST\n").into_bytes()
}

#[test]
fn a_master_that_redirects_resolves_relative_variants_under_the_new_path() {
    let mut routes: Routes = HashMap::new();
    routes.insert("/master.m3u8", (301, Vec::new(), Some("/cdn/master.m3u8")));
    routes.insert(
        "/cdn/master.m3u8",
        (
            200,
            b"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=900000,RESOLUTION=640x360\nv.m3u8\n".to_vec(),
            None,
        ),
    );
    let port = serve(routes);
    let variants = fetch_variants(&format!("http://127.0.0.1:{port}/master.m3u8"));
    assert_eq!(variants.len(), 1);
    assert_eq!(
        variants[0].uri.as_deref(),
        Some(format!("http://127.0.0.1:{port}/cdn/v.m3u8").as_str())
    );
}

#[test]
fn a_master_without_redirect_keeps_the_original_base() {
    let mut routes: Routes = HashMap::new();
    routes.insert(
        "/a/master.m3u8",
        (
            200,
            b"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=900000\nv.m3u8\n".to_vec(),
            None,
        ),
    );
    let port = serve(routes);
    let variants = fetch_variants(&format!("http://127.0.0.1:{port}/a/master.m3u8"));
    assert_eq!(
        variants[0].uri.as_deref(),
        Some(format!("http://127.0.0.1:{port}/a/v.m3u8").as_str())
    );
}

#[test]
fn a_stalled_master_fetch_reports_a_fetch_failure_not_a_live_playlist() {
    let mut routes: Routes = HashMap::new();
    routes.insert("/master.m3u8", (0, Vec::new(), None));
    let port = serve(routes);
    let dest = temp("stall");
    let err = download_hls_vod_within(
        &format!("http://127.0.0.1:{port}/master.m3u8"),
        &dest,
        std::time::Duration::from_millis(300),
    )
    .unwrap_err();
    assert!(err.contains("fetch failed"), "{err}");
    assert!(!err.contains("live"), "{err}");
    assert!(!dest.exists());
}

#[test]
fn a_direct_media_playlist_url_still_downloads() {
    let mut routes: Routes = HashMap::new();
    routes.insert("/v.m3u8", (200, playlist("#EXTINF:1,\ns.ts\n"), None));
    routes.insert("/s.ts", (200, b"DIRECT".to_vec(), None));
    let port = serve(routes);
    let dest = temp("direct");
    download_hls_vod(&format!("http://127.0.0.1:{port}/v.m3u8"), &dest).unwrap();
    assert_eq!(std::fs::read(&dest).unwrap(), b"DIRECT");
    std::fs::remove_file(dest).ok();
}

#[test]
fn segments_download_in_order_and_a_middle_404_fails_the_download() {
    let mut routes: Routes = HashMap::new();
    routes.insert(
        "/v.m3u8",
        (
            200,
            playlist("#EXTINF:1,\na.ts\n#EXTINF:1,\nb.ts\n#EXTINF:1,\nc.ts\n"),
            None,
        ),
    );
    routes.insert("/a.ts", (200, b"AA".to_vec(), None));
    routes.insert("/c.ts", (200, b"CC".to_vec(), None));
    let port = serve(routes);
    let dest = temp("order");
    let err = download_hls_vod(&format!("http://127.0.0.1:{port}/v.m3u8"), &dest).unwrap_err();
    assert!(err.contains("404"), "{err}");

    let mut routes: Routes = HashMap::new();
    routes.insert(
        "/v.m3u8",
        (200, playlist("#EXTINF:1,\na.ts\n#EXTINF:1,\nb.ts\n"), None),
    );
    routes.insert("/a.ts", (200, b"AA".to_vec(), None));
    routes.insert("/b.ts", (200, b"BB".to_vec(), None));
    let port = serve(routes);
    download_hls_vod(&format!("http://127.0.0.1:{port}/v.m3u8"), &dest).unwrap();
    assert_eq!(std::fs::read(&dest).unwrap(), b"AABB");
    std::fs::remove_file(dest).ok();
}

#[test]
fn relative_segments_resolve_against_the_redirected_playlist() {
    let mut routes: Routes = HashMap::new();
    routes.insert("/old/v.m3u8", (301, Vec::new(), Some("/cdn/v.m3u8")));
    routes.insert("/cdn/v.m3u8", (200, playlist("#EXTINF:1,\ns.ts\n"), None));
    routes.insert("/cdn/s.ts", (200, b"SEG".to_vec(), None));
    let port = serve(routes);
    let dest = temp("redirect");
    download_hls_vod(&format!("http://127.0.0.1:{port}/old/v.m3u8"), &dest).unwrap();
    assert_eq!(std::fs::read(&dest).unwrap(), b"SEG");
    std::fs::remove_file(dest).ok();
}

#[test]
fn a_master_playlist_downloads_its_first_variant() {
    let mut routes: Routes = HashMap::new();
    routes.insert(
        "/m.m3u8",
        (
            200,
            b"#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=900000,RESOLUTION=640x360\nlow.m3u8\n".to_vec(),
            None,
        ),
    );
    routes.insert("/low.m3u8", (200, playlist("#EXTINF:1,\ns.ts\n"), None));
    routes.insert("/s.ts", (200, b"LOW".to_vec(), None));
    let port = serve(routes);
    let dest = temp("master");
    download_hls_vod(&format!("http://127.0.0.1:{port}/m.m3u8"), &dest).unwrap();
    assert_eq!(std::fs::read(&dest).unwrap(), b"LOW");
    std::fs::remove_file(dest).ok();
}

#[test]
fn encrypted_playlists_are_refused_before_any_segment_is_written() {
    let mut routes: Routes = HashMap::new();
    routes.insert(
        "/v.m3u8",
        (
            200,
            playlist("#EXT-X-KEY:METHOD=AES-128,URI=\"k.bin\"\n#EXTINF:1,\ns.ts\n"),
            None,
        ),
    );
    routes.insert("/s.ts", (200, b"CIPHER".to_vec(), None));
    let port = serve(routes);
    let dest = temp("aes");
    let err = download_hls_vod(&format!("http://127.0.0.1:{port}/v.m3u8"), &dest).unwrap_err();
    assert!(err.contains("AES-128"), "{err}");
    assert!(!dest.exists());
}

#[test]
fn a_whole_file_reply_to_a_ranged_request_is_sliced() {
    let mut routes: Routes = HashMap::new();
    routes.insert(
        "/v.m3u8",
        (
            200,
            playlist(
                "#EXT-X-BYTERANGE:3@0\n#EXTINF:1,\nf.ts\n#EXT-X-BYTERANGE:3\n#EXTINF:1,\nf.ts\n",
            ),
            None,
        ),
    );
    routes.insert("/f.ts", (200, b"abcdef".to_vec(), None));
    let port = serve(routes);
    let dest = temp("range");
    download_hls_vod(&format!("http://127.0.0.1:{port}/v.m3u8"), &dest).unwrap();
    assert_eq!(std::fs::read(&dest).unwrap(), b"abcdef");
    std::fs::remove_file(dest).ok();
}
