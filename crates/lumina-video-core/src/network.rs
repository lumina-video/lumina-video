use std::{error::Error, fmt};

use http_body_util::{BodyExt, Empty};
use hyper::{
    body::Bytes,
    header::{self},
    Request, Uri,
};
use hyper_rustls::HttpsConnectorBuilder;
use hyper_util::{client::legacy::Client, rt::TokioExecutor};
use url::Url;

/// Default max body size (20MB) for general HTTP requests
const MAX_BODY_BYTES: usize = 20 * 1024 * 1024;

/// Max body size for video downloads (1GB)
const MAX_VIDEO_BODY_BYTES: usize = 1024 * 1024 * 1024;

pub async fn http_req(url: &str) -> Result<HyperHttpResponse, HyperHttpError> {
    http_req_with_limit(url, MAX_BODY_BYTES).await
}

/// HTTP request with larger body size limit for video downloads
pub async fn http_req_video(url: &str) -> Result<HyperHttpResponse, HyperHttpError> {
    http_req_with_limit(url, MAX_VIDEO_BODY_BYTES).await
}

/// Stream a video download to a file, calling progress callback for each chunk.
/// The on_start callback receives the content_length (if known from headers) before streaming.
/// Returns (content_length, content_type) if available.
pub async fn http_stream_to_file<S, F>(
    url: &str,
    mut file: std::fs::File,
    mut on_start: S,
    mut on_chunk: F,
) -> Result<(Option<u64>, Option<String>), HyperHttpError>
where
    S: FnMut(Option<u64>),
    F: FnMut(usize),
{
    use std::io::Write;

    let mut current_uri: Uri = url.parse().map_err(|_| HyperHttpError::Uri)?;

    #[cfg(target_os = "android")]
    let https = {
        HttpsConnectorBuilder::new()
            .with_webpki_roots()
            .https_or_http()
            .enable_http1()
            .build()
    };

    #[cfg(not(target_os = "android"))]
    let https = {
        let builder = HttpsConnectorBuilder::new()
            .with_native_roots()
            .map_err(|err| {
                tracing::error!("Failed to load native root certificates: {err}");
                HyperHttpError::TlsConfig
            })?;
        builder.https_or_http().enable_http1().build()
    };

    let client: Client<_, Empty<Bytes>> = Client::builder(TokioExecutor::new()).build(https);

    const MAX_REDIRECTS: usize = 5;
    let mut redirects = 0;

    let res = loop {
        let authority = current_uri.authority().ok_or(HyperHttpError::Host)?.clone();

        let req = Request::builder()
            .uri(current_uri.clone())
            .header(hyper::header::HOST, authority.as_str())
            .body(Empty::<Bytes>::new())
            .map_err(|e| HyperHttpError::Hyper(Box::new(e)))?;

        let res = client
            .request(req)
            .await
            .map_err(|e| HyperHttpError::Hyper(Box::new(e)))?;

        if res.status().is_redirection() {
            if redirects >= MAX_REDIRECTS {
                return Err(HyperHttpError::TooManyRedirects);
            }

            let location_header = res
                .headers()
                .get(header::LOCATION)
                .ok_or(HyperHttpError::MissingRedirectLocation)?
                .clone();

            let location = location_header
                .to_str()
                .map_err(|_| HyperHttpError::InvalidRedirectLocation)?
                .to_string();

            res.into_body()
                .collect()
                .await
                .map_err(|e| HyperHttpError::Hyper(Box::new(e)))?;

            current_uri = resolve_redirect(&current_uri, &location)?;
            redirects += 1;
            continue;
        } else if !res.status().is_success() {
            // Return error for non-2xx status codes
            return Err(HyperHttpError::HttpStatus(res.status().as_u16()));
        } else {
            break res;
        }
    };

    let content_type: Option<String> = res
        .headers()
        .get(hyper::header::CONTENT_TYPE)
        .and_then(|t| t.to_str().ok())
        .map(|s| s.to_string());

    let content_length: Option<u64> = res
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|s| s.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());

    // Notify caller of content length BEFORE streaming starts
    on_start(content_length);

    // Stream body directly to file
    let mut body = res.into_body();

    while let Some(frame_result) = body.frame().await {
        let frame = frame_result.map_err(|e| HyperHttpError::Hyper(Box::new(e)))?;

        if let Ok(chunk) = frame.into_data() {
            let chunk: Bytes = chunk;
            file.write_all(&chunk)
                .map_err(|e| HyperHttpError::Hyper(Box::new(e)))?;
            on_chunk(chunk.len());
        }
    }

    // Sync once at the end to ensure all data is flushed to disk
    file.sync_all()
        .map_err(|e| HyperHttpError::Hyper(Box::new(e)))?;

    Ok((content_length, content_type))
}

async fn http_req_with_limit(
    url: &str,
    max_body_bytes: usize,
) -> Result<HyperHttpResponse, HyperHttpError> {
    let fetched = http_get(url, max_body_bytes, None).await?;
    Ok(HyperHttpResponse {
        content_type: fetched.content_type,
        bytes: fetched.bytes,
    })
}

struct Fetched {
    final_url: String,
    status: u16,
    content_type: Option<String>,
    bytes: Vec<u8>,
}

async fn http_get(
    url: &str,
    max_body_bytes: usize,
    range: Option<(u64, u64)>,
) -> Result<Fetched, HyperHttpError> {
    let mut current_uri: Uri = url.parse().map_err(|_| HyperHttpError::Uri)?;

    // On Android, use bundled webpki-roots since native root certs aren't accessible
    // from Rust native code. On other platforms, use native system roots.
    #[cfg(target_os = "android")]
    let https = {
        let builder = HttpsConnectorBuilder::new()
            .with_webpki_roots()
            .https_or_http()
            .enable_http1()
            .build();
        builder
    };

    #[cfg(not(target_os = "android"))]
    let https = {
        let builder = HttpsConnectorBuilder::new()
            .with_native_roots()
            .map_err(|err| {
                tracing::error!("Failed to load native root certificates: {err}");
                HyperHttpError::TlsConfig
            })?;

        builder.https_or_http().enable_http1().build()
    };

    let client: Client<_, Empty<Bytes>> = Client::builder(TokioExecutor::new()).build(https);

    const MAX_REDIRECTS: usize = 5;
    let mut redirects = 0;

    let res = loop {
        let authority = current_uri.authority().ok_or(HyperHttpError::Host)?.clone();

        // Fetch the url...
        let mut builder = Request::builder()
            .uri(current_uri.clone())
            .header(hyper::header::HOST, authority.as_str());
        if let Some((offset, len)) = range {
            builder = builder.header(
                header::RANGE,
                format!("bytes={}-{}", offset, offset + len.saturating_sub(1)),
            );
        }
        let req = builder
            .body(Empty::<Bytes>::new())
            .map_err(|e| HyperHttpError::Hyper(Box::new(e)))?;

        let res = client
            .request(req)
            .await
            .map_err(|e| HyperHttpError::Hyper(Box::new(e)))?;

        if res.status().is_redirection() {
            if redirects >= MAX_REDIRECTS {
                return Err(HyperHttpError::TooManyRedirects);
            }

            let location_header = res
                .headers()
                .get(header::LOCATION)
                .ok_or(HyperHttpError::MissingRedirectLocation)?
                .clone();

            let location = location_header
                .to_str()
                .map_err(|_| HyperHttpError::InvalidRedirectLocation)?
                .to_string();

            res.into_body()
                .collect()
                .await
                .map_err(|e| HyperHttpError::Hyper(Box::new(e)))?;

            current_uri = resolve_redirect(&current_uri, &location)?;
            redirects += 1;
            continue;
        } else {
            break res;
        }
    };

    let status = res.status().as_u16();
    let content_type: Option<String> = res
        .headers()
        .get(hyper::header::CONTENT_TYPE)
        .and_then(|t| t.to_str().ok())
        .map(|s| s.to_string());

    let content_length: Option<usize> = res
        .headers()
        .get(header::CONTENT_LENGTH)
        .and_then(|s| s.to_str().ok())
        .and_then(|s| s.parse::<usize>().ok());

    if let Some(len) = content_length {
        if len > max_body_bytes {
            return Err(HyperHttpError::BodyTooLarge);
        }
    }

    // Stream body with incremental size checking to avoid memory exhaustion
    let mut body = res.into_body();
    let mut bytes = Vec::with_capacity(content_length.unwrap_or(0).min(max_body_bytes));

    while let Some(frame_result) = body.frame().await {
        let frame = frame_result.map_err(|e| HyperHttpError::Hyper(Box::new(e)))?;

        if let Ok(chunk) = frame.into_data() {
            let chunk: Bytes = chunk;
            // Check size BEFORE allocating
            if bytes.len() + chunk.len() > max_body_bytes {
                return Err(HyperHttpError::BodyTooLarge);
            }
            bytes.extend_from_slice(&chunk);
        }
    }

    Ok(Fetched {
        final_url: current_uri.to_string(),
        status,
        content_type,
        bytes,
    })
}

#[derive(Debug)]
pub enum HyperHttpError {
    Hyper(Box<dyn std::error::Error + Send + Sync>),
    Host,
    Uri,
    BodyTooLarge,
    TooManyRedirects,
    MissingRedirectLocation,
    InvalidRedirectLocation,
    TlsConfig,
    HttpStatus(u16),
}

pub const VARIANT_FETCH_DEADLINE: std::time::Duration = std::time::Duration::from_secs(5);

pub fn fetch_variants(url: &str) -> Vec<crate::media_info::Variant> {
    fetch_variants_within(url, VARIANT_FETCH_DEADLINE)
}

pub fn fetch_variants_within(
    url: &str,
    deadline: std::time::Duration,
) -> Vec<crate::media_info::Variant> {
    if !crate::media_info::is_adaptive_url(url) || !url.starts_with("http") {
        return Vec::new();
    }
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        return Vec::new();
    };
    let fetch = async { tokio::time::timeout(deadline, http_get(url, MAX_BODY_BYTES, None)).await };
    match runtime.block_on(fetch) {
        Ok(Ok(resp)) => crate::media_info::parse_variants(
            &resp.final_url,
            &String::from_utf8_lossy(&resp.bytes),
        ),
        Ok(Err(e)) => {
            tracing::debug!("variant fetch failed: {e}");
            Vec::new()
        }
        Err(_) => {
            tracing::debug!("variant fetch timed out");
            Vec::new()
        }
    }
}

const MAX_HLS_DOWNLOAD_BYTES: u64 = 1024 * 1024 * 1024;
const HLS_REQUEST_DEADLINE: std::time::Duration = std::time::Duration::from_secs(30);

fn hls_fetch(
    runtime: &tokio::runtime::Runtime,
    url: &str,
    max_body_bytes: usize,
    range: Option<(u64, u64)>,
    deadline: std::time::Duration,
) -> Result<Fetched, String> {
    let fetched = runtime
        .block_on(async {
            tokio::time::timeout(deadline, http_get(url, max_body_bytes, range)).await
        })
        .map_err(|_| format!("{url}: fetch failed, request timed out"))?
        .map_err(|e| format!("{url}: fetch failed, {e}"))?;
    if !(200..300).contains(&fetched.status) {
        return Err(format!("{url}: HTTP status {}", fetched.status));
    }
    Ok(fetched)
}

fn hls_runtime() -> Result<tokio::runtime::Runtime, String> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())
}

pub fn fetch_text(url: &str) -> Result<String, String> {
    let runtime = hls_runtime()?;
    let fetched = hls_fetch(&runtime, url, MAX_BODY_BYTES, None, HLS_REQUEST_DEADLINE)?;
    Ok(String::from_utf8_lossy(&fetched.bytes).into_owned())
}

pub fn download_hls_vod(playlist_url: &str, dest: &std::path::Path) -> Result<(), String> {
    download_hls_vod_within(playlist_url, dest, HLS_REQUEST_DEADLINE)
}

pub fn download_hls_vod_within(
    playlist_url: &str,
    dest: &std::path::Path,
    deadline: std::time::Duration,
) -> Result<(), String> {
    use std::io::Write;

    let runtime = hls_runtime()?;
    let mut fetched = match hls_fetch(&runtime, playlist_url, MAX_BODY_BYTES, None, deadline) {
        Ok(fetched) => fetched,
        Err(_) => hls_fetch(&runtime, playlist_url, MAX_BODY_BYTES, None, deadline)?,
    };
    let mut body = String::from_utf8_lossy(&fetched.bytes).into_owned();
    let mut media = crate::media_info::parse_hls_media(&fetched.final_url, &body);
    if body.contains("#EXT-X-STREAM-INF:") {
        let variants = crate::media_info::parse_variants(&fetched.final_url, &body);
        let first = variants
            .first()
            .and_then(|v| v.uri.clone())
            .ok_or_else(|| "HLS playlist has no segments".to_string())?;
        fetched = hls_fetch(&runtime, &first, MAX_BODY_BYTES, None, deadline)?;
        body = String::from_utf8_lossy(&fetched.bytes).into_owned();
        media = crate::media_info::parse_hls_media(&fetched.final_url, &body);
    }
    if let Some(method) = media.encryption {
        return Err(format!("encrypted HLS ({method}) is not supported"));
    }
    if !media.ended {
        return Err("live HLS playlists are not supported".to_string());
    }
    if media.segment_count() == 0 {
        return Err("HLS playlist has no segments".to_string());
    }
    let mut file = std::fs::File::create(dest).map_err(|e| e.to_string())?;
    let mut total = 0u64;
    for part in &media.parts {
        let remaining = (MAX_HLS_DOWNLOAD_BYTES - total.min(MAX_HLS_DOWNLOAD_BYTES)) as usize;
        let resp = hls_fetch(&runtime, &part.uri, remaining, part.range, deadline)?;
        let bytes: &[u8] = match part.range {
            Some((offset, len)) if resp.status == 200 => {
                let start = offset as usize;
                let end = start.saturating_add(len as usize);
                resp.bytes
                    .get(start..end)
                    .ok_or_else(|| format!("{}: range outside the response", part.uri))?
            }
            _ => &resp.bytes,
        };
        total += bytes.len() as u64;
        if total > MAX_HLS_DOWNLOAD_BYTES {
            return Err("HLS stream is larger than the download limit".to_string());
        }
        file.write_all(bytes).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[derive(Debug)]
pub struct HyperHttpResponse {
    pub content_type: Option<String>,
    pub bytes: Vec<u8>,
}

impl Error for HyperHttpError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Hyper(e) => Some(&**e),
            _ => None,
        }
    }
}

impl fmt::Display for HyperHttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Hyper(e) => write!(f, "Hyper error: {e}"),
            Self::Host => write!(f, "Missing host in URL"),
            Self::Uri => write!(f, "Invalid URI"),
            Self::BodyTooLarge => write!(f, "Body too large"),
            Self::TooManyRedirects => write!(f, "Too many redirect responses"),
            Self::MissingRedirectLocation => write!(f, "Redirect response missing Location header"),
            Self::InvalidRedirectLocation => write!(f, "Invalid redirect Location header"),
            Self::TlsConfig => write!(f, "TLS configuration error (missing root certificates)"),
            Self::HttpStatus(code) => write!(f, "HTTP error status: {code}"),
        }
    }
}

fn resolve_redirect(current: &Uri, location: &str) -> Result<Uri, HyperHttpError> {
    if let Ok(uri) = location.parse::<Uri>() {
        if uri.scheme().is_some() {
            return Ok(uri);
        }
    }

    let base = Url::parse(&current.to_string()).map_err(|_| HyperHttpError::Uri)?;
    let joined = base
        .join(location)
        .map_err(|_| HyperHttpError::InvalidRedirectLocation)?;

    joined
        .as_str()
        .parse::<Uri>()
        .map_err(|_| HyperHttpError::InvalidRedirectLocation)
}
