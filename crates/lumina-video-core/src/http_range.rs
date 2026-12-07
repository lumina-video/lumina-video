use std::io::{Read, Seek, SeekFrom};
use std::sync::OnceLock;
use std::time::Duration;

use http_body_util::{BodyExt, Empty};
use hyper::body::Bytes;
use hyper::{header, Request, Uri};
use hyper_rustls::HttpsConnectorBuilder;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use url::Url;

const MAX_REDIRECTS: usize = 5;
const CHUNK: u64 = 256 * 1024;
const MAX_WHOLE_BODY: usize = 256 * 1024 * 1024;
const REQUEST_DEADLINE: Duration = Duration::from_secs(30);

fn runtime() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("tokio runtime")
    })
}

pub struct RangeResponse {
    pub status: u16,
    pub total_len: Option<u64>,
    pub bytes: Vec<u8>,
}

fn resolve(current: &Uri, location: &str) -> Option<Uri> {
    let base = Url::parse(&current.to_string()).ok()?;
    base.join(location).ok()?.as_str().parse().ok()
}

async fn fetch_range(
    url: &str,
    start: u64,
    len: u64,
    deadline: Duration,
) -> Result<RangeResponse, String> {
    tokio::time::timeout(deadline, fetch_range_unbounded(url, start, len))
        .await
        .map_err(|_| format!("{url}: range request timed out"))?
}

async fn fetch_range_unbounded(url: &str, start: u64, len: u64) -> Result<RangeResponse, String> {
    let mut current: Uri = url.parse().map_err(|_| "bad uri".to_string())?;
    let https = HttpsConnectorBuilder::new()
        .with_native_roots()
        .map_err(|e| format!("tls roots: {e}"))?
        .https_or_http()
        .enable_http1()
        .build();
    let client: Client<_, Empty<Bytes>> = Client::builder(TokioExecutor::new()).build(https);
    let end = start.saturating_add(len.max(1)) - 1;
    let mut redirects = 0;
    let res = loop {
        let authority = current.authority().ok_or("missing host")?.clone();
        let req = Request::builder()
            .uri(current.clone())
            .header(header::HOST, authority.as_str())
            .header(header::RANGE, format!("bytes={start}-{end}"))
            .body(Empty::<Bytes>::new())
            .map_err(|e| e.to_string())?;
        let res = client.request(req).await.map_err(|e| e.to_string())?;
        if res.status().is_redirection() {
            redirects += 1;
            if redirects > MAX_REDIRECTS {
                return Err("too many redirects".into());
            }
            let location = res
                .headers()
                .get(header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .ok_or("redirect without location")?
                .to_string();
            current = resolve(&current, &location).ok_or("bad redirect")?;
            continue;
        }
        break res;
    };
    let status = res.status().as_u16();
    if status != 200 && status != 206 {
        return Err(format!("http status {status}"));
    }
    let total_len = res
        .headers()
        .get(header::CONTENT_RANGE)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.rsplit('/').next())
        .and_then(|v| v.parse::<u64>().ok())
        .or_else(|| {
            (status == 200)
                .then(|| {
                    res.headers()
                        .get(header::CONTENT_LENGTH)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|v| v.parse::<u64>().ok())
                })
                .flatten()
        });
    let limit = if status == 206 {
        len.max(1) as usize
    } else {
        MAX_WHOLE_BODY
    };
    let mut body = res.into_body();
    let mut bytes = Vec::new();
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|e| e.to_string())?;
        if let Ok(chunk) = frame.into_data() {
            if bytes.len() + chunk.len() > limit {
                return Err("body too large".into());
            }
            bytes.extend_from_slice(&chunk);
        }
    }
    Ok(RangeResponse {
        status,
        total_len,
        bytes,
    })
}

pub struct HttpRangeReader {
    url: String,
    len: u64,
    pos: u64,
    window: Vec<u8>,
    window_start: u64,
    whole: Option<Vec<u8>>,
    deadline: Duration,
}

impl HttpRangeReader {
    pub fn open(url: &str) -> Result<Self, String> {
        Self::open_with_deadline(url, REQUEST_DEADLINE)
    }

    pub fn open_with_deadline(url: &str, deadline: Duration) -> Result<Self, String> {
        let first = runtime().block_on(fetch_range(url, 0, CHUNK, deadline))?;
        let mut reader = Self {
            url: url.to_string(),
            len: 0,
            pos: 0,
            window: Vec::new(),
            window_start: 0,
            whole: None,
            deadline,
        };
        if first.status == 206 {
            reader.len = first
                .total_len
                .ok_or("range response without total length")?;
            reader.window = first.bytes;
        } else {
            reader.len = first.bytes.len() as u64;
            reader.whole = Some(first.bytes);
        }
        Ok(reader)
    }

    pub fn supports_ranges(&self) -> bool {
        self.whole.is_none()
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Read for HttpRangeReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() || self.pos >= self.len {
            return Ok(0);
        }
        if let Some(whole) = &self.whole {
            let start = self.pos as usize;
            let n = buf.len().min(whole.len() - start);
            buf[..n].copy_from_slice(&whole[start..start + n]);
            self.pos += n as u64;
            return Ok(n);
        }
        let end = self.window_start + self.window.len() as u64;
        if self.pos < self.window_start || self.pos >= end {
            let want = CHUNK.max(buf.len() as u64).min(self.len - self.pos);
            let got = runtime()
                .block_on(fetch_range(&self.url, self.pos, want, self.deadline))
                .map_err(std::io::Error::other)?;
            if got.status != 206 {
                self.len = got.bytes.len() as u64;
                self.whole = Some(got.bytes);
                return self.read(buf);
            }
            if got.bytes.is_empty() {
                return Ok(0);
            }
            self.window = got.bytes;
            self.window_start = self.pos;
        }
        let offset = (self.pos - self.window_start) as usize;
        let available = &self.window[offset..];
        let n = available.len().min(buf.len());
        buf[..n].copy_from_slice(&available[..n]);
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for HttpRangeReader {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        let target = match pos {
            SeekFrom::Start(p) => p,
            SeekFrom::Current(d) => self.pos.saturating_add_signed(d),
            SeekFrom::End(d) => self.len.saturating_add_signed(d),
        };
        self.pos = target;
        Ok(target)
    }
}
