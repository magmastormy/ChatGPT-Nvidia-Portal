use crate::gateway::state::GatewayState;
use axum::body::{Body, Bytes};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::Response;
use futures_util::StreamExt;
use reqwest::header::HeaderValue as ReqwestHeaderValue;
use std::sync::{Arc, OnceLock};
use tokio::sync::mpsc;

const UPSTREAM_BASE: &str = "https://integrate.api.nvidia.com/v1";
/// Max wait to establish a connection / for response headers.
const UPSTREAM_CONNECT_TIMEOUT_SECS: u64 = 15;
/// Max wait for upstream response headers (TTFB).
const UPSTREAM_TTFB_TIMEOUT_SECS: u64 = 120;
/// Max idle gap between upstream body bytes. Agentic turns stream for minutes,
/// so a total-request timeout would kill healthy streams — this only fails
/// when upstream truly stalls.
const UPSTREAM_IDLE_TIMEOUT_SECS: u64 = 120;
/// Cap for buffered (non-streaming) requests end-to-end.
const UPSTREAM_BUFFERED_TIMEOUT_SECS: u64 = 600;

pub struct UpstreamProxy {
    client: reqwest::Client,
}

impl UpstreamProxy {
    pub fn new() -> Result<Self, reqwest::Error> {
        // No total-request timeout: streaming bodies legitimately run for
        // minutes. Stalls are caught by per-call TTFB/idle timeouts instead.
        let client = reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(UPSTREAM_CONNECT_TIMEOUT_SECS))
            .build()?;
        Ok(Self { client })
    }

    fn upstream_url(path: &str) -> reqwest::Url {
        let path = path.trim_start_matches('/');
        format!("{}/{}", UPSTREAM_BASE, path).parse().unwrap()
    }

    /// Forward only Content-Type and Authorization headers to NVIDIA.
    /// Returns a reqwest HeaderMap (built directly to avoid http crate version mismatches).
    fn build_upstream_headers(
        incoming: &HeaderMap,
        api_key: &str,
    ) -> reqwest::header::HeaderMap {
        let mut headers = reqwest::header::HeaderMap::new();
        if let Some(ct) = incoming.get(header::CONTENT_TYPE) {
            headers.insert(
                reqwest::header::CONTENT_TYPE,
                ReqwestHeaderValue::from_bytes(ct.as_bytes()).unwrap(),
            );
        }
        headers.insert(
            reqwest::header::AUTHORIZATION,
            ReqwestHeaderValue::from_str(&format!("Bearer {}", api_key)).unwrap(),
        );
        headers
    }

    fn axum_method_to_reqwest(method: &axum::http::Method) -> reqwest::Method {
        match method {
            m if m == axum::http::Method::GET => reqwest::Method::GET,
            m if m == axum::http::Method::POST => reqwest::Method::POST,
            m if m == axum::http::Method::PUT => reqwest::Method::PUT,
            m if m == axum::http::Method::DELETE => reqwest::Method::DELETE,
            m if m == axum::http::Method::PATCH => reqwest::Method::PATCH,
            m if m == axum::http::Method::HEAD => reqwest::Method::HEAD,
            m if m == axum::http::Method::OPTIONS => reqwest::Method::OPTIONS,
            _ => reqwest::Method::POST,
        }
    }

    /// Execute a non-streaming upstream request, returning an axum Response.
    pub async fn request_buffered(
        &self,
        state: &Arc<GatewayState>,
        method: &axum::http::Method,
        path: &str,
        incoming_headers: &HeaderMap,
        body: Bytes,
    ) -> Result<Response<Body>, Box<dyn std::error::Error + Send + Sync>> {
        let api_key = state
            .nvidia_api_key()
            .ok_or("NVIDIA_API_KEY not configured")?;
        let url = Self::upstream_url(path);
        let headers = Self::build_upstream_headers(incoming_headers, &api_key);

        let req_method = Self::axum_method_to_reqwest(method);
        let mut req = self.client.request(req_method, url);
        req = req
            .headers(headers)
            .timeout(std::time::Duration::from_secs(UPSTREAM_BUFFERED_TIMEOUT_SECS));
        if !body.is_empty() {
            req = req.body(body);
        }

        let upstream_resp = req.send().await?;
        let status = upstream_resp.status().as_u16();
        let upstream_headers = upstream_resp.headers().clone();

        let body_bytes = upstream_resp.bytes().await?;

        let mut axum_resp = Response::new(Body::from(body_bytes));
        *axum_resp.status_mut() =
            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY);
        // Copy upstream headers into axum response header by header
        for (name, value) in upstream_headers.iter() {
            if let Ok(value) = axum::http::HeaderValue::from_bytes(value.as_bytes()) {
                axum_resp
                    .headers_mut()
                    .insert(header::HeaderName::from_bytes(name.as_str().as_bytes()).unwrap(), value);
            }
        }
        Ok(axum_resp)
    }

    /// Execute a streaming upstream request with client-disconnect cancellation.
    /// Returns an axum Response whose body streams bytes from NVIDIA.
    /// When the client stops consuming the stream, the upstream request is cancelled.
    pub async fn request_streaming(
        &self,
        state: &Arc<GatewayState>,
        method: &axum::http::Method,
        path: &str,
        incoming_headers: &HeaderMap,
        body: Bytes,
    ) -> Result<Response<Body>, Box<dyn std::error::Error + Send + Sync>> {
        let api_key = state
            .nvidia_api_key()
            .ok_or("NVIDIA_API_KEY not configured")?;
        let url = Self::upstream_url(path);
        let headers = Self::build_upstream_headers(incoming_headers, &api_key);

        let req_method = Self::axum_method_to_reqwest(method);
        let mut req = self.client.request(req_method, url);
        req = req.headers(headers);
        if !body.is_empty() {
            req = req.body(body);
        }

        // TTFB cap only — the body streams afterwards with its own idle timeout.
        let upstream_resp = tokio::time::timeout(
            std::time::Duration::from_secs(UPSTREAM_TTFB_TIMEOUT_SECS),
            req.send(),
        )
        .await
        .map_err(|_| -> Box<dyn std::error::Error + Send + Sync> {
            "upstream timed out waiting for response headers".into()
        })??;
        let status = upstream_resp.status().as_u16();
        let upstream_headers = upstream_resp.headers().clone();
        let upstream_stream = upstream_resp.bytes_stream();

        // mpsc channel between upstream reader task and axum response stream.
        // When the client disconnects, the ReceiverStream is dropped, the receiver half
        // closes, tx.send() fails, and the upstream reader task stops. The reqwest
        // response is then dropped, closing the upstream connection.
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(16);

        tokio::spawn(async move {
            let mut stream = upstream_stream;
            loop {
                let item = match tokio::time::timeout(
                    std::time::Duration::from_secs(UPSTREAM_IDLE_TIMEOUT_SECS),
                    stream.next(),
                )
                .await
                {
                    Ok(Some(item)) => item,
                    Ok(None) => break,
                    Err(_) => {
                        let _ = tx
                            .send(Err(std::io::Error::new(
                                std::io::ErrorKind::TimedOut,
                                "upstream stalled: no data for 120s",
                            )))
                            .await;
                        break;
                    }
                };
                match item {
                    Ok(bytes) => {
                        if tx.send(Ok(bytes)).await.is_err() {
                            break; // receiver dropped -> client disconnected
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(std::io::Error::other(e))).await;
                        break;
                    }
                }
            }
        });

        let byte_stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        let body = Body::from_stream(byte_stream);

        let mut axum_resp = Response::new(body);
        *axum_resp.status_mut() =
            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY);
        // Copy upstream headers into axum response header by header
        for (name, value) in upstream_headers.iter() {
            if let Ok(value) = axum::http::HeaderValue::from_bytes(value.as_bytes()) {
                axum_resp
                    .headers_mut()
                    .insert(header::HeaderName::from_bytes(name.as_str().as_bytes()).unwrap(), value);
            }
        }
        Ok(axum_resp)
    }
}

impl Default for UpstreamProxy {
    fn default() -> Self {
        Self::new().expect("failed to build HTTP client")
    }
}

/// Fetch available model IDs from NVIDIA's /models endpoint.
pub async fn fetch_model_ids(state: &Arc<GatewayState>) -> Result<Vec<String>, String> {
    let api_key = state
        .nvidia_api_key()
        .ok_or_else(|| "NVIDIA_API_KEY not configured".to_string())?;
    let url = format!("{}/models", UPSTREAM_BASE);

    let resp = UpstreamProxy::shared()
        .client
        .get(&url)
        .header(
            reqwest::header::AUTHORIZATION,
            reqwest::header::HeaderValue::from_str(&format!("Bearer {}", api_key))
                .map_err(|e| e.to_string())?,
        )
        .send()
        .await
        .map_err(|e| format!("failed to reach NVIDIA /models: {}", e))?;

    if !resp.status().is_success() {
        return Err(format!("NVIDIA /models returned {}", resp.status()));
    }

    let value: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    let mut ids: Vec<String> = value
        .get("data")
        .and_then(|d| d.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|m| m.get("id").and_then(|i| i.as_str()).map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    ids.sort();
    Ok(ids)
}

static SHARED_PROXY: OnceLock<UpstreamProxy> = OnceLock::new();

impl UpstreamProxy {
    /// Process-wide client so connection pooling survives across requests.
    pub fn shared() -> &'static UpstreamProxy {
        SHARED_PROXY.get_or_init(|| UpstreamProxy::default())
    }
}
