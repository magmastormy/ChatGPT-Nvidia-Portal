use axum::{
    body::{Body, Bytes},
    extract::{Request, State},
    http::{HeaderMap, Method, StatusCode},
    response::Response,
    routing::post,
    Router,
};
use futures_util::stream::StreamExt;
use serde_json::Value;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::net::TcpListener;
use tokio::sync::{broadcast, Notify};

const DEFAULT_MODEL: &str = "moonshotai/kimi-k3.1-pro";
const UPSTREAM_BASE: &str = "https://integrate.api.nvidia.com/v1";
const UPSTREAM_TIMEOUT_SECS: u64 = 30;
const LOG_CAPACITY: usize = 500;

#[derive(Clone)]
struct LogEntry {
    timestamp: String,
    path: String,
    status: u16,
    error: Option<String>,
}

struct AppStateInner {
    nvidia_api_key: Option<String>,
    model: String,
    logs: Vec<LogEntry>,
}

struct AppState {
    inner: Mutex<AppStateInner>,
    is_running: AtomicBool,
    log_tx: broadcast::Sender<LogEntry>,
}

impl AppState {
    fn new(nvidia_api_key: Option<String>, default_model: &str) -> Self {
        let (log_tx, _) = broadcast::channel(128);
        Self {
            inner: Mutex::new(AppStateInner {
                nvidia_api_key,
                model: default_model.to_string(),
                logs: Vec::with_capacity(LOG_CAPACITY),
            }),
            is_running: AtomicBool::new(false),
            log_tx,
        }
    }

    fn api_key_configured(&self) -> bool {
        self.inner.lock().unwrap().nvidia_api_key.is_some()
    }

    fn current_model(&self) -> String {
        self.inner.lock().unwrap().model.clone()
    }

    fn set_model(&self, model: String) {
        self.inner.lock().unwrap().model = model;
    }

    fn log(&self, entry: LogEntry) {
        let mut inner = self.inner.lock().unwrap();
        if inner.logs.len() >= LOG_CAPACITY {
            inner.logs.remove(0);
        }
        inner.logs.push(entry.clone());
        let _ = self.log_tx.send(entry);
    }

    fn recent_logs(&self) -> Vec<LogEntry> {
        self.inner.lock().unwrap().logs.clone()
    }
}

struct UpstreamProxy {
    client: reqwest::Client,
}

impl UpstreamProxy {
    fn new() -> Result<Self, reqwest::Error> {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(UPSTREAM_TIMEOUT_SECS))
            .build()?;
        Ok(Self { client })
    }

    fn upstream_url(path: &str) -> reqwest::Url {
        let path = path.trim_start_matches('/');
        format!("{}/{}", UPSTREAM_BASE, path).parse().unwrap()
    }

    fn build_upstream_headers(
        incoming: &HeaderMap,
        api_key: &str,
    ) -> reqwest::header::HeaderMap {
        let mut headers = reqwest::header::HeaderMap::new();
        if let Some(ct) = incoming.get(axum::http::header::CONTENT_TYPE) {
            headers.insert(
                reqwest::header::CONTENT_TYPE,
                reqwest::header::HeaderValue::from_bytes(ct.as_bytes()).unwrap(),
            );
        }
        headers.insert(
            reqwest::header::AUTHORIZATION,
            reqwest::header::HeaderValue::from_str(&format!("Bearer {}", api_key)).unwrap(),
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

    async fn request_buffered(
        &self,
        state: &Arc<AppState>,
        method: &axum::http::Method,
        path: &str,
        incoming_headers: &HeaderMap,
        body: Bytes,
    ) -> Result<Response<Body>, Box<dyn std::error::Error + Send + Sync>> {
        let nvidia_key = {
            let inner = state.inner.lock().unwrap();
            inner.nvidia_api_key.clone()
        };
        let nvidia_key = nvidia_key.ok_or("NVIDIA_API_KEY not configured")?;
        let url = Self::upstream_url(path);
        let headers = Self::build_upstream_headers(incoming_headers, &nvidia_key);

        let req_method = Self::axum_method_to_reqwest(method);
        let mut req = self.client.request(req_method, url);
        req = req.headers(headers);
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
        for (name, value) in upstream_headers.iter() {
            if let Ok(value) = axum::http::HeaderValue::from_bytes(value.as_bytes()) {
                axum_resp
                    .headers_mut()
                    .insert(axum::http::HeaderName::from_bytes(name.as_str().as_bytes()).unwrap(), value);
            }
        }
        Ok(axum_resp)
    }

    async fn request_streaming(
        &self,
        state: &Arc<AppState>,
        method: &axum::http::Method,
        path: &str,
        incoming_headers: &HeaderMap,
        body: Bytes,
    ) -> Result<Response<Body>, Box<dyn std::error::Error + Send + Sync>> {
        let nvidia_key = {
            let inner = state.inner.lock().unwrap();
            inner.nvidia_api_key.clone()
        };
        let nvidia_key = nvidia_key.ok_or("NVIDIA_API_KEY not configured")?;
        let url = Self::upstream_url(path);
        let headers = Self::build_upstream_headers(incoming_headers, &nvidia_key);

        let req_method = Self::axum_method_to_reqwest(method);
        let mut req = self.client.request(req_method, url);
        req = req.headers(headers);
        if !body.is_empty() {
            req = req.body(body);
        }

        let upstream_resp = req.send().await?;
        let status = upstream_resp.status().as_u16();
        let upstream_headers = upstream_resp.headers().clone();
        let upstream_stream = upstream_resp.bytes_stream();

        let (tx, rx) = tokio::sync::mpsc::channel(16);

        tokio::spawn(async move {
            let mut stream = upstream_stream;
            while let Some(item) = stream.next().await {
                match item {
                    Ok(bytes) => {
                        if tx.send(Ok(bytes)).await.is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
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
        for (name, value) in upstream_headers.iter() {
            if let Ok(value) = axum::http::HeaderValue::from_bytes(value.as_bytes()) {
                axum_resp
                    .headers_mut()
                    .insert(axum::http::HeaderName::from_bytes(name.as_str().as_bytes()).unwrap(), value);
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

fn responses_request_to_chat(state: &Arc<AppState>, payload: Value) -> Result<Value, String> {
    let mut obj = payload
        .as_object()
        .cloned()
        .ok_or_else(|| "responses request body must be a JSON object".to_string())?;

    let model = state.current_model();
    if let Some(mo) = obj.get_mut("model") {
        *mo = Value::String(model.clone());
    }

    let mut messages: Vec<Value> = Vec::new();

    if let Some(instructions) = obj.remove("instructions") {
        if instructions.is_string() && !instructions.as_str().unwrap_or("").is_empty() {
            messages.push(serde_json::json!({
                "role": "system",
                "content": instructions
            }));
        }
    }

    if let Some(input) = obj.remove("input") {
        let text_content = match &input {
            Value::String(s) => {
                if !s.is_empty() {
                    Some(s.clone())
                } else {
                    None
                }
            }
            Value::Array(blocks) => {
                let mut texts: Vec<String> = Vec::new();
                for block in blocks {
                    if let Some(btype) = block.get("type").and_then(|t| t.as_str()) {
                        if btype == "text" {
                            if let Some(text) = block.get("text").and_then(|t| t.as_str()) {
                                if !text.is_empty() {
                                    texts.push(text.to_string());
                                }
                            }
                        } else {
                            state.log(LogEntry {
                                timestamp: now_ts(),
                                path: "/v1/responses".to_string(),
                                status: 0,
                                error: Some(format!("skipped non-text input block of type '{}'", btype)),
                            });
                        }
                    }
                }
                if texts.is_empty() {
                    None
                } else {
                    Some(texts.join("\n"))
                }
            }
            _ => None,
        };

        if let Some(text) = text_content {
            messages.push(serde_json::json!({
                "role": "user",
                "content": text
            }));
        }
    }

    let mut chat_req = serde_json::json!({
        "model": model,
        "messages": messages,
    });

    for key in ["temperature", "top_p", "max_output_tokens", "stream", "presence_penalty", "frequency_penalty"] {
        if let Some(val) = obj.remove(key) {
            let key_out = if key == "max_output_tokens" { "max_tokens" } else { key };
            chat_req.as_object_mut().unwrap().insert(key_out.to_string(), val);
        }
    }

    Ok(chat_req)
}

fn chat_response_to_responses(chat_resp: Value) -> Value {
    let id = chat_resp
        .get("id")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let created = chat_resp
        .get("created")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let model = chat_resp
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let content = chat_resp
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .unwrap_or("")
        .to_string();

    let usage = chat_resp.get("usage").cloned().unwrap_or(Value::Null);

    serde_json::json!({
        "id": format!("resp_{}", id),
        "object": "response",
        "created": created,
        "model": model,
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": content
                    }
                ]
            }
        ],
        "usage": usage
    })
}

fn now_ts() -> String {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs().to_string())
        .unwrap_or_default()
}

const PATH_RESPONSES: &str = "/v1/responses";
const PATH_CHAT: &str = "/v1/chat/completions";

async fn take_body(req: &mut Request) -> Result<Bytes, StatusCode> {
    let body = std::mem::replace(req.body_mut(), Body::empty());
    axum::body::to_bytes(body, usize::MAX)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

async fn handle_responses(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    mut request: Request,
) -> Result<Response, StatusCode> {
    let path = PATH_RESPONSES.to_string();
    state.log(LogEntry {
        timestamp: now_ts(),
        path: path.clone(),
        status: 0,
        error: None,
    });

    let body = take_body(&mut request).await?;

    let mut payload: Value =
        serde_json::from_slice(&body).map_err(|_| StatusCode::BAD_REQUEST)?;

    if let Some(obj) = payload.as_object_mut() {
        obj.insert("model".to_string(), Value::String(state.current_model()));
    }

    let chat_req = responses_request_to_chat(&state, payload).map_err(|_| StatusCode::BAD_REQUEST)?;
    let chat_body =
        serde_json::to_vec(&chat_req).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let proxy = UpstreamProxy::default();
    let mut upstream = proxy
        .request_buffered(&state, &Method::POST, "/chat/completions", &headers, Bytes::from(chat_body))
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;

    let upstream_bytes = {
        let b = std::mem::replace(upstream.body_mut(), Body::empty());
        axum::body::to_bytes(b, usize::MAX)
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
    };
    let status = upstream.status();

    let chat_resp: Value =
        serde_json::from_slice(&upstream_bytes).map_err(|_| StatusCode::BAD_GATEWAY)?;
    let responses_resp = chat_response_to_responses(chat_resp);
    let responses_body =
        serde_json::to_vec(&responses_resp).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let mut axum_resp = Response::new(Body::from(responses_body));
    *axum_resp.status_mut() = status;

    state.log(LogEntry {
        timestamp: now_ts(),
        path,
        status: status.as_u16(),
        error: None,
    });
    Ok(axum_resp)
}

async fn handle_chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    mut request: Request,
) -> Result<Response, StatusCode> {
    let path = PATH_CHAT.to_string();
    state.log(LogEntry {
        timestamp: now_ts(),
        path: path.clone(),
        status: 0,
        error: None,
    });

    let body = take_body(&mut request).await?;

    let mut payload: Value =
        serde_json::from_slice(&body).map_err(|_| StatusCode::BAD_REQUEST)?;
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("model".to_string(), Value::String(state.current_model()));
    }
    let chat_body =
        serde_json::to_vec(&payload).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let proxy = UpstreamProxy::default();
    let upstream = proxy
        .request_streaming(&state, &Method::POST, "/chat/completions", &headers, Bytes::from(chat_body))
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;

    let status = upstream.status();
    state.log(LogEntry {
        timestamp: now_ts(),
        path,
        status: status.as_u16(),
        error: None,
    });
    Ok(upstream)
}

async fn handle_404() -> StatusCode {
    StatusCode::NOT_FOUND
}

fn app(state: Arc<AppState>) -> Router {
    Router::new()
        .route(PATH_RESPONSES, post(handle_responses))
        .route(PATH_CHAT, post(handle_chat_completions))
        .fallback(handle_404)
        .with_state(state)
}

#[tokio::main]
async fn main() {
    let nvidia_api_key = std::env::var("NVIDIA_API_KEY").ok();
    let default_model = std::env::var("MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string());

    if nvidia_api_key.is_none() {
        eprintln!("ERROR: NVIDIA_API_KEY environment variable is not set.");
        eprintln!("Set it and try again, e.g.:");
        eprintln!("  $env:NVIDIA_API_KEY = \"nvapi-your-key\"");
        eprintln!("  cargo run --release");
        std::process::exit(1);
    }

    let state = Arc::new(AppState::new(nvidia_api_key, &default_model));

    let addr: SocketAddr = "127.0.0.1:5800".parse().expect("valid socket address");

    let listener = match TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("ERROR: failed to bind to http://{}: {}", addr, e);
            std::process::exit(1);
        }
    };

    let axum_app = app(state.clone());

    let (shutdown_tx, mut shutdown_rx) = broadcast::channel(1);
    let notify = Arc::new(Notify::new());
    let notify_clone = notify.clone();

    tokio::spawn(async move {
        let _ = shutdown_rx.recv().await;
        notify_clone.notify_waiters();
    });

    println!("GPT-NVIDIA Gateway listening on http://{}", addr);
    println!("  Default model: {}", default_model);
    println!("  NVIDIA_API_KEY: configured");
    println!("  Press Ctrl+C to stop");

    let serve_future = axum::serve(
        listener,
        axum_app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        notify.notified().await;
    });

    // Handle Ctrl+C
    let shutdown_tx_clone = shutdown_tx.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            println!("\nShutting down...");
            let _ = shutdown_tx_clone.send(());
        }
    });

    if let Err(e) = serve_future.await {
        eprintln!("server error: {}", e);
    }
}
