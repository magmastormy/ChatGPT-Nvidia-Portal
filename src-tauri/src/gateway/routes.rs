use axum::{
    body::{Body, Bytes},
    extract::{Request, State},
    http::{HeaderMap, Method, StatusCode},
    response::Response,
    routing::{get, post},
    Json, Router,
};
use serde::Serialize;
use serde_json::Value;
use std::sync::Arc;
use std::time::Instant;

use futures_util::StreamExt;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use crate::gateway::events::LogEntry;
use crate::gateway::convert::{
    chat_response_to_responses, responses_request_to_chat, ToolTranslation,
};
use crate::gateway::proxy::UpstreamProxy;
use crate::gateway::state::GatewayState;

const PATH_RESPONSES: &str = "/v1/responses";
const PATH_CHAT: &str = "/v1/chat/completions";
const PATH_ADMIN_STATUS: &str = "/_gateway/status";
const PATH_ADMIN_LOGS: &str = "/_gateway/logs";
const PATH_ADMIN_MODEL: &str = "/_gateway/model";

#[derive(Serialize)]
struct StatusResponse {
    running: bool,
    model: String,
    api_key_configured: bool,
}

async fn take_body(req: &mut Request) -> Result<Bytes, StatusCode> {
    let body = std::mem::replace(req.body_mut(), Body::empty());
    axum::body::to_bytes(body, usize::MAX)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

/// Inject `chat_template_kwargs.enable_thinking=false` when fast mode is on
/// and the client didn't specify template kwargs. Reasoning models otherwise
/// burn the whole token budget (and the client's timeout) on chain-of-thought.
fn inject_fast_mode(state: &Arc<GatewayState>, payload: &mut Value) {
    if state.fast_mode() && payload.get("chat_template_kwargs").is_none() {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert(
                "chat_template_kwargs".to_string(),
                serde_json::json!({ "enable_thinking": false }),
            );
        }
    }
}

/// Debug capture: when GPT_NVIDIA_DEBUG is set, request/response payloads are
/// written to %TEMP%\gpt-nvidia-debug\ for inspecting real client traffic.
fn debug_dir() -> Option<std::path::PathBuf> {
    if std::env::var("GPT_NVIDIA_DEBUG").is_err() {
        return None;
    }
    let d = std::env::temp_dir().join("gpt-nvidia-debug");
    let _ = std::fs::create_dir_all(&d);
    Some(d)
}

fn debug_dump(dir: &std::path::Path, name: &str, contents: &[u8]) {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let _ = std::fs::write(dir.join(format!("{}-{}.json", name, secs)), contents);
}

fn elapsed_ms(start: Instant) -> u64 {
    start.elapsed().as_millis() as u64
}

async fn handle_responses(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    mut request: Request,
) -> Result<Response, StatusCode> {
    let path = PATH_RESPONSES.to_string();
    let start = Instant::now();
    state.log(LogEntry::request(path.clone()));

    let body = take_body(&mut request).await?;
    if let Some(d) = debug_dir() {
        debug_dump(&d, "client-req", &body);
    }

    let mut payload: Value =
        serde_json::from_slice(&body).map_err(|_| StatusCode::BAD_REQUEST)?;
    let wants_stream = payload
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    if let Some(obj) = payload.as_object_mut() {
        obj.insert("model".to_string(), Value::String(state.current_model()));
    }
    inject_fast_mode(&state, &mut payload);

    let (chat_req, tool_tr) = responses_request_to_chat(&state, payload).map_err(|e| {
        state.log_complete(
            LogEntry::upstream_error(path.clone(), e)
                .with_meta(elapsed_ms(start), &state.current_model()),
        );
        StatusCode::BAD_REQUEST
    })?;

    if let Some(d) = debug_dir() {
        if let Ok(b) = serde_json::to_vec(&chat_req) {
            debug_dump(&d, "upstream-req", &b);
        }
    }

    // Streaming clients get true incremental SSE: upstream chat chunks are
    // translated into Responses API events as they arrive, so the client sees
    // output immediately instead of waiting for the full completion.
    if wants_stream {
        let mut chat_req = chat_req;
        if let Some(obj) = chat_req.as_object_mut() {
            obj.insert("stream".to_string(), Value::Bool(true));
        }
        let chat_body =
            serde_json::to_vec(&chat_req).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

        let proxy = UpstreamProxy::shared();
        let upstream = proxy
            .request_streaming(
                &state,
                &Method::POST,
                "/chat/completions",
                &headers,
                Bytes::from(chat_body),
            )
            .await
            .map_err(|e| {
                state.log_complete(
                    LogEntry::upstream_error(path.clone(), e.to_string())
                        .with_meta(elapsed_ms(start), &state.current_model()),
                );
                StatusCode::BAD_GATEWAY
            })?;

        let status = upstream.status();
        if !status.is_success() {
            // Forward upstream errors unchanged.
            let bytes = axum::body::to_bytes(upstream.into_body(), usize::MAX)
                .await
                .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
            let mut axum_resp = Response::new(Body::from(bytes));
            *axum_resp.status_mut() = status;
            state.log_complete(
                LogEntry::response(path, status.as_u16())
                    .with_meta(elapsed_ms(start), &state.current_model()),
            );
            return Ok(axum_resp);
        }

        return Ok(stream_translated_response(
            upstream,
            state.clone(),
            path,
            start,
            tool_tr,
        ));
    }

    let chat_body =
        serde_json::to_vec(&chat_req).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let proxy = UpstreamProxy::shared();
    let mut upstream = proxy
        .request_buffered(
            &state,
            &Method::POST,
            "/chat/completions",
            &headers,
            Bytes::from(chat_body),
        )
        .await
        .map_err(|e| {
            state.log_complete(
                LogEntry::upstream_error(path.clone(), e.to_string())
                    .with_meta(elapsed_ms(start), &state.current_model()),
            );
            StatusCode::BAD_GATEWAY
        })?;

    let upstream_bytes = {
        let b = std::mem::replace(upstream.body_mut(), Body::empty());
        axum::body::to_bytes(b, usize::MAX)
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
    };
    let status = upstream.status();

    // Forward upstream errors (4xx/5xx) unchanged so the client sees the real
    // reason instead of a translated empty response.
    if !status.is_success() {
        let mut axum_resp = Response::new(Body::from(upstream_bytes));
        *axum_resp.status_mut() = status;
        state.log_complete(
            LogEntry::response(path, status.as_u16())
                .with_meta(elapsed_ms(start), &state.current_model()),
        );
        return Ok(axum_resp);
    }

    let chat_resp: Value =
        serde_json::from_slice(&upstream_bytes).map_err(|e| {
            state.log_complete(
                LogEntry::upstream_error(
                    path.clone(),
                    format!("unparseable upstream response: {}", e),
                )
                .with_meta(elapsed_ms(start), &state.current_model()),
            );
            StatusCode::BAD_GATEWAY
        })?;
    let mut responses_resp = chat_response_to_responses(chat_resp, &tool_tr);
    responses_resp
        .as_object_mut()
        .map(|o| o.insert("status".to_string(), Value::String("completed".to_string())));

    let responses_body =
        serde_json::to_vec(&responses_resp).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let mut axum_resp = Response::new(Body::from(responses_body));
    *axum_resp.status_mut() = status;

    state.log_complete(
        LogEntry::response(path, status.as_u16())
            .with_meta(elapsed_ms(start), &state.current_model()),
    );
    Ok(axum_resp)
}

/// Wrap an upstream streaming chat/completions response and translate its SSE
/// chunks into OpenAI Responses API events in real time.
fn stream_translated_response(
    upstream: Response<Body>,
    state: Arc<GatewayState>,
    path: String,
    start: Instant,
    tool_tr: ToolTranslation,
) -> Response {
    let status = upstream.status();
    let upstream_stream = upstream.into_body().into_data_stream();
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);

    tokio::spawn(async move {
        let mut translator = StreamTranslator::new(state.clone(), path, start, tool_tr);
        let mut pending = String::new();
        let mut stream = upstream_stream;
        let mut dbg_file = debug_dir().and_then(|d| {
            let secs = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|t| t.as_secs())
                .unwrap_or(0);
            std::fs::File::create(d.join(format!("upstream-sse-{}.log", secs))).ok()
        });
        use std::io::Write as _;

        while let Some(item) = stream.next().await {
            match item {
                Ok(bytes) => {
                    pending.push_str(&String::from_utf8_lossy(&bytes));
                    while let Some(nl) = pending.find('\n') {
                        let line = pending[..nl].trim_end_matches('\r').to_string();
                        pending.drain(..=nl);
                        if let Some(f) = dbg_file.as_mut() {
                            let _ = writeln!(f, "{}", line);
                        }
                        if translator.handle_line(&line, &tx).await.is_err() {
                            // Client went away mid-stream: close out the log
                            // entry instead of leaving it pending forever.
                            translator.state.log_complete(
                                LogEntry::upstream_error(
                                    translator.path.clone(),
                                    "client disconnected".to_string(),
                                )
                                .with_meta(
                                    elapsed_ms(translator.start),
                                    &translator.state.current_model(),
                                ),
                            );
                            return;
                        }
                    }
                }
                Err(e) => {
                    translator
                        .fail(&tx, &format!("upstream stream error: {}", e))
                        .await;
                    return;
                }
            }
        }
        if !pending.trim().is_empty() {
            let line = pending.trim_end_matches('\r').to_string();
            if let Some(f) = dbg_file.as_mut() {
                let _ = writeln!(f, "{}", line);
            }
            if translator.handle_line(&line, &tx).await.is_err() {
                translator.state.log_complete(
                    LogEntry::upstream_error(
                        translator.path.clone(),
                        "client disconnected".to_string(),
                    )
                    .with_meta(
                        elapsed_ms(translator.start),
                        &translator.state.current_model(),
                    ),
                );
                return;
            }
        }
        translator.finish(&tx).await;
    });

    let mut resp = Response::new(Body::from_stream(ReceiverStream::new(rx)));
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        axum::http::HeaderValue::from_static("text/event-stream"),
    );
    resp.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        axum::http::HeaderValue::from_static("no-cache"),
    );
    resp
}

/// Translates `chat.completion.chunk` SSE lines into Responses API events.
struct StreamTranslator {
    state: Arc<GatewayState>,
    path: String,
    start: Instant,
    resp_id: String,
    item_id: String,
    reasoning_item_id: String,
    created: u64,
    model: String,
    usage: Value,
    reasoning_text: String,
    full_text: String,
    preamble_sent: bool,
    reasoning_opened: bool,
    reasoning_closed: bool,
    reasoning_output_index: u64,
    message_opened: bool,
    message_closed: bool,
    message_output_index: u64,
    next_output_index: u64,
    finished: bool,
    closed: bool,
    tool_calls: Vec<ToolCallAcc>,
    tool_tr: ToolTranslation,
}

/// Accumulates a streamed chat tool_call (fragments arrive split across chunks).
struct ToolCallAcc {
    index: u64,
    id: String,
    name: String,
    arguments: String,
}

impl StreamTranslator {
    fn new(
        state: Arc<GatewayState>,
        path: String,
        start: Instant,
        tool_tr: ToolTranslation,
    ) -> Self {
        Self {
            state,
            path,
            start,
            resp_id: String::new(),
            item_id: String::new(),
            reasoning_item_id: String::new(),
            created: 0,
            model: String::new(),
            usage: Value::Null,
            reasoning_text: String::new(),
            full_text: String::new(),
            preamble_sent: false,
            reasoning_opened: false,
            reasoning_closed: false,
            reasoning_output_index: 0,
            message_opened: false,
            message_closed: false,
            message_output_index: 0,
            next_output_index: 0,
            finished: false,
            closed: false,
            tool_calls: Vec::new(),
            tool_tr,
        }
    }

    fn ensure_ids(&mut self, chunk: &Value) {
        if self.resp_id.is_empty() {
            let chat_id = chunk.get("id").and_then(|v| v.as_str()).unwrap_or("stream");
            self.resp_id = format!("resp_{}", chat_id);
            self.item_id = format!("msg_{}", self.resp_id);
            self.reasoning_item_id = format!("rs_{}", self.resp_id);
        }
        if self.created == 0 {
            self.created = chunk.get("created").and_then(|v| v.as_u64()).unwrap_or(0);
        }
        if self.model.is_empty() {
            self.model = chunk
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
        }
        if let Some(u) = chunk.get("usage") {
            if !u.is_null() {
                self.usage = u.clone();
            }
        }
    }

    fn response_obj(&self, status: &str, output: Vec<Value>) -> Value {
        serde_json::json!({
            "id": self.resp_id,
            "object": "response",
            "created_at": self.created,
            "model": self.model,
            "status": status,
            "output": output,
            "usage": self.usage,
        })
    }

    async fn emit(
        tx: &mpsc::Sender<Result<Bytes, std::io::Error>>,
        event: &str,
        data: Value,
    ) -> Result<(), ()> {
        let block = format!("event: {}\ndata: {}\n\n", event, data);
        tx.send(Ok(Bytes::from(block))).await.map_err(|_| ())
    }

    async fn emit_preamble(
        &mut self,
        tx: &mpsc::Sender<Result<Bytes, std::io::Error>>,
    ) -> Result<(), ()> {
        if self.preamble_sent {
            return Ok(());
        }
        self.preamble_sent = true;
        let resp = self.response_obj("in_progress", Vec::new());
        Self::emit(tx, "response.created", serde_json::json!({
            "type": "response.created", "response": resp,
        })).await?;
        Self::emit(tx, "response.in_progress", serde_json::json!({
            "type": "response.in_progress", "response": resp,
        })).await
    }

    async fn open_reasoning(
        &mut self,
        tx: &mpsc::Sender<Result<Bytes, std::io::Error>>,
    ) -> Result<(), ()> {
        if self.reasoning_opened {
            return Ok(());
        }
        self.reasoning_opened = true;
        self.reasoning_output_index = self.next_output_index;
        self.next_output_index += 1;
        Self::emit(tx, "response.output_item.added", serde_json::json!({
            "type": "response.output_item.added",
            "output_index": self.reasoning_output_index,
            "item": {
                "id": self.reasoning_item_id,
                "type": "reasoning",
                "status": "in_progress",
                "summary": [],
            },
        })).await?;
        Self::emit(tx, "response.reasoning_summary_part.added", serde_json::json!({
            "type": "response.reasoning_summary_part.added",
            "item_id": self.reasoning_item_id,
            "output_index": self.reasoning_output_index,
            "summary_index": 0,
            "part": {"type": "summary_text", "text": ""},
        })).await
    }

    async fn close_reasoning(
        &mut self,
        tx: &mpsc::Sender<Result<Bytes, std::io::Error>>,
    ) -> Option<Value> {
        if !self.reasoning_opened || self.reasoning_closed {
            return None;
        }
        self.reasoning_closed = true;
        let _ = Self::emit(tx, "response.reasoning_summary_text.done", serde_json::json!({
            "type": "response.reasoning_summary_text.done",
            "item_id": self.reasoning_item_id,
            "output_index": self.reasoning_output_index,
            "summary_index": 0,
            "text": self.reasoning_text,
        })).await;
        let _ = Self::emit(tx, "response.reasoning_summary_part.done", serde_json::json!({
            "type": "response.reasoning_summary_part.done",
            "item_id": self.reasoning_item_id,
            "output_index": self.reasoning_output_index,
            "summary_index": 0,
            "part": {
                "type": "summary_text",
                "text": self.reasoning_text,
            },
        })).await;
        let item = serde_json::json!({
            "id": self.reasoning_item_id,
            "type": "reasoning",
            "status": "completed",
            "summary": [{
                "type": "summary_text",
                "text": self.reasoning_text,
            }],
        });
        let _ = Self::emit(tx, "response.output_item.done", serde_json::json!({
            "type": "response.output_item.done",
            "output_index": self.reasoning_output_index,
            "item": item,
        })).await;
        Some(item)
    }

    async fn open_message(
        &mut self,
        tx: &mpsc::Sender<Result<Bytes, std::io::Error>>,
    ) -> Result<(), ()> {
        if self.message_opened {
            return Ok(());
        }
        self.message_opened = true;
        self.message_output_index = self.next_output_index;
        self.next_output_index += 1;
        Self::emit(tx, "response.output_item.added", serde_json::json!({
            "type": "response.output_item.added",
            "output_index": self.message_output_index,
            "item": {
                "id": self.item_id,
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [],
            },
        })).await?;
        Self::emit(tx, "response.content_part.added", serde_json::json!({
            "type": "response.content_part.added",
            "item_id": self.item_id,
            "output_index": self.message_output_index,
            "content_index": 0,
            "part": {"type": "output_text", "text": "", "annotations": []},
        })).await
    }

    async fn close_message(
        &mut self,
        tx: &mpsc::Sender<Result<Bytes, std::io::Error>>,
    ) -> Option<Value> {
        if !self.message_opened || self.message_closed {
            return None;
        }
        self.message_closed = true;
        let _ = Self::emit(tx, "response.output_text.done", serde_json::json!({
            "type": "response.output_text.done",
            "item_id": self.item_id,
            "output_index": self.message_output_index,
            "content_index": 0,
            "text": self.full_text,
        })).await;
        let _ = Self::emit(tx, "response.content_part.done", serde_json::json!({
            "type": "response.content_part.done",
            "item_id": self.item_id,
            "output_index": self.message_output_index,
            "content_index": 0,
            "part": {
                "type": "output_text",
                "text": self.full_text,
                "annotations": [],
            },
        })).await;
        let item = serde_json::json!({
            "id": self.item_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": self.full_text,
                "annotations": [],
            }],
        });
        let _ = Self::emit(tx, "response.output_item.done", serde_json::json!({
            "type": "response.output_item.done",
            "output_index": self.message_output_index,
            "item": item,
        })).await;
        Some(item)
    }

    /// Handle one raw SSE line from upstream. Returns Err when the client is gone.
    async fn handle_line(
        &mut self,
        line: &str,
        tx: &mpsc::Sender<Result<Bytes, std::io::Error>>,
    ) -> Result<(), ()> {
        let payload = match line.strip_prefix("data:") {
            Some(p) => p.trim(),
            None => return Ok(()), // comments, event: lines, blanks
        };
        if payload == "[DONE]" {
            self.finished = true;
            self.finish(tx).await;
            return Ok(());
        }
        let chunk: Value = match serde_json::from_str(payload) {
            Ok(v) => v,
            Err(_) => return Ok(()),
        };

        self.ensure_ids(&chunk);
        self.emit_preamble(tx).await?;

        if let Some(choice) = chunk
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
        {
            if let Some(delta) = choice.get("delta") {
                if let Some(reasoning) = delta
                    .get("reasoning_content")
                    .or_else(|| delta.get("reasoning"))
                    .and_then(|v| v.as_str())
                {
                    if !reasoning.is_empty() && !self.message_opened {
                        self.open_reasoning(tx).await?;
                        self.reasoning_text.push_str(reasoning);
                        Self::emit(tx, "response.reasoning_summary_text.delta", serde_json::json!({
                            "type": "response.reasoning_summary_text.delta",
                            "item_id": self.reasoning_item_id,
                            "output_index": self.reasoning_output_index,
                            "summary_index": 0,
                            "delta": reasoning,
                        })).await?;
                    }
                }
                if let Some(text) = delta.get("content").and_then(|v| v.as_str()) {
                    if !text.is_empty() {
                        let _ = self.close_reasoning(tx).await;
                        self.open_message(tx).await?;
                        self.full_text.push_str(text);
                        Self::emit(tx, "response.output_text.delta", serde_json::json!({
                            "type": "response.output_text.delta",
                            "item_id": self.item_id,
                            "output_index": self.message_output_index,
                            "content_index": 0,
                            "delta": text,
                        })).await?;
                    }
                }
                // Streamed tool calls arrive as fragments keyed by `index`.
                if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                    for tc in tcs {
                        let index = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0);
                        let acc = match self.tool_calls.iter_mut().find(|a| a.index == index) {
                            Some(a) => a,
                            None => {
                                self.tool_calls.push(ToolCallAcc {
                                    index,
                                    id: String::new(),
                                    name: String::new(),
                                    arguments: String::new(),
                                });
                                self.tool_calls.last_mut().unwrap()
                            }
                        };
                        if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                            if !id.is_empty() {
                                acc.id = id.to_string();
                            }
                        }
                        if let Some(name) = tc.pointer("/function/name").and_then(|v| v.as_str()) {
                            acc.name.push_str(name);
                        }
                        if let Some(args) = tc.pointer("/function/arguments").and_then(|v| v.as_str()) {
                            acc.arguments.push_str(args);
                        }
                    }
                }
            }
            if choice
                .get("finish_reason")
                .map(|v| !v.is_null())
                .unwrap_or(false)
            {
                self.finished = true;
            }
        }
        Ok(())
    }

    async fn fail(&mut self, tx: &mpsc::Sender<Result<Bytes, std::io::Error>>, err: &str) {
        if self.closed {
            return;
        }
        self.closed = true;
        if self.preamble_sent {
            let mut failed = self.response_obj("failed", Vec::new());
            if let Some(obj) = failed.as_object_mut() {
                obj.insert(
                    "error".to_string(),
                    serde_json::json!({ "code": "upstream_error", "message": err }),
                );
            }
            let _ = Self::emit(tx, "response.failed", serde_json::json!({
                "type": "response.failed",
                "response": failed,
            })).await;
        }
        self.state.log_complete(
            LogEntry::upstream_error(self.path.clone(), err.to_string())
                .with_meta(elapsed_ms(self.start), &self.state.current_model()),
        );
    }

    /// Emit the closing event sequence and log the completed request.
    /// Idempotent: safe to call on [DONE] and again at stream end.
    async fn finish(&mut self, tx: &mpsc::Sender<Result<Bytes, std::io::Error>>) {
        if self.closed {
            return;
        }
        self.closed = true;
        if !self.preamble_sent {
            // Nothing arrived at all: emit a minimal complete response.
            self.resp_id = "resp_empty".to_string();
            self.item_id = "msg_resp_empty".to_string();
            self.reasoning_item_id = "rs_resp_empty".to_string();
            let _ = self.emit_preamble(tx).await;
        }

        let mut output: Vec<Value> = Vec::new();
        if self.reasoning_opened && !self.reasoning_closed {
            if let Some(item) = self.close_reasoning(tx).await {
                output.push(item);
            }
        } else if self.reasoning_opened {
            output.push(serde_json::json!({
                "id": self.reasoning_item_id,
                "type": "reasoning",
                "status": "completed",
                "summary": [{
                    "type": "summary_text",
                    "text": self.reasoning_text,
                }],
            }));
        }

        if let Some(item) = self.close_message(tx).await {
            output.push(item);
        }

        // Emit accumulated tool calls as output items. Custom (freeform) tools
        // become custom_tool_call items with the raw input unwrapped from the
        // {"input": "..."} arguments envelope.
        let mut tool_calls = std::mem::take(&mut self.tool_calls);
        tool_calls.sort_by_key(|a| a.index);
        for acc in tool_calls.iter() {
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            let call_id = if acc.id.is_empty() {
                format!("call_{}", acc.index)
            } else {
                acc.id.clone()
            };
            let is_custom = self.tool_tr.custom.iter().any(|n| n == &acc.name);
            // Restore namespace + bare name for namespaced tools.
            let (out_name, out_ns) = match self
                .tool_tr
                .namespaced
                .iter()
                .find(|(w, _, _)| w == &acc.name)
            {
                Some((_, ns, bare)) => (bare.clone(), Some(ns.clone())),
                None => (acc.name.clone(), None),
            };
            let item_id = if is_custom {
                format!("ctc_{}", call_id)
            } else {
                format!("fc_{}", call_id)
            };
            let raw_input = if is_custom {
                serde_json::from_str::<Value>(&acc.arguments)
                    .ok()
                    .and_then(|v| {
                        v.get("input")
                            .and_then(|i| i.as_str())
                            .map(|s| s.to_string())
                    })
                    .unwrap_or_else(|| acc.arguments.clone())
            } else {
                String::new()
            };

            let item_json = |status: &str| {
                let mut item = if is_custom {
                    serde_json::json!({
                        "id": item_id,
                        "type": "custom_tool_call",
                        "status": status,
                        "call_id": call_id,
                        "name": out_name,
                        "input": if status == "completed" { raw_input.clone() } else { String::new() },
                    })
                } else {
                    serde_json::json!({
                        "id": item_id,
                        "type": "function_call",
                        "status": status,
                        "call_id": call_id,
                        "name": out_name,
                        "arguments": if status == "completed" { acc.arguments.clone() } else { String::new() },
                    })
                };
                if let Some(ns) = &out_ns {
                    item.as_object_mut().unwrap().insert(
                        "namespace".to_string(),
                        Value::String(ns.clone()),
                    );
                }
                item
            };

            let _ = Self::emit(tx, "response.output_item.added", serde_json::json!({
                "type": "response.output_item.added",
                "output_index": output_index,
                "item": item_json("in_progress"),
            })).await;

            if is_custom {
                if !raw_input.is_empty() {
                    let _ = Self::emit(tx, "response.custom_tool_call_input.delta", serde_json::json!({
                        "type": "response.custom_tool_call_input.delta",
                        "item_id": item_id,
                        "output_index": output_index,
                        "delta": raw_input,
                    })).await;
                }
                let _ = Self::emit(tx, "response.custom_tool_call_input.done", serde_json::json!({
                    "type": "response.custom_tool_call_input.done",
                    "item_id": item_id,
                    "output_index": output_index,
                    "input": raw_input,
                })).await;
            } else {
                if !acc.arguments.is_empty() {
                    let _ = Self::emit(tx, "response.function_call_arguments.delta", serde_json::json!({
                        "type": "response.function_call_arguments.delta",
                        "item_id": item_id,
                        "output_index": output_index,
                        "delta": acc.arguments,
                    })).await;
                }
                let _ = Self::emit(tx, "response.function_call_arguments.done", serde_json::json!({
                    "type": "response.function_call_arguments.done",
                    "item_id": item_id,
                    "output_index": output_index,
                    "arguments": acc.arguments,
                })).await;
            }

            let completed_item = item_json("completed");
            let _ = Self::emit(tx, "response.output_item.done", serde_json::json!({
                "type": "response.output_item.done",
                "output_index": output_index,
                "item": completed_item,
            })).await;

            output.push(completed_item);
        }

        if output.is_empty() {
            let _ = self.open_message(tx).await;
            if let Some(item) = self.close_message(tx).await {
                output.push(item);
            }
        }

        let completed = self.response_obj("completed", output);
        let _ = Self::emit(tx, "response.completed", serde_json::json!({
            "type": "response.completed", "response": completed,
        })).await;

        self.state.log_complete(
            LogEntry::response(self.path.clone(), 200)
                .with_meta(elapsed_ms(self.start), &self.state.current_model()),
        );
    }
}

async fn handle_chat_completions(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    mut request: Request,
) -> Result<Response, StatusCode> {
    let path = PATH_CHAT.to_string();
    let start = Instant::now();
    state.log(LogEntry::request(path.clone()));

    let body = take_body(&mut request).await?;

    let mut payload: Value =
        serde_json::from_slice(&body).map_err(|_| StatusCode::BAD_REQUEST)?;
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("model".to_string(), Value::String(state.current_model()));
    }
    inject_fast_mode(&state, &mut payload);
    let chat_body =
        serde_json::to_vec(&payload).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let proxy = UpstreamProxy::shared();
    let upstream = proxy
        .request_streaming(
            &state,
            &Method::POST,
            "/chat/completions",
            &headers,
            Bytes::from(chat_body),
        )
        .await
        .map_err(|e| {
            state.log_complete(
                LogEntry::upstream_error(path.clone(), e.to_string())
                    .with_meta(elapsed_ms(start), &state.current_model()),
            );
            StatusCode::BAD_GATEWAY
        })?;

    let status = upstream.status();
    state.log_complete(
        LogEntry::response(path, status.as_u16())
            .with_meta(elapsed_ms(start), &state.current_model()),
    );
    Ok(upstream)
}

async fn handle_status(State(state): State<Arc<GatewayState>>) -> Json<StatusResponse> {
    Json(StatusResponse {
        running: state.is_running(),
        model: state.current_model(),
        api_key_configured: state.api_key_configured(),
    })
}

async fn handle_logs(State(state): State<Arc<GatewayState>>) -> Json<Vec<LogEntry>> {
    Json(state.recent_logs())
}

async fn handle_set_model(
    State(state): State<Arc<GatewayState>>,
    Json(payload): Json<Value>,
) -> Result<Json<StatusResponse>, StatusCode> {
    let model = payload
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if model.is_empty() {
        return Err(StatusCode::BAD_REQUEST);
    }
    state.set_model(model.to_string());
    Ok(Json(StatusResponse {
        running: state.is_running(),
        model: state.current_model(),
        api_key_configured: state.api_key_configured(),
    }))
}

async fn handle_404() -> StatusCode {
    StatusCode::NOT_FOUND
}

pub fn app(state: Arc<GatewayState>) -> Router {
    Router::new()
        .route(PATH_RESPONSES, post(handle_responses))
        .route(PATH_CHAT, post(handle_chat_completions))
        .route(PATH_ADMIN_STATUS, get(handle_status))
        .route(PATH_ADMIN_LOGS, get(handle_logs))
        .route(PATH_ADMIN_MODEL, post(handle_set_model))
        .fallback(handle_404)
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gateway::convert::DEFAULT_MODEL;

    fn parse_sse(chunks: Vec<Bytes>) -> Vec<(String, Value)> {
        let raw = chunks
            .into_iter()
            .map(|b| String::from_utf8_lossy(&b).to_string())
            .collect::<String>();
        let mut out = Vec::new();
        for block in raw.split("\n\n") {
            if block.trim().is_empty() {
                continue;
            }
            let mut event = String::new();
            let mut data = String::new();
            for line in block.lines() {
                if let Some(e) = line.strip_prefix("event: ") {
                    event = e.to_string();
                } else if let Some(d) = line.strip_prefix("data: ") {
                    data = d.to_string();
                }
            }
            if !event.is_empty() {
                out.push((event, serde_json::from_str(&data).unwrap()));
            }
        }
        out
    }

    #[tokio::test]
    async fn stream_tool_only_does_not_emit_empty_message() {
        let state = Arc::new(GatewayState::new(Some("nvapi-test".to_string()), DEFAULT_MODEL));
        let tool_tr = ToolTranslation {
            custom: vec!["exec".to_string()],
            namespaced: vec![],
        };
        let mut tr = StreamTranslator::new(state, "/v1/responses".to_string(), Instant::now(), tool_tr);
        let (tx, mut rx) = mpsc::channel(64);

        let lines = [
            r#"data: {"id":"chat1","created":100,"model":"m","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}"#,
            r#"data: {"id":"chat1","created":100,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"exec","arguments":"{\"input\":\"text("}}]},"finish_reason":null}]}"#,
            r#"data: {"id":"chat1","created":100,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1)\"}"}}]},"finish_reason":"tool_calls"}]}"#,
            "data: [DONE]",
        ];

        for l in lines {
            tr.handle_line(l, &tx).await.unwrap();
        }
        tr.finish(&tx).await;
        drop(tx);

        let mut chunks = Vec::new();
        while let Some(Ok(b)) = rx.recv().await {
            chunks.push(b);
        }
        let events = parse_sse(chunks);

        assert!(!events.iter().any(|(e, _)| e == "response.output_text.done"));
        let added = events
            .iter()
            .find(|(e, _)| e == "response.output_item.added")
            .unwrap();
        assert_eq!(added.1["output_index"], 0);
        assert_eq!(added.1["item"]["type"], "custom_tool_call");

        let completed = events
            .iter()
            .find(|(e, _)| e == "response.completed")
            .unwrap();
        let output = completed.1["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 1);
        assert_eq!(output[0]["type"], "custom_tool_call");
        assert_eq!(output[0]["name"], "exec");
        assert_eq!(output[0]["input"], "text(1)");
    }

    #[tokio::test]
    async fn stream_reasoning_then_text_then_tool_has_sequential_indices() {
        let state = Arc::new(GatewayState::new(Some("nvapi-test".to_string()), DEFAULT_MODEL));
        let tool_tr = ToolTranslation {
            custom: vec![],
            namespaced: vec![("collab__spawn".to_string(), "collab".to_string(), "spawn".to_string())],
        };
        let mut tr = StreamTranslator::new(state, "/v1/responses".to_string(), Instant::now(), tool_tr);
        let (tx, mut rx) = mpsc::channel(64);

        let lines = [
            r#"data: {"id":"chat2","created":200,"model":"m","choices":[{"index":0,"delta":{"reasoning_content":"think"},"finish_reason":null}]}"#,
            r#"data: {"id":"chat2","created":200,"model":"m","choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}"#,
            r#"data: {"id":"chat2","created":200,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c2","type":"function","function":{"name":"collab__spawn","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}"#,
            "data: [DONE]",
        ];

        for l in lines {
            tr.handle_line(l, &tx).await.unwrap();
        }
        tr.finish(&tx).await;
        drop(tx);

        let mut chunks = Vec::new();
        while let Some(Ok(b)) = rx.recv().await {
            chunks.push(b);
        }
        let events = parse_sse(chunks);

        let added_indices: Vec<(u64, String)> = events
            .iter()
            .filter(|(e, _)| e == "response.output_item.added")
            .map(|(_, v)| {
                (
                    v["output_index"].as_u64().unwrap(),
                    v["item"]["type"].as_str().unwrap().to_string(),
                )
            })
            .collect();
        assert_eq!(
            added_indices,
            vec![
                (0, "reasoning".to_string()),
                (1, "message".to_string()),
                (2, "function_call".to_string()),
            ]
        );

        let completed = events
            .iter()
            .find(|(e, _)| e == "response.completed")
            .unwrap();
        let output = completed.1["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 3);
        assert_eq!(output[2]["name"], "spawn");
        assert_eq!(output[2]["namespace"], "collab");
    }
}
