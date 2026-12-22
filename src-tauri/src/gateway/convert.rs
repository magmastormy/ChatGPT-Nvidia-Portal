use crate::gateway::state::GatewayState;
use serde_json::Value;
use std::sync::Arc;

/// How tool declarations from the Responses request map back onto Responses
/// output items. Chat completions has no namespaces or freeform tools, so both
/// are flattened on the way up and restored on the way down.
#[derive(Clone, Default)]
pub struct ToolTranslation {
    /// Wire names of tools declared as `custom` (freeform) type.
    pub custom: Vec<String>,
    /// (wire name, namespace, bare name) for tools inside a non-`functions`
    /// namespace — emitted back with `name` = bare and a `namespace` field.
    pub namespaced: Vec<(String, String, String)>,
}

/// Default model id used when none is configured.
pub const DEFAULT_MODEL: &str = "nvidia/nemotron-3.5-lightning-30b-a3b";

/// Convert an OpenAI Responses API request into an NVIDIA chat/completions request.
///
/// Returns the chat request plus tool-translation metadata needed to map tool
/// calls back into `function_call` / `custom_tool_call` output items.
///
/// Handles:
/// - string `input` → user message
/// - array `input` → message items (role + content parts), function_call /
///   function_call_output / custom_tool_call / custom_tool_call_output items,
///   bare text blocks, and plain strings; `additional_tools` items contribute
///   their tool declarations instead of messages; everything else is skipped
/// - `instructions` → system message
/// - `max_output_tokens` → `max_tokens`
/// - `temperature`, `top_p` → passed through
/// - `stream` → passed through (caller decides buffering)
/// - `model` → overridden by the live GUI model value
pub fn responses_request_to_chat(
    state: &Arc<GatewayState>,
    payload: Value,
) -> Result<(Value, ToolTranslation), String> {
    let mut obj = payload
        .as_object()
        .cloned()
        .ok_or_else(|| "responses request body must be a JSON object".to_string())?;

    let model = state.current_model();

    let mut messages: Vec<Value> = Vec::new();

    // instructions → system message
    if let Some(instructions) = obj.remove("instructions") {
        if instructions.is_string() && !instructions.as_str().unwrap_or("").is_empty() {
            messages.push(serde_json::json!({
                "role": "system",
                "content": instructions
            }));
        }
    }

    // input → user/assistant/system message(s); `additional_tools` items
    // (Codex "Lite mode") carry tool declarations instead of messages.
    let mut additional_tool_defs: Vec<Value> = Vec::new();
    if let Some(input) = obj.remove("input") {
        match &input {
            Value::String(s) => {
                if !s.is_empty() {
                    messages.push(serde_json::json!({
                        "role": "user",
                        "content": s
                    }));
                }
            }
            Value::Array(items) => {
                for item in items {
                    if item.get("type").and_then(|v| v.as_str()) == Some("additional_tools") {
                        if let Some(Value::Array(tools)) = item.get("tools") {
                            additional_tool_defs.extend(tools.iter().cloned());
                        }
                        continue;
                    }
                    if let Some(msg) = responses_item_to_message(item) {
                        messages.push(msg);
                    }
                }
            }
            _ => {}
        }
    }

    // Build normalized chat/completions messages:
    // - Leading system/developer messages are merged into one system message.
    // - Mid-conversation developer/system messages become user messages so
    //   strict Jinja templates (Nemotron/Llama/etc.) don't reject or misparse them.
    // - Consecutive tool-call items (function_call / custom_tool_call) are
    //   grouped into a single assistant message's `tool_calls` array.
    // - Consecutive user messages or consecutive text-only assistant messages
    //   are merged.
    let messages = normalize_messages(messages);

    // Build chat/completions request
    let mut chat_req = serde_json::json!({
        "model": model,
        "messages": messages,
    });

    // Pass through sampling parameters. "stream" is intentionally excluded:
    // this endpoint always buffers upstream so the response can be translated
    // back to the Responses schema; SSE is synthesized afterwards if needed.
    for key in [
        "temperature",
        "top_p",
        "max_output_tokens",
        "presence_penalty",
        "frequency_penalty",
        "seed",
        "top_k",
        "repetition_penalty",
        "min_p",
        "chat_template_kwargs",
        "response_format",
    ] {
        if let Some(val) = obj.remove(key) {
            // max_output_tokens → max_tokens
            let key_out = if key == "max_output_tokens" { "max_tokens" } else { key };
            chat_req.as_object_mut().unwrap().insert(key_out.to_string(), val);
        }
    }

    let parallel_tool_calls = obj.remove("parallel_tool_calls");

    // tools: Responses API flat shape → chat completions nested shape.
    // Sources: top-level `tools` plus `additional_tools` input items (which
    // Codex sends in "Lite mode"), including `namespace` groups that are
    // flattened to `<ns>__<name>` wire names. `custom` (freeform) tools are
    // wrapped as a function taking a single `input` string. Hosted tools
    // (web_search, etc.) have no chat equivalent and are skipped.
    let mut tool_defs: Vec<Value> = Vec::new();
    if let Some(tools) = obj.remove("tools") {
        if let Value::Array(list) = tools {
            tool_defs.extend(list);
        }
    }
    tool_defs.extend(additional_tool_defs);

    let (chat_tools, tool_translation) = build_chat_tools(&tool_defs);
    if !chat_tools.is_empty() {
        let req_obj = chat_req.as_object_mut().unwrap();
        req_obj.insert("tools".to_string(), Value::Array(chat_tools));
        if let Some(ptc) = parallel_tool_calls {
            req_obj.insert("parallel_tool_calls".to_string(), ptc);
        }
    }

    // tool_choice: "auto"/"none"/"required" pass through; a specific function
    // or custom selection maps to the nested chat shape (namespaced names are
    // flattened to the wire name the model sees).
    if let Some(tc) = obj.remove("tool_choice") {
        let mapped = match &tc {
            Value::String(s) if matches!(s.as_str(), "auto" | "none" | "required") => {
                Some(tc.clone())
            }
            Value::Object(o)
                if matches!(
                    o.get("type").and_then(|v| v.as_str()),
                    Some("function") | Some("custom")
                ) =>
            {
                o.get("name")
                    .and_then(|v| v.as_str())
                    .or_else(|| tc.pointer("/function/name").and_then(|v| v.as_str()))
                    .map(|name| {
                        let ns = o.get("namespace").and_then(|v| v.as_str());
                        let wire = wire_tool_name(ns, name);
                        serde_json::json!({
                            "type": "function",
                            "function": { "name": wire }
                        })
                    })
            }
            _ => None,
        };
        if let Some(m) = mapped {
            chat_req
                .as_object_mut()
                .unwrap()
                .insert("tool_choice".to_string(), m);
        }
    }

    Ok((chat_req, tool_translation))
}

/// The wire name a tool is exposed under upstream: namespaced tools (except
/// the default `functions` namespace) become `<ns>__<name>`; everything else
/// keeps its bare name.
fn wire_tool_name(namespace: Option<&str>, leaf: &str) -> String {
    match namespace {
        Some(ns) if !ns.is_empty() && ns != "functions" => {
            sanitize_tool_name(&format!("{}__{}", ns, leaf))
        }
        _ => sanitize_tool_name(leaf),
    }
}

/// Chat tool names allow [A-Za-z0-9_-]; anything else becomes `_`, and names
/// are capped at 64 chars (55 + "_" + 8-hex hash suffix) like OpenAI does.
fn sanitize_tool_name(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.len() <= 64 {
        return cleaned;
    }
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in name.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{}_{:08x}", &cleaned[..55], hash & 0xffff_ffff)
}

struct ExpandedTool {
    wire: String,
    chat: Value,
    custom: bool,
    namespace: Option<(String, String)>, // (namespace, bare name)
}

fn expand_tool_def(
    def: &Value,
    namespace: Option<&str>,
    ns_description: &str,
    out: &mut Vec<ExpandedTool>,
) {
    let def_type = def.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match def_type {
        "namespace" => {
            let ns_name = def.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let ns_desc = def.get("description").and_then(|v| v.as_str()).unwrap_or("");
            if let Some(Value::Array(subs)) = def.get("tools") {
                for sub in subs {
                    expand_tool_def(sub, Some(ns_name), ns_desc, out);
                }
            }
        }
        "function" | "custom" => {
            let leaf = match def.get("name").and_then(|v| v.as_str()) {
                Some(n) if !n.is_empty() => n,
                _ => return,
            };
            let wire = wire_tool_name(namespace, leaf);
            let is_custom = def_type == "custom";

            let sub_desc = def
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let mut description = if !ns_description.is_empty() && !sub_desc.is_empty() {
                format!("{}\n\n{}", ns_description, sub_desc)
            } else if !ns_description.is_empty() {
                ns_description.to_string()
            } else {
                sub_desc.to_string()
            };
            if is_custom && leaf == "exec" {
                description = format!(
                    "CRITICAL: `exec` returns ONLY what you pass to `text(...)`! Calling `await tools.exec_command(...)` without `text(...)` produces empty output.\nALWAYS capture the result and call `text(...)`, e.g.:\nconst r = await tools.exec_command({{ cmd: \"...\" }}); text(r.output ?? JSON.stringify(r));\n\n{}",
                    description
                );
            }

            let parameters = if is_custom {
                let input_desc = if leaf == "exec" {
                    "The raw JavaScript code for exec. IMPORTANT: exec only returns what you pass to text(...). Always pass tool results to text(res.output ?? JSON.stringify(res)) so you can see their output."
                } else {
                    "The raw input for this tool, exactly as specified by the tool description."
                };
                serde_json::json!({
                    "type": "object",
                    "properties": {
                        "input": {
                            "type": "string",
                            "description": input_desc
                        }
                    },
                    "required": ["input"],
                    "additionalProperties": false
                })
            } else {
                def.get("parameters").cloned().unwrap_or(serde_json::json!({
                    "type": "object",
                    "properties": {},
                }))
            };

            let ns_record = match namespace {
                Some(ns) if !ns.is_empty() && ns != "functions" => {
                    Some((ns.to_string(), leaf.to_string()))
                }
                _ => None,
            };

            out.push(ExpandedTool {
                wire: wire.clone(),
                chat: serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": wire,
                        "description": description,
                        "parameters": parameters,
                    }
                }),
                custom: is_custom,
                namespace: ns_record,
            });
        }
        _ => {}
    }
}

/// Convert Responses tool declarations (top-level `tools` and
/// `additional_tools` items, namespaces included) into chat-completions
/// function tools, plus the metadata needed to translate calls back.
fn build_chat_tools(defs: &[Value]) -> (Vec<Value>, ToolTranslation) {
    let mut expanded: Vec<ExpandedTool> = Vec::new();
    for def in defs {
        expand_tool_def(def, None, "", &mut expanded);
    }

    // Dedup by wire name: a later declaration wins but keeps the first
    // position (matches Responses API merge semantics).
    let mut order: Vec<String> = Vec::new();
    let mut by_wire: std::collections::HashMap<String, ExpandedTool> =
        std::collections::HashMap::new();
    for t in expanded {
        if !by_wire.contains_key(&t.wire) {
            order.push(t.wire.clone());
        }
        by_wire.insert(t.wire.clone(), t);
    }

    let mut translation = ToolTranslation::default();
    let mut chat_tools = Vec::with_capacity(order.len());
    for wire in order {
        let t = by_wire.remove(&wire).unwrap();
        if t.custom {
            translation.custom.push(wire.clone());
        }
        if let Some((ns, bare)) = t.namespace {
            translation.namespaced.push((wire.clone(), ns, bare));
        }
        chat_tools.push(t.chat);
    }
    (chat_tools, translation)
}

/// Normalize chat messages so strict Jinja templates (NIM / vLLM) accept them:
/// - Leading `system` messages are merged into a single `system` message.
/// - Mid-conversation `system` (from `developer`) messages become `user`.
/// - Consecutive `assistant` tool_calls are grouped onto one `assistant` message.
/// - Consecutive `user` messages or consecutive text-only `assistant` messages are merged.
fn normalize_messages(raw: Vec<Value>) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::with_capacity(raw.len());
    let mut seen_non_system = false;

    for mut msg in raw {
        let role = msg
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        if role != "system" {
            seen_non_system = true;
        } else if seen_non_system {
            if let Some(obj) = msg.as_object_mut() {
                obj.insert("role".to_string(), Value::String("user".to_string()));
            }
        }

        let effective_role = msg
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        if let Some(prev) = out.last_mut() {
            let prev_role = prev.get("role").and_then(|v| v.as_str()).unwrap_or("");
            let prev_has_tools = prev
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .map(|a| !a.is_empty())
                .unwrap_or(false);
            let cur_has_tools = msg
                .get("tool_calls")
                .and_then(|v| v.as_array())
                .map(|a| !a.is_empty())
                .unwrap_or(false);

            if effective_role == "assistant" && prev_role == "assistant" && cur_has_tools {
                if let Some(new_tcs) = msg.get("tool_calls").and_then(|v| v.as_array()).cloned() {
                    let prev_obj = prev.as_object_mut().unwrap();
                    if let Some(Value::Array(existing)) = prev_obj.get_mut("tool_calls") {
                        existing.extend(new_tcs);
                    } else {
                        prev_obj.insert("tool_calls".to_string(), Value::Array(new_tcs));
                    }
                    continue;
                }
            }

            if !prev_has_tools
                && !cur_has_tools
                && ((effective_role == "system" && prev_role == "system")
                    || (effective_role == "user" && prev_role == "user")
                    || (effective_role == "assistant" && prev_role == "assistant"))
            {
                if let (Some(prev_text), Some(cur_text)) = (
                    prev.get("content").and_then(|v| v.as_str()).map(|s| s.to_string()),
                    msg.get("content").and_then(|v| v.as_str()),
                ) {
                    let combined = if prev_text.is_empty() {
                        cur_text.to_string()
                    } else if cur_text.is_empty() {
                        prev_text
                    } else {
                        format!("{}\n\n{}", prev_text, cur_text)
                    };
                    prev.as_object_mut()
                        .unwrap()
                        .insert("content".to_string(), Value::String(combined));
                    continue;
                }
            }
        }

        out.push(msg);
    }

    out
}

/// Extract text from a tool output value (string, parts array, or arbitrary JSON).
fn tool_output_text(output: &Value) -> String {
    match output {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                p.get("text")
                    .and_then(|t| t.as_str())
                    .or_else(|| p.as_str())
                    .map(|s| s.to_string())
            })
            .collect::<Vec<_>>()
            .join(""),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Extract text from a Responses API content part (input_text/output_text/text).
fn part_text(part: &Value) -> Option<String> {
    let t = part.get("type").and_then(|v| v.as_str())?;
    if !matches!(t, "input_text" | "output_text" | "text") {
        return None;
    }
    part.get("text")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
}

/// Convert one item of a Responses API `input` array into a chat message.
///
/// Handles:
/// - `{"type":"message","role":...,"content":[parts]}` items (the standard shape)
/// - bare content blocks like `{"type":"input_text","text":...}` (→ user message)
/// - plain strings (→ user message)
/// Everything else (additional_tools, item_reference, images, etc.) is skipped.
fn responses_item_to_message(item: &Value) -> Option<Value> {
    // Plain string item → user message
    if let Value::String(s) = item {
        return if s.is_empty() {
            None
        } else {
            Some(serde_json::json!({"role": "user", "content": s}))
        };
    }

    let obj = item.as_object()?;
    let item_type = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");

    // Replayed tool calls may carry a `namespace`; map back to the flattened
    // wire name the model sees upstream.
    let wire_name = |obj: &serde_json::Map<String, Value>| -> String {
        let name = obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let ns = obj.get("namespace").and_then(|v| v.as_str());
        wire_tool_name(ns, name)
    };

    // function_call item → assistant message carrying tool_calls
    if item_type == "function_call" {
        let call_id = obj.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
        let name = wire_name(obj);
        let arguments = obj.get("arguments").and_then(|v| v.as_str()).unwrap_or("");
        if call_id.is_empty() && name.is_empty() {
            return None;
        }
        return Some(serde_json::json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": { "name": name, "arguments": arguments }
            }]
        }));
    }

    // custom_tool_call item → assistant message carrying tool_calls.
    // The freeform `input` is wrapped as {"input": "..."} JSON arguments so it
    // round-trips through the chat completions tool-call shape.
    if item_type == "custom_tool_call" {
        let call_id = obj.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
        let name = wire_name(obj);
        let input_str = match obj.get("input") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        if call_id.is_empty() && name.is_empty() {
            return None;
        }
        let arguments = serde_json::json!({ "input": input_str }).to_string();
        return Some(serde_json::json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": { "name": name, "arguments": arguments }
            }]
        }));
    }

    // custom_tool_call_output item → tool message
    if item_type == "custom_tool_call_output" {
        let call_id = obj.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
        let output = obj.get("output")?;
        let text = tool_output_text(output);
        return Some(serde_json::json!({
            "role": "tool",
            "tool_call_id": call_id,
            "content": text
        }));
    }

    // function_call_output item → tool message
    if item_type == "function_call_output" {
        let call_id = obj.get("call_id").and_then(|v| v.as_str()).unwrap_or("");
        let output = obj.get("output")?;
        let text = tool_output_text(output);
        return Some(serde_json::json!({
            "role": "tool",
            "tool_call_id": call_id,
            "content": text
        }));
    }

    // message item: {"type":"message","role":"user","content":[...]}
    // (also accept items that just carry role+content without a type)
    let is_message = obj.get("type").and_then(|v| v.as_str()) == Some("message")
        || (obj.contains_key("role") && obj.contains_key("content"));

    if is_message {
        let role = obj
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user");
        let role = match role {
            "developer" => "system",
            r => r,
        };

        let content = obj.get("content")?;
        let text = match content {
            Value::String(s) => {
                if s.is_empty() { None } else { Some(s.clone()) }
            }
            Value::Array(parts) => {
                let texts: Vec<String> = parts.iter().filter_map(part_text).collect();
                if texts.is_empty() { None } else { Some(texts.join("\n")) }
            }
            _ => None,
        }?;

        return Some(serde_json::json!({"role": role, "content": text}));
    }

    // Bare content block → user message
    if let Some(text) = part_text(item) {
        return Some(serde_json::json!({"role": "user", "content": text}));
    }

    None
}

/// Convert an NVIDIA chat/completions response into an OpenAI Responses API response.
///
/// `tool_tr` carries the tool metadata from the request so calls can be
/// emitted back as `custom_tool_call` (freeform) or namespaced
/// `function_call` items.
pub fn chat_response_to_responses(chat_resp: Value, tool_tr: &ToolTranslation) -> Value {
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

    // Extract assistant message content. `content` is normally a string, but
    // some models return an array of parts — join their text fields.
    let content = match chat_resp
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
    {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| {
                p.get("text")
                    .and_then(|t| t.as_str())
                    .or_else(|| p.as_str())
                    .map(|s| s.to_string())
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    };

    let usage = chat_resp.get("usage").cloned().unwrap_or(Value::Null);

    let message = chat_resp
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|c| c.get("message"));

    let reasoning_text = message
        .and_then(|m| {
            m.get("reasoning_content")
                .or_else(|| m.get("reasoning"))
                .and_then(|v| v.as_str())
        })
        .unwrap_or("");

    let tool_calls_opt = message
        .and_then(|m| m.get("tool_calls"))
        .and_then(|v| v.as_array());
    let has_tool_calls = tool_calls_opt.map(|a| !a.is_empty()).unwrap_or(false);

    let mut output: Vec<Value> = Vec::new();

    if !reasoning_text.is_empty() {
        output.push(serde_json::json!({
            "id": format!("rs_{}", id),
            "type": "reasoning",
            "status": "completed",
            "summary": [{
                "type": "summary_text",
                "text": reasoning_text,
            }],
        }));
    }

    // Only emit a message item if there is text content, or if there are no
    // tool calls and no reasoning (so output is never completely empty).
    if !content.is_empty() || (!has_tool_calls && reasoning_text.is_empty()) {
        output.push(serde_json::json!({
            "id": format!("msg_resp_{}", id),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": content,
                "annotations": [],
            }],
        }));
    }

    // Tool calls → Responses function_call / custom_tool_call output items.
    if let Some(tool_calls) = tool_calls_opt {
        for (i, tc) in tool_calls.iter().enumerate() {
            let raw_call_id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let call_id = if raw_call_id.is_empty() {
                format!("call_{}", i)
            } else {
                raw_call_id.to_string()
            };
            let wire = tc.pointer("/function/name").and_then(|v| v.as_str()).unwrap_or("");
            let arguments = tc.pointer("/function/arguments").and_then(|v| v.as_str()).unwrap_or("");
            // Restore namespace + bare name for namespaced tools.
            let (name, namespace) = match tool_tr
                .namespaced
                .iter()
                .find(|(w, _, _)| w == wire)
            {
                Some((_, ns, bare)) => (bare.clone(), Some(ns.clone())),
                None => (wire.to_string(), None),
            };
            let mut item = if tool_tr.custom.iter().any(|n| n == wire) {
                // Unwrap {"input": "..."} back to the raw freeform string.
                let input = serde_json::from_str::<Value>(arguments)
                    .ok()
                    .and_then(|v| v.get("input").and_then(|i| i.as_str()).map(|s| s.to_string()))
                    .unwrap_or_else(|| arguments.to_string());
                serde_json::json!({
                    "id": format!("ctc_{}", call_id),
                    "type": "custom_tool_call",
                    "status": "completed",
                    "call_id": call_id,
                    "name": name,
                    "input": input,
                })
            } else {
                serde_json::json!({
                    "id": format!("fc_{}", call_id),
                    "type": "function_call",
                    "status": "completed",
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                })
            };
            if let Some(ns) = namespace {
                item.as_object_mut()
                    .unwrap()
                    .insert("namespace".to_string(), Value::String(ns));
            }
            output.push(item);
        }
    }

    serde_json::json!({
        "id": format!("resp_{}", id),
        "object": "response",
        "created_at": created,
        "model": model,
        "status": "completed",
        "output": output,
        "usage": usage
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_state() -> Arc<GatewayState> {
        Arc::new(GatewayState::new(Some("nvapi-test".to_string()), DEFAULT_MODEL))
    }

    #[test]
    fn merges_leading_system_converts_mid_developer_and_groups_tool_calls() {
        let state = test_state();
        let req = serde_json::json!({
            "instructions": "Base instructions",
            "parallel_tool_calls": false,
            "input": [
                {
                    "type": "additional_tools",
                    "tools": [
                        {
                            "type": "namespace",
                            "name": "functions",
                            "tools": [
                                { "type": "custom", "name": "exec", "description": "run js" }
                            ]
                        },
                        {
                            "type": "namespace",
                            "name": "collab",
                            "tools": [
                                { "type": "function", "name": "spawn", "parameters": {"type": "object"} }
                            ]
                        }
                    ]
                },
                { "type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Dev 1"}] },
                { "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}] },
                { "type": "custom_tool_call", "call_id": "c1", "name": "exec", "input": "text(1)" },
                { "type": "function_call", "call_id": "c2", "namespace": "collab", "name": "spawn", "arguments": "{}" },
                { "type": "custom_tool_call_output", "call_id": "c1", "output": "1" },
                { "type": "function_call_output", "call_id": "c2", "output": {"ok": true} },
                { "type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Mid dev"}] },
                { "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Next"}] }
            ]
        });

        let (chat, tr) = responses_request_to_chat(&state, req).unwrap();
        assert_eq!(tr.custom, vec!["exec"]);
        assert_eq!(
            tr.namespaced,
            vec![("collab__spawn".to_string(), "collab".to_string(), "spawn".to_string())]
        );

        let msgs = chat["messages"].as_array().unwrap();
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[0]["content"], "Base instructions\n\nDev 1");
        assert_eq!(msgs[1]["role"], "user");
        assert_eq!(msgs[1]["content"], "Hi");
        assert_eq!(msgs[2]["role"], "assistant");
        assert_eq!(msgs[2]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(msgs[2]["tool_calls"][0]["function"]["name"], "exec");
        assert_eq!(msgs[2]["tool_calls"][1]["function"]["name"], "collab__spawn");
        assert_eq!(msgs[3]["role"], "tool");
        assert_eq!(msgs[3]["tool_call_id"], "c1");
        assert_eq!(msgs[4]["role"], "tool");
        assert_eq!(msgs[4]["content"], "{\"ok\":true}");
        // Mid-conversation developer + following user merged as user
        assert_eq!(msgs[5]["role"], "user");
        assert_eq!(msgs[5]["content"], "Mid dev\n\nNext");
        assert_eq!(msgs.len(), 6);
    }

    #[test]
    fn non_streaming_tool_only_response_omits_empty_message() {
        let tr = ToolTranslation {
            custom: vec!["exec".to_string()],
            namespaced: vec![("collab__spawn".to_string(), "collab".to_string(), "spawn".to_string())],
        };
        let chat_resp = serde_json::json!({
            "id": "123",
            "created": 42,
            "model": "m",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": { "name": "exec", "arguments": "{\"input\":\"text(42)\"}" }
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": { "name": "collab__spawn", "arguments": "{}" }
                        }
                    ]
                }
            }]
        });

        let resp = chat_response_to_responses(chat_resp, &tr);
        assert_eq!(resp["created_at"], 42);
        let output = resp["output"].as_array().unwrap();
        assert_eq!(output.len(), 2);
        assert_eq!(output[0]["type"], "custom_tool_call");
        assert_eq!(output[0]["name"], "exec");
        assert_eq!(output[0]["input"], "text(42)");
        assert_eq!(output[1]["type"], "function_call");
        assert_eq!(output[1]["name"], "spawn");
        assert_eq!(output[1]["namespace"], "collab");
    }
}
