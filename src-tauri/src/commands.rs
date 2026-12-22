use crate::gateway::events::LogEntry;
use crate::gateway::server::start_server;
use crate::gateway::state::GatewayState;
use std::sync::Arc;
use tauri::State;

/// Start the Axum gateway server on 127.0.0.1:5800.
/// Fails if NVIDIA_API_KEY is missing or port 5800 is already in use.
#[tauri::command]
pub async fn start_server_cmd(state: State<'_, Arc<GatewayState>>) -> Result<String, String> {
    if !state.api_key_configured() {
        return Err(
            "NVIDIA_API_KEY is not set. Please set the environment variable and restart the app."
                .to_string(),
        );
    }

    // Serialize start attempts: the check and the bind must not interleave,
    // or two concurrent invokes could both pass the "already running" check.
    let _guard = state.start_lock.lock().await;

    let already_running = {
        let handle = state.server_handle.lock().unwrap();
        handle.is_some()
    };
    if already_running {
        return Ok("already running".to_string());
    }

    let server_handle = start_server(state.inner().clone()).await?;

    {
        let mut handle = state.server_handle.lock().unwrap();
        *handle = Some(server_handle);
    }
    state.set_running(true);

    state.log(LogEntry::request("system".to_string()));
    Ok("started".to_string())
}

/// Stop the gateway server. The Tauri process keeps running, so the server
/// can be started again afterwards.
#[tauri::command]
pub async fn stop_server_cmd(state: State<'_, Arc<GatewayState>>) -> Result<String, String> {
    let _guard = state.start_lock.lock().await;

    let server_handle = {
        let mut handle = state.server_handle.lock().unwrap();
        handle.take()
    };

    if let Some(h) = server_handle {
        h.shutdown();
        state.set_running(false);
        state.log(LogEntry::request("system".to_string()));
        Ok("stopped".to_string())
    } else {
        Ok("not running".to_string())
    }
}

/// Return server running status.
#[tauri::command]
pub fn get_status_cmd(state: State<'_, Arc<GatewayState>>) -> bool {
    state.is_running()
}

/// Return whether NVIDIA_API_KEY is configured (never reveals the key).
#[tauri::command]
pub fn api_key_configured_cmd(state: State<'_, Arc<GatewayState>>) -> bool {
    state.api_key_configured()
}

/// Return the current model ID.
#[tauri::command]
pub fn get_model_cmd(state: State<'_, Arc<GatewayState>>) -> String {
    state.current_model()
}

/// Set the model ID live (does not persist).
#[tauri::command]
pub fn set_model_cmd(state: State<'_, Arc<GatewayState>>, model: String) -> Result<(), String> {
    if model.trim().is_empty() {
        return Err("model cannot be empty".to_string());
    }
    state.set_model(model);
    Ok(())
}

/// Set the model ID and persist it as the default for future launches.
#[tauri::command]
pub fn set_default_model_cmd(state: State<'_, Arc<GatewayState>>, model: String) -> Result<(), String> {
    if model.trim().is_empty() {
        return Err("model cannot be empty".to_string());
    }
    state.set_default_model(model)
}

/// Return the persisted default model ID.
#[tauri::command]
pub fn get_default_model_cmd(state: State<'_, Arc<GatewayState>>) -> String {
    state.default_model()
}

/// List model IDs available on the configured NVIDIA account.
#[tauri::command]
pub async fn list_models_cmd(state: State<'_, Arc<GatewayState>>) -> Result<Vec<String>, String> {
    crate::gateway::proxy::fetch_model_ids(&state).await
}

/// Whether fast mode (no upstream reasoning) is enabled.
#[tauri::command]
pub fn get_fast_mode_cmd(state: State<'_, Arc<GatewayState>>) -> bool {
    state.fast_mode()
}

/// Toggle fast mode. Persisted across restarts.
#[tauri::command]
pub fn set_fast_mode_cmd(state: State<'_, Arc<GatewayState>>, enabled: bool) -> Result<(), String> {
    state.set_fast_mode(enabled)
}

/// Return recent log entries.
#[tauri::command]
pub fn get_logs_cmd(state: State<'_, Arc<GatewayState>>) -> Vec<LogEntry> {
    state.recent_logs()
}

fn codex_config_path() -> Option<std::path::PathBuf> {
    let home = std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .ok()?;
    Some(std::path::PathBuf::from(home).join(".codex").join("config.toml"))
}

fn is_nvidia_default_active(contents: &str) -> bool {
    for raw in contents.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            break; // top-level keys only
        }
        if let Some(rest) = line.strip_prefix("model_provider") {
            let val = rest.trim_start().strip_prefix('=').map(|s| s.trim());
            if matches!(val, Some("\"nvidia\"") | Some("'nvidia'")) {
                return true;
            }
        }
    }
    false
}

/// Check whether `.codex/config.toml` currently sets `model_provider = "nvidia"`.
#[tauri::command]
pub fn get_openai_override_cmd() -> Result<bool, String> {
    let path = match codex_config_path() {
        Some(p) if p.exists() => p,
        _ => return Ok(false),
    };
    let contents = std::fs::read_to_string(&path)
        .map_err(|e| format!("failed to read config.toml: {}", e))?;
    Ok(is_nvidia_default_active(&contents))
}

/// Toggle top-level `model_provider = "nvidia"` vs `"openai"` in `.codex/config.toml`.
#[tauri::command]
pub fn set_openai_override_cmd(enabled: bool) -> Result<bool, String> {
    let path = codex_config_path().ok_or_else(|| "cannot locate user home directory".to_string())?;
    if !path.exists() {
        return Err(format!("{} not found", path.display()));
    }
    let contents = std::fs::read_to_string(&path)
        .map_err(|e| format!("failed to read config.toml: {}", e))?;
    let line_ending = if contents.contains("\r\n") { "\r\n" } else { "\n" };
    let target_val = if enabled { "\"nvidia\"" } else { "\"openai\"" };
    let mut lines: Vec<String> = contents.lines().map(|l| l.to_string()).collect();

    let mut replaced = false;
    let mut insert_at = 0usize;
    for (idx, line) in lines.iter_mut().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            insert_at = idx;
            break;
        }
        insert_at = idx + 1;
        if let Some(rest) = trimmed.strip_prefix("model_provider") {
            if rest.trim_start().starts_with('=') {
                *line = format!("model_provider = {}", target_val);
                replaced = true;
                break;
            }
        }
    }
    if !replaced {
        lines.insert(insert_at, format!("model_provider = {}", target_val));
    }

    let mut updated = lines.join(line_ending);
    if contents.ends_with('\n') {
        updated.push_str(line_ending);
    }
    std::fs::write(&path, updated)
        .map_err(|e| format!("failed to write config.toml: {}", e))?;
    Ok(enabled)
}
