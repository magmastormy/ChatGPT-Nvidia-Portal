use crate::gateway::events::LogEntry;
use crate::gateway::server::ServerHandle;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex};
use tokio::sync::{broadcast, Mutex as AsyncMutex};

const LOG_CAPACITY: usize = 500;

pub struct GatewayStateInner {
    pub nvidia_api_key: Option<String>,
    pub model: String,
    pub default_model: String,
    pub fast_mode: bool,
    pub logs: Vec<LogEntry>,
}

pub struct GatewayState {
    pub inner: Mutex<GatewayStateInner>,
    pub is_running: AtomicBool,
    pub log_tx: broadcast::Sender<LogEntry>,
    pub server_handle: Mutex<Option<ServerHandle>>,
    /// Serializes start attempts so concurrent invokes can't double-bind the port.
    pub start_lock: AsyncMutex<()>,
}

impl GatewayState {
    pub fn new(nvidia_api_key: Option<String>, default_model: &str) -> Self {
        let (log_tx, _) = broadcast::channel(128);
        Self {
            inner: Mutex::new(GatewayStateInner {
                nvidia_api_key,
                model: default_model.to_string(),
                default_model: default_model.to_string(),
                fast_mode: load_fast_mode(),
                logs: Vec::with_capacity(LOG_CAPACITY),
            }),
            is_running: AtomicBool::new(false),
            log_tx,
            server_handle: Mutex::new(None),
            start_lock: AsyncMutex::new(()),
        }
    }

    pub fn api_key_configured(&self) -> bool {
        self.inner.lock().unwrap().nvidia_api_key.is_some()
    }

    pub fn nvidia_api_key(&self) -> Option<String> {
        self.inner.lock().unwrap().nvidia_api_key.clone()
    }

    pub fn current_model(&self) -> String {
        self.inner.lock().unwrap().model.clone()
    }

    pub fn set_model(&self, model: String) {
        self.inner.lock().unwrap().model = model;
    }

    pub fn default_model(&self) -> String {
        self.inner.lock().unwrap().default_model.clone()
    }

    /// Persist `model` as the default and apply it live.
    pub fn set_default_model(&self, model: String) -> Result<(), String> {
        {
            let mut inner = self.inner.lock().unwrap();
            inner.model = model.clone();
            inner.default_model = model.clone();
        }
        save_config(&model, self.fast_mode())
    }

    pub fn fast_mode(&self) -> bool {
        self.inner.lock().unwrap().fast_mode
    }

    /// Fast mode injects `chat_template_kwargs.enable_thinking=false` upstream
    /// so reasoning models answer directly instead of burning the token budget
    /// (and the client's patience) on chain-of-thought.
    pub fn set_fast_mode(&self, enabled: bool) -> Result<(), String> {
        let default_model = {
            let mut inner = self.inner.lock().unwrap();
            inner.fast_mode = enabled;
            inner.default_model.clone()
        };
        save_config(&default_model, enabled)
    }

    pub fn is_running(&self) -> bool {
        self.is_running.load(Ordering::SeqCst)
    }

    pub fn set_running(&self, running: bool) {
        self.is_running.store(running, Ordering::SeqCst);
    }

    /// Push a log entry into the bounded ring buffer and broadcast it.
    /// Never blocks: if the broadcast channel is full, slow receivers are dropped.
    pub fn log(&self, entry: LogEntry) {
        let should_broadcast = {
            let mut inner = self.inner.lock().unwrap();
            if inner.logs.len() >= LOG_CAPACITY {
                inner.logs.remove(0);
            }
            inner.logs.push(entry.clone());
            true
        };
        if should_broadcast {
            // broadcast::send returns Err if there are no active receivers; that's fine.
            // Slow receivers are dropped automatically by the broadcast channel.
            let _ = self.log_tx.send(entry);
        }
    }

    /// Record a terminal outcome (response or upstream error) for a request.
    /// If a pending request entry for the same path exists, it is updated in
    /// place — one log line per request, showing `···` until it completes.
    pub fn log_complete(&self, entry: LogEntry) {
        let merged = {
            let mut inner = self.inner.lock().unwrap();
            match inner.logs.iter().rposition(|e| {
                e.status == 0 && e.error.is_none() && e.path == entry.path
            }) {
                Some(pos) => {
                    let mut merged = entry.clone();
                    merged.timestamp = inner.logs[pos].timestamp.clone();
                    inner.logs[pos] = merged.clone();
                    Some(merged)
                }
                None => None,
            }
        };
        match merged {
            Some(m) => {
                let _ = self.log_tx.send(m);
            }
            None => self.log(entry),
        }
    }

    pub fn recent_logs(&self) -> Vec<LogEntry> {
        self.inner.lock().unwrap().logs.clone()
    }
}

fn config_dir() -> PathBuf {
    let base = std::env::var("APPDATA")
        .or_else(|_| std::env::var("HOME"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(base).join("gpt-nvidia-gateway")
}

fn config_path() -> PathBuf {
    config_dir().join("config.json")
}

/// Load the persisted default model, if any.
pub fn load_default_model() -> Option<String> {
    let contents = std::fs::read_to_string(config_path()).ok()?;
    let value: serde_json::Value = serde_json::from_str(&contents).ok()?;
    value
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
}

fn load_fast_mode() -> bool {
    let contents = match std::fs::read_to_string(config_path()) {
        Ok(c) => c,
        Err(_) => return true, // default on: reasoning burns tokens and causes timeouts
    };
    serde_json::from_str::<serde_json::Value>(&contents)
        .ok()
        .and_then(|v| v.get("fast_mode").and_then(|b| b.as_bool()))
        .unwrap_or(true)
}

fn save_config(model: &str, fast_mode: bool) -> Result<(), String> {
    let dir = config_dir();
    std::fs::create_dir_all(&dir).map_err(|e| format!("failed to create config dir: {}", e))?;
    let tmp = dir.join("config.json.tmp");
    let final_path = config_path();
    let body = serde_json::json!({ "model": model, "fast_mode": fast_mode }).to_string();
    std::fs::write(&tmp, body).map_err(|e| format!("failed to write config: {}", e))?;
    std::fs::rename(&tmp, &final_path).map_err(|e| format!("failed to save config: {}", e))?;
    Ok(())
}
