use serde::Serialize;
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize)]
pub struct LogEntry {
    pub timestamp: String,
    pub path: String,
    pub status: u16,
    pub error: Option<String>,
    pub duration_ms: u64,
    pub model: String,
}

impl LogEntry {
    pub fn new(path: String, status: u16, error: Option<String>) -> Self {
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs().to_string())
            .unwrap_or_default();
        Self {
            timestamp,
            path,
            status,
            error,
            duration_ms: 0,
            model: String::new(),
        }
    }

    /// Attach request duration and the model that served it.
    pub fn with_meta(mut self, duration_ms: u64, model: &str) -> Self {
        self.duration_ms = duration_ms;
        self.model = model.to_string();
        self
    }

    pub fn request(path: String) -> Self {
        Self::new(path, 0, None)
    }

    pub fn response(path: String, status: u16) -> Self {
        Self::new(path, status, None)
    }

    pub fn upstream_error(path: String, error: String) -> Self {
        Self::new(path, 0, Some(error))
    }
}

impl fmt::Display for LogEntry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.error {
            Some(err) => write!(f, "[{}] {} {} ERROR: {}", self.timestamp, self.path, self.status, err),
            None => write!(f, "[{}] {} {}", self.timestamp, self.path, self.status),
        }
    }
}
