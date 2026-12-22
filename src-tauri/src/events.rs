use serde::Serialize;
use std::fmt;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize)]
pub struct LogEntry {
    pub timestamp: String,
    pub path: String,
    pub status: u16,
    pub error: Option<String>,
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
        }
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
