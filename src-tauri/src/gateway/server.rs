use crate::gateway::routes::app;
use crate::gateway::state::GatewayState;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::{broadcast, Notify};

pub struct ServerHandle {
    shutdown_tx: broadcast::Sender<()>,
    _server_task: tokio::task::JoinHandle<()>,
}

impl ServerHandle {
    pub fn shutdown(&self) {
        let _ = self.shutdown_tx.send(());
    }
}

pub async fn start_server(state: Arc<GatewayState>) -> Result<ServerHandle, String> {
    let addr: SocketAddr = "127.0.0.1:5800".parse().expect("valid socket address");

    // Bind first so we can report a friendly error on port conflict.
    let listener = match TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            return Err(format!(
                "failed to bind to http://{}: port is already in use ({})",
                addr, e
            ));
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

    let serve_future = axum::serve(
        listener,
        axum_app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(async move {
        notify.notified().await;
    });

    let server_task = tokio::spawn(async move {
        if let Err(e) = serve_future.await {
            eprintln!("axum server error: {}", e);
        }
    });

    Ok(ServerHandle {
        shutdown_tx,
        _server_task: server_task,
    })
}
