#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use crate::gateway::events::LogEntry;
use crate::gateway::server::start_server;
use crate::gateway::state::GatewayState;
use std::sync::Arc;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::Manager;

mod commands;
mod gateway;

fn main() {
    let nvidia_api_key = std::env::var("NVIDIA_API_KEY").ok();

    if nvidia_api_key.is_none() {
        eprintln!("WARNING: NVIDIA_API_KEY environment variable is not set.");
        eprintln!("Set it and restart the app:");
        eprintln!("  $env:NVIDIA_API_KEY = \"nvapi-your-key\"");
    }

    let default_model = crate::gateway::state::load_default_model()
        .unwrap_or_else(|| crate::gateway::convert::DEFAULT_MODEL.to_string());

    let state = Arc::new(GatewayState::new(nvidia_api_key, &default_model));

    // Auto-start the Axum server on launch when the API key is configured.
    // A bind failure (e.g. port 5800 in use) is surfaced in the UI instead of
    // killing the app, so the user can still see the error and retry.
    if state.api_key_configured() {
        let rt = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");
        rt.block_on(async {
            match start_server(state.clone()).await {
                Ok(handle) => {
                    *state.server_handle.lock().unwrap() = Some(handle);
                    state.set_running(true);
                    eprintln!("Gateway server started on http://127.0.0.1:5800");
                }
                Err(e) => {
                    eprintln!("Failed to start gateway server: {}", e);
                    state.log(LogEntry::upstream_error(
                        "system".to_string(),
                        format!("failed to start server: {}", e),
                    ));
                }
            }
        });
        // Keep the runtime alive for the lifetime of the app so the spawned
        // axum server task is not dropped when block_on returns.
        std::mem::forget(rt);
    }

    tauri::Builder::default()
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            commands::start_server_cmd,
            commands::stop_server_cmd,
            commands::get_status_cmd,
            commands::api_key_configured_cmd,
            commands::get_model_cmd,
            commands::set_model_cmd,
            commands::set_default_model_cmd,
            commands::get_default_model_cmd,
            commands::list_models_cmd,
            commands::get_fast_mode_cmd,
            commands::set_fast_mode_cmd,
            commands::get_logs_cmd,
            commands::get_openai_override_cmd,
            commands::set_openai_override_cmd,
        ])
        .setup(|app| {
            let show = MenuItem::with_id(app, "show", "Show Window", true, None::<&str>)?;
            let quit = MenuItem::with_id(app, "quit", "Quit", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show, &quit])?;

            let mut tray = TrayIconBuilder::with_id("main-tray")
                .tooltip("GPT–NVIDIA Gateway")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => show_main_window(app),
                    "quit" => app.exit(0),
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        show_main_window(tray.app_handle());
                    }
                });

            if let Some(icon) = app.default_window_icon() {
                tray = tray.icon(icon.clone());
            }

            tray.build(app)?;
            Ok(())
        })
        .on_window_event(|window, event| {
            // Close button hides to the tray; the gateway keeps running.
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}

fn show_main_window(app: &tauri::AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}
