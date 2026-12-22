# GPT-NVIDIA Gateway

Minimal local desktop gateway that bridges **ChatGPT Desktop** (OpenAI-compatible custom provider) to **NVIDIA build.nvidia.com** (`integrate.api.nvidia.com`).

ChatGPT Desktop sends validation requests to `POST /v1/responses`, which NVIDIA does not support. This gateway:

- Accepts `POST /v1/responses` ?translates the OpenAI Responses payload into NVIDIA's `/v1/chat/completions`, forwards it, and translates the response back into the Responses schema.
- Accepts `POST /v1/chat/completions` ?pass-through to NVIDIA with byte-for-byte SSE streaming.
- Returns `404` for all other paths.

Built with **Rust + Tauri + Axum**. Single process, minimal RAM/CPU, no caching, no extra middleware.

## Prerequisites

- Rust toolchain (cargo 1.74+)
- System NVIDIA API key from build.nvidia.com

## Setup

### 1. Set the NVIDIA_API_KEY environment variable

The gateway reads `NVIDIA_API_KEY` from the system environment only. It never prompts for or stores the key.

**Windows (PowerShell):**

```powershell
$env:NVIDIA_API_KEY = "nvapi-...."
```

To persist across reboots:

```powershell
[System.Environment]::SetEnvironmentVariable("NVIDIA_API_KEY", "nvapi-....", [System.EnvironmentVariableTarget]::User)
```

**macOS / Linux:**

```bash
export NVIDIA_API_KEY="nvapi-...."
# Add to ~/.bashrc, ~/.zshrc, or ~/.profile to persist
```

### 2. Build and run

```bash
cargo build --release
cargo run --release
```

The Tauri window opens on port `http://127.0.0.1:5800`.

## ChatGPT Desktop configuration

1. Open ChatGPT Desktop settings ?**Feature access** ?**Data connections** ?**OpenAI-compatible provider**.
2. Add a new provider:
   - **Base URL:** `http://127.0.0.1:5800/v1`
   - **API key:** any value (ignored; the gateway injects `NVIDIA_API_KEY` upstream)
   - **Model:** `nvidia/nemotron-3.5-lightning-30b-a3b` (or your preferred NVIDIA model)
3. Enable the provider. ChatGPT Desktop will send a `POST /v1/responses` validation request, which the gateway translates and forwards to NVIDIA.

## GUI controls

| Control | Purpose |
|---------|---------|
| Status indicator | Server running (green) / stopped (red) |
| URL display | Local endpoint: `http://127.0.0.1:5800/v1` |
| Model ID input | Overrides the `model` field on all outgoing NVIDIA requests. Default: `nvidia/nemotron-3.5-lightning-30b-a3b`. Changes take effect live — no restart needed. |
| Start / Stop | Bind or shut down the Axum server on port 5800 |
| Request log | Incoming path, HTTP status, upstream errors (metadata only ?stream bodies are never logged) |

## Behavior notes

- **`NVIDIA_API_KEY` missing on start:** GUI shows an error banner and the server does not start.
- **Port 5800 in use:** GUI shows a user-friendly error instead of crashing.
- **Upstream errors:** NVIDIA status codes and bodies are forwarded to the client unchanged.
- **Timeout:** All upstream requests are capped at 30 seconds.
- **Streaming:** `POST /v1/chat/completions` streams SSE byte-for-byte; client disconnect cancels the upstream NVIDIA request.
- **`POST /v1/responses`:** Full response is buffered for schema translation; no streaming here.
- **Logging:** Request metadata only (path, status, upstream errors). Slow log receivers are dropped; logging never blocks proxy traffic.

## Project structure

```
src/                    # Frontend (served by Tauri)
src-tauri/
  src/
    main.rs             # Tauri entry + IPC setup
    commands.rs         # Tauri command handlers
    events.rs           # LogEntry type
    gateway/
      mod.rs
      state.rs          # Shared GatewayState (API key, model, logs, server handle)
      server.rs         # Axum server lifecycle + port conflict detection
      routes.rs         # Axum route definitions (/v1/responses, /v1/chat/completions, 404)
      proxy.rs          # Upstream HTTP client (30s timeout, header filtering)
      convert.rs        # Responses <-> chat/completions schema translation
  tauri.conf.json
  Cargo.toml
```
