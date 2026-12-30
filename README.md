# Kaggle GPU Gateway

[![CI](https://github.com/abhinav00anand/kaggle-gpu-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/abhinav00anand/kaggle-gpu-gateway/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

A clean, self-hosted gateway that puts a **single authenticated HTTPS URL** in front of an on-demand **Kaggle GPU/CPU worker** — supporting:

- **`/serverless`** — Run Python scripts on demand with synchronous waits (10–300s) and bounded result history.
- **`/chat`** — Lazy-loaded LLM inference (`transformers` or `ollama`) proxied over a **Pinggy** SSH tunnel.
- **`/mcp`** — Streamable HTTP **FastMCP** server exposing `gpu_status` and `run_python` tools.
- **CPU / GPU switching** — Pass `"accelerator": "cpu"` for fast ~30–40s boots or `"gpu"` (default `NvidiaTeslaT4`, customizable via `machine_shape`).
- **Auto-shutdown** — Idle watchdog automatically exits the worker after 5 minutes, plus an explicit `POST /shutdown` endpoint.

---

## Architecture

```mermaid
flowchart LR
    C["Client (Bearer API_TOKEN)"] --> G["Always-on Gateway (Render / VPS)"]
    G -->|"if offline: kaggle kernels push"| K["Kaggle Script Worker (CPU / T4 GPU)"]
    K -->|"Heartbeat + /serverless pull (outbound HTTPS)"| G
    K <-->|"Pinggy SSH Tunnel (/chat, /mcp)"| G
```

1. **Always-on Gateway (`gateway/`)** — Tiny FastAPI server deployed on **Render** or a free VPS. Authenticates clients with `API_TOKEN`, debounces kernel pushes with a lock + cooldown, manages the job queue & sync waiters, and reverse-proxies `/chat` and `/mcp`.
2. **Ephemeral Worker (`worker/`)** — Bundled automatically into a single private Kaggle script (`scripts/build_kaggle_kernel.py`). Starts heartbeats immediately, pulls `/serverless` jobs over outbound HTTPS, opens a **Pinggy** SSH tunnel using Kaggle's built-in `ssh` client, auto-installs `mcp<2` for `/mcp`, lazy-loads the LLM on the first `/chat` request, and exits cleanly when idle.

---

## Quick Start (Render)

1. Fork or clone this repository into a **private** repo (recommended for personal instances).
2. In **Render Dashboard**, click **New → Blueprint** and connect your repo. Render reads [render.yaml](render.yaml).
3. Add these **Environment Variables**:

   | Variable | Required | Description |
   | :--- | :---: | :--- |
   | `API_TOKEN` | Yes | Strong secret for client requests (min 12 chars) |
   | `WORKER_TOKEN` | Yes | **Distinct** secret for internal worker endpoints (min 12 chars) |
   | `KAGGLE_API_TOKEN` | Yes | From [Kaggle API Settings](https://www.kaggle.com/settings/api) → **Generate New Token** |
   | `KAGGLE_KERNEL_ID` | Yes | Private script slug: `your-kaggle-username/gpu-worker` |
   | `GATEWAY_URL` | Auto on Render | Set automatically via `RENDER_EXTERNAL_URL` on Render; set manually on VPS |

4. Deploy! Render runs `poetry install` (with `package-mode = false`) and starts:
   ```text
   uvicorn gateway.main:get_app --factory --host 0.0.0.0 --port $PORT --workers 1
   ```
   > Keep `--workers 1` because the job queue, sync waiters, and worker state live in memory.

5. On the first `/wake` or `/serverless` call, the gateway automatically bundles `worker/*.py`, injects `GATEWAY_URL` and `WORKER_TOKEN` as defaults into the **private** pushed script (never committed to git), and creates/runs your kernel on Kaggle.

---

## API Reference

All endpoints except `GET /health` require `Authorization: Bearer <API_TOKEN>`.

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Unauthenticated liveness probe (`{"status": "ok"}`). |
| `GET /status` | Live worker state (`offline`, `booting`, `online`, `shutting_down`), `accelerator`, `gpu_name`, `tunnel_url`, `capabilities`, queue depth. |
| `POST /wake` | Pre-warm the worker. Optional body: `{"accelerator": "cpu" \| "gpu", "machine_shape": "NvidiaTeslaT4"}`. |
| `POST /shutdown` | Signal the live worker to exit cleanly on its next heartbeat/poll. |
| `POST /serverless` | Submit a Python script and wait synchronously (`10–300s`). Returns `{job_id, ok, returncode, stdout, stderr, duration_s, truncated}`. |
| `GET /serverless/{job_id}` | Look up a recently completed job result (useful if a client disconnected or timed out). |
| `POST /chat` | Proxy chat requests (`{"prompt": "..."}` or `{"messages": [...]}`) to the worker's LLM backend. |
| `GET/POST/DELETE /mcp` | Proxy Streamable HTTP MCP requests to FastMCP (`gpu_status`, `run_python`). Call `/wake` first on cold start. |

Internal worker-only endpoints (protected by `WORKER_TOKEN`):
- `POST /internal/register`
- `GET /internal/next-job`
- `POST /internal/result`

---

## Examples

### Run a script on CPU (fast boot, ~30–40s)
```bash
curl -X POST https://your-gateway.onrender.com/serverless \
  -H "Authorization: Bearer $API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"script": "import platform; print(platform.python_version())", "accelerator": "cpu", "timeout": 180}'
```

### Run a script on GPU (`NvidiaTeslaT4` default)
```bash
curl -X POST https://your-gateway.onrender.com/serverless \
  -H "Authorization: Bearer $API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"script": "import torch; print(torch.cuda.get_device_name(0))", "accelerator": "gpu", "timeout": 300}'
```

### Chat with the lazy-loaded model (`Qwen/Qwen2.5-0.5B-Instruct`)
```bash
curl -X POST https://your-gateway.onrender.com/chat \
  -H "Authorization: Bearer $API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain attention in one sentence.", "max_tokens": 64}'
```

### Check status & shut down
```bash
curl https://your-gateway.onrender.com/status -H "Authorization: Bearer $API_TOKEN"
curl -X POST https://your-gateway.onrender.com/shutdown -H "Authorization: Bearer $API_TOKEN"
```

### Connect via MCP (Claude Desktop / Cursor)
Add the following to your MCP client configuration (call `/wake` first if the worker is asleep):
```json
{
  "mcpServers": {
    "kaggle-gpu-gateway": {
      "url": "https://your-gateway.onrender.com/mcp",
      "headers": {
        "Authorization": "Bearer YOUR_API_TOKEN"
      }
    }
  }
}
```

---

## Configuration

See [.env.example](.env.example) for all gateway variables. Worker settings can be configured via env vars or Kaggle Secrets:

| Worker Variable | Default | Description |
| :--- | :--- | :--- |
| `IDLE_SHUTDOWN_S` | `300` | Auto-exit after N seconds of inactivity. |
| `ENABLE_TUNNEL` | `true` | Enable outbound Pinggy SSH tunnel for `/chat` & `/mcp`. |
| `PINGGY_HOST` | `a.pinggy.io` | Pinggy SSH endpoint (`free.pinggy.io` or `a.pinggy.io`). |
| `LLM_BACKEND` | `transformers` | `transformers`, `ollama`, or `none`. |
| `LLM_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | Hugging Face model ID (or Ollama model tag). |
| `MAX_OUTPUT_BYTES` | `200000` | Caps captured stdout/stderr per `/serverless` job. |

---

## VPS Deployment (Alternative)

Use [deploy/kaggle-gateway.service](deploy/kaggle-gateway.service) with systemd and [Caddyfile](Caddyfile) for automatic HTTPS (configured with `330s` read/write timeouts to support 5-minute `/serverless` waits).

---

## Important Caveats

- **Kaggle GPU queue times:** Kaggle's free GPU tier can queue for 5–30+ minutes during peak hours. Use `"accelerator": "cpu"` for fast testing, MCP tools, and lightweight models. Note that Kaggle has retired the legacy Tesla P100; use `NvidiaTeslaT4` (default) or `NvidiaL4` where available.
- **Terms of Service:** This project is intended for light personal experimentation. Review Kaggle's and Pinggy's acceptable use policies before running automated workloads.
- **Security:** `/serverless` executes submitted Python code inside your worker container. Read [SECURITY.md](SECURITY.md) before exposing an instance publicly.
- **Render Free Tier:** Free services sleep after ~15 min of inactivity (~30–60s wake time). While a worker is active, its 15s heartbeats keep the gateway awake.

---

## Project Layout

```text
gateway/                 # Always-on FastAPI gateway
  routes/                # health, serverless, chat, mcp, internal
  auth.py                # Constant-time Bearer token auth
  config.py              # Validated env settings
  kaggle_launcher.py     # Locked, cooldown-debounced Kaggle CLI launcher
  proxy.py               # Reverse proxy with X-Pinggy-No-Screen header
  state.py               # Lifecycle state, queue, waiters, bounded history
worker/                  # Ephemeral Kaggle worker modules
  executor.py            # Timeout & output-capped subprocess runner
  llm_backend.py         # Lazy-loaded transformers / ollama backend
  mcp_server.py          # FastMCP server (gpu_status, run_python)
  tunnel.py              # Built-in SSH tunnel client for Pinggy
  worker_config.py       # Env / Kaggle Secrets loader
  kaggle_worker.py       # Worker runtime entrypoint
scripts/
  build_kaggle_kernel.py # Bundles worker/*.py into a single Kaggle script
tests/                   # Pytest unit & integration suite
deploy/                  # systemd service file
.github/workflows/ci.yml # GitHub Actions test workflow
```

---

## Development & Testing

```bash
pip install -e ".[dev]"
pytest -v
```

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE) © 2026 Abhinav Anand
