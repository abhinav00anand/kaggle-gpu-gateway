# Security Policy

## Important Warning About `/serverless`

The `POST /serverless` endpoint (and the `run_python` MCP tool) executes arbitrary Python code inside the Kaggle worker container. It is designed strictly for **personal, single-user use** behind strong secret authentication.

### Required Precautions

- Generate **two distinct, high-entropy secrets** for `API_TOKEN` and `WORKER_TOKEN` (at least 24 random bytes recommended, e.g. `openssl rand -hex 24`).
- Never commit `.env`, `KAGGLE_API_TOKEN`, `API_TOKEN`, or `WORKER_TOKEN` to version control.
- Rotate `API_TOKEN`, `WORKER_TOKEN`, and `KAGGLE_API_TOKEN` immediately if they are ever exposed in logs, screenshots, or chat history.
- Keep your pushed Kaggle worker kernel **private** (`"is_private": true`), because the bundler injects `GATEWAY_URL` and `WORKER_TOKEN` defaults into the pushed script.
- `worker/executor.py` uses a minimal environment allowlist and blocks `LD_*`, `PYTHON*`, `KAGGLE_*`, `WORKER_TOKEN`, `PINGGY_TOKEN`, and `GATEWAY_URL` from subprocess environments. However, `/serverless` is a **single-user tool, not a multi-tenant OS sandbox** (scripts run as the same OS user inside your private Kaggle container) — never expose it to untrusted users.
- The gateway validates `tunnel_url` against `https://` and known Pinggy tunnel host patterns (blocking loopback, private, and cloud metadata IPs). Set `ALLOWED_TUNNEL_HOSTS` if you use a custom domain.
- Set `INJECT_WORKER_SECRETS=false` on the gateway if you prefer managing `GATEWAY_URL` and `WORKER_TOKEN` manually via Kaggle Secrets instead of injecting them into the private pushed kernel script (which is also deleted from gateway disk immediately after `kaggle kernels push`).

## Reporting a Vulnerability

If you discover a security issue, please **do not** open a public issue with exploit details. Instead, open a private security advisory through GitHub's **Security → Advisories → Report a vulnerability** page on this repository.
