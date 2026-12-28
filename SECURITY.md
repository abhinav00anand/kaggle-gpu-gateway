# Security Policy

## Important Warning About `/serverless`

The `POST /serverless` endpoint (and the `run_python` MCP tool) executes arbitrary Python code inside the Kaggle worker container. It is designed strictly for **personal, single-user use** behind strong secret authentication.

### Required Precautions

- Generate **two distinct, high-entropy secrets** for `API_TOKEN` and `WORKER_TOKEN` (at least 24 random bytes recommended, e.g. `openssl rand -hex 24`).
- Never commit `.env`, `KAGGLE_API_TOKEN`, `API_TOKEN`, or `WORKER_TOKEN` to version control.
- Rotate `API_TOKEN`, `WORKER_TOKEN`, and `KAGGLE_API_TOKEN` immediately if they are ever exposed in logs, screenshots, or chat history.
- Keep your pushed Kaggle worker kernel **private** (`"is_private": true`), because the bundler injects `GATEWAY_URL` and `WORKER_TOKEN` defaults into the pushed script.
- `worker/executor.py` strips `WORKER_TOKEN` and `PINGGY_TOKEN` from subprocess environments, but you should still avoid storing unrelated personal credentials inside the worker runtime.

## Reporting a Vulnerability

If you discover a security issue, please **do not** open a public issue with exploit details. Instead, open a private security advisory through GitHub's **Security → Advisories → Report a vulnerability** page on this repository.
