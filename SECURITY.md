# Security

## Reporting a vulnerability

Please do not open a public issue for security problems. Report them privately
through GitHub Security Advisories:

https://github.com/ajaybe-ops/entropy-router/security/advisories/new

Include reproduction steps, affected versions, and any relevant logs with
secrets removed.

## Operational guidance

- Never commit `.env` or provider API keys.
- Put the gateway behind TLS and authentication outside local development.
- Set `ROUTER_GATEWAY_API_KEY` when exposing `/v1/*` beyond localhost.
- Rotate provider keys if they may have appeared in logs or shell history.
- Prompt text is not stored in the SQLite ledger; routing metadata is.
