# Entropy Router

[![CI](https://github.com/ajaybe-ops/entropy-router/actions/workflows/ci.yml/badge.svg)](https://github.com/ajaybe-ops/entropy-router/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-1f9d55.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)

A production-oriented inference gateway that keeps inference spend under
control by routing each request to the cheapest model that can handle it.

```
Client -> FastAPI Gateway
  ├─ ComplexityAnalyzer  tiktoken entropy + length + cue regex
  ├─ Router              score >= 0.55 -> 70B API, otherwise local 8B
  │    ├─-> Ollama llama3.1:8b        (localhost:11434)
  │    └─-> Together/Fireworks/OpenAI 70B API
  └─ SQLite ledger       route, score, tokens, latency, cost, savings
```

The gateway speaks the OpenAI `/v1/chat/completions` protocol, so existing
clients can point at it by changing `base_url` only. Every response carries a
`routing` object explaining what happened and what it cost.

## Why this exists

At roughly **$0.90 per million tokens** for a 70B API and **$0 marginal cost**
for a local 8B model, a 60/40 local/API traffic split removes about 60% of
token spend. Routing is not a latency optimization bolted on later; it is the
unit-economics engine that lets the product survive.

The gateway records the 70B-equivalent cost of every local request. That makes
`estimated_cost_saved_usd` a real counterfactual, not a made-up percentage.

## Quick start (local)

Prerequisites: Python 3.11+, [Ollama](https://ollama.com) running with
`llama3.1:8b`, and an API key from Together, Fireworks, or OpenAI.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
ollama pull llama3.1:8b
cp .env.example .env          # then set API_KEY
uvicorn router.main:app --reload --port 8000
```

The gateway is now at `http://localhost:8000`. API docs are at `/docs`.

### Example request

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [
      {"role": "user", "content": "Prove that sqrt(2) is irrational, step-by-step."}
    ],
    "temperature": 0.2,
    "max_tokens": 512
  }'
```

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "..."},
      "finish_reason": "stop"
    }
  ],
  "usage": {"prompt_tokens": 21, "completion_tokens": 430, "total_tokens": 451},
  "routing": {
    "model_used": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "complexity_score": 0.7308,
    "reason": "high_complexity",
    "estimated_cost_usd": 0.0004059,
    "latency_ms": 1840,
    "route": "api",
    "decision": "api",
    "estimated_saved_usd": 0.0,
    "fallback": false,
    "shadow": false,
    "would_route": null,
    "tokens": {
      "entropy": 0.9752,
      "prompt": 21,
      "completion": 430,
      "reasoning_hits": 3,
      "simple_hits": 0
    }
  }
}
```

A simple prompt returns `model_used: "llama3.1:8b"`,
`estimated_cost_usd: 0.0`, and a positive `estimated_saved_usd`.

### Stats

```bash
curl http://localhost:8000/v1/stats
```

```json
{
  "total_requests": 1000,
  "routed_local": 604,
  "routed_api": 396,
  "local_pct": 60.4,
  "estimated_cost_saved_usd": 0.4312,
  "estimated_spend_usd": 0.2781,
  "baseline_cost_usd": 0.7093,
  "escalations": 7,
  "shadow_requests": 0,
  "error_count": 2,
  "avg_latency_ms": 912.4,
  "by_reason": {
    "low_complexity": 604,
    "high_complexity": 389,
    "local_failed_escalated": 7
  }
}
```

`local_pct` is a percentage in `0..100`. `estimated_spend_usd` is actual
estimated API spend; local inference is treated as zero marginal cost.
`baseline_cost_usd` is what every request would have cost on the 70B API.

## Configuration

All settings are environment variables and can live in `.env`. The important
ones:

| Variable | Default | Purpose |
| --- | --- | --- |
| `ROUTER_THRESHOLD` | `0.55` | `score >= threshold` routes to the 70B API |
| `ROUTER_SHADOW_MODE` | `false` | Execute all traffic locally, log the counterfactual route |
| `ROUTER_FALLBACK_ENABLED` | `true` | Escalate local failures to the 70B API |
| `ROUTER_LOCAL_ENABLED` | `true` | Set false to force API routing |
| `ROUTER_DB_PATH` | `data/router.db` | SQLite ledger path |
| `ROUTER_GATEWAY_API_KEY` | unset | Optional bearer auth for `/v1/*` |
| `ROUTER_LOG_LEVEL` | `INFO` | Python log level |
| `ROUTER_JSON_LOGS` | `false` | One JSON log object per line |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint |
| `OLLAMA_MODEL` | `llama3.1:8b` | Local model |
| `OLLAMA_TIMEOUT_SECONDS` | `120` | Local generation timeout |
| `API_BASE_URL` | `https://api.together.xyz/v1` | OpenAI-compatible API base |
| `API_KEY` | unset | Provider key; also accepts `TOGETHER_API_KEY`, `FIREWORKS_API_KEY`, `OPENAI_API_KEY` |
| `API_MODEL` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` | 70B model |
| `API_INPUT_COST_PER_1M_USD` | `0.90` | Input token price |
| `API_OUTPUT_COST_PER_1M_USD` | `0.90` | Output token price |
| `API_MAX_RETRIES` | `1` | Retries for 429/5xx/timeouts |
| `ROUTER_MAX_PROMPT_TOKENS` | `32000` | Reject oversized prompts with 413 |

Provider presets:

```dotenv
# Together
API_BASE_URL=https://api.together.xyz/v1
API_MODEL=meta-llama/Llama-3.3-70B-Instruct-Turbo

# Fireworks
API_BASE_URL=https://api.fireworks.ai/inference/v1
API_MODEL=accounts/fireworks/models/llama-v3p3-70b-instruct

# OpenAI
API_BASE_URL=https://api.openai.com/v1
API_MODEL=gpt-4.1
```

## Complexity scoring

`ComplexityAnalyzer.score(prompt)` returns:

```python
{
    "score": 0.7308,
    "entropy": 0.9752,
    "tokens": 19,
    "reasoning_hits": 3,
    "simple_hits": 0,
    "length_score": 0.038,
    "cue_score": 0.95,
}
```

- **Entropy** is Shannon entropy of the tiktoken (`cl100k_base`) token
  distribution, normalized by the maximum entropy for the observed sequence
  length. Repeated text scores low; all-distinct text scores high.
- **Length** is `min(tokens / 500, 1)`.
- **Cues** are case-insensitive regex matches. Reasoning cues include
  `prove`, `derive`, `analyze`, `compare`, `step-by-step`, `why`,
  `how does`, `root cause`, `code`, `implement`, `debug`, `architect`,
  `design`, `trade-off`, `optimize`, and related terms. Simple cues include
  greetings, `what is`, `who is`, `define`, `translate`, `summarize`, `list`,
  and `show me`.
- **Blend** is `0.35 * entropy + 0.25 * length + 0.40 * cues`.
  One strong reasoning cue is meaningful; simple cues are a penalty rather
  than a hard veto, because prompts such as "summarize the trade-offs" contain
  both.

Token counting is performed with tiktoken. If the BPE cache is unavailable
(for example, an air-gapped first boot), the analyzer falls back to a regex
tokenizer instead of failing requests.

## Routing and failure behavior

- `score < 0.55` -> local 8B.
- `score >= 0.55` -> 70B API.
- Local timeout/connection/model error -> one automatic escalation to the 70B
  API when `ROUTER_FALLBACK_ENABLED=true`. The response reports
  `reason: "local_failed_escalated"`, `decision: "local"`, `route: "api"`, and
  `fallback: true`.
- API requests retry on 429/5xx/timeouts with a small exponential backoff and
  respect `Retry-After`. Non-retryable 4xx responses fail immediately.
- If both providers fail, the gateway returns a 502/503/504 with an
  OpenAI-compatible error envelope and still writes an error row to the ledger.
- Provider credentials are never forwarded to clients or written to logs.
- Prompt and completion text are **not** stored in SQLite; only routing and
  token metadata are persisted.

`ROUTER_SHADOW_MODE=true` executes every request on the local 8B model while
logging `would_route` and `reason: "shadow_high_complexity"` (or
`shadow_low_complexity`). `/v1/stats` counts shadow traffic as local and reports
`shadow_requests`, so the counterfactual route can be compared before flipping
the threshold.

## Calibration and evaluation

The repository ships with **200 labelled prompts** (`eval/golden.jsonl`):
100 simple and 100 complex. Twenty of the complex prompts are flagged
`local_safe` — conceptual questions the 8B model is expected to answer well.
This gives a target mix of 120 local / 80 API, or **60% local**.

```bash
# Routing-quality report at the configured threshold
python -m eval.evaluate

# Sweep thresholds and choose the best F1 (ties prefer the safer, higher threshold)
python -m eval.evaluate --sweep

# Distribution charts + calibration summary
python -m eval.calibrate
```

Sample result at the default threshold:

```
threshold:              0.55
routing:                120 local / 80 API (60.0% local)
routing quality:        100.00%
simple routed local:    100.0%
complex routed API:     80.0%
complex F1:             0.8889 (precision 1.0000, recall 0.8000)
targets:                local>=60% PASS, quality>=95% PASS
economics:              saved $0.0285 on this set, $0.14/1k requests
```

`routing_quality` here is the percentage of prompts whose route matches the
golden expectation. It is deliberately not called answer quality. To measure
actual answer quality, run shadow mode against the real providers:

```bash
# Free plan: score all 200 prompts without calling a model
python -m eval.shadow

# Real local answers; 70B reference answers and LLM-as-judge scores
python -m eval.shadow --execute --judge --limit 25
```

The shadow report includes local answers, 70B reference answers, judge scores,
and a quality pass rate (`score >= 4`). Use a larger `--limit` once you are
satisfied with latency and spend. The judge is intentionally strict and uses
the 70B model only as an evaluator, not as a fallback for the shadow route.

> The checked-in calibration is generated from labelled expectations. Real
> quality still has to be measured on your traffic; that is what shadow mode
> is for.

## Docker Compose

```bash
cp .env.example .env          # set API_KEY
docker compose up --build
```

Compose starts:

1. `ollama` with a persistent model volume.
2. `ollama-init`, which pulls `llama3.1:8b` once.
3. `gateway`, built from the local `Dockerfile`, with a persistent
   `/data/router.db` volume.

The gateway is exposed on `http://localhost:8000`. For NVIDIA GPU inference,
uncomment the `deploy.resources` block on the `ollama` service. Docker on
Windows/macOS can run CPU-only but will be noticeably slower.

To use a different local model:

```bash
OLLAMA_MODEL=qwen2.5:7b docker compose up --build
```

and update the `ollama-init` command or pull the model manually.

## API surface

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/v1/chat/completions` | OpenAI-compatible completion with `routing` metadata |
| `GET` | `/v1/stats` | Aggregate routing, cost, latency, and error stats |
| `GET` | `/v1/models` | `auto`, local model, and configured API model |
| `GET` | `/v1/routing/recent?limit=20` | Recent decisions without prompt content |
| `GET` | `/health` | Local provider readiness, API configuration, policy |
| `GET` | `/healthz` | Lightweight container liveness probe |

Request bodies accept the usual OpenAI fields plus provider-specific extras.
`stream=true` is rejected with a clear 400 in this release; SSE is a post-v1
extension. `n > 1`, tools, seeds, stop sequences, and response formats are
accepted and forwarded where the provider supports them.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

The suite covers analyzer signals, threshold behavior, shadow mode, SQLite
aggregation, OpenAI response shape, API/local routing, fallback escalation,
auth, prompt limits, and error envelopes.

## Layout

```
entropy-router/
├── router/
│   ├── main.py              FastAPI app and OpenAI-compatible endpoint
│   ├── analyzer.py          ComplexityAnalyzer (entropy + length + cues)
│   ├── router.py            threshold / shadow / local-disabled decisions
│   ├── providers/
│   │   ├── local.py         Ollama /api/chat client
│   │   └── api.py           OpenAI-compatible 70B client with retries
│   ├── db.py                SQLite routing ledger (WAL)
│   ├── costs.py             token-based cost estimates
│   ├── config.py            pydantic-settings
│   └── observability.py     JSON / text logging
├── eval/
│   ├── golden.jsonl         200 labelled prompts
│   ├── seed_golden.py       deterministic golden-set builder
│   ├── evaluate.py          routing-quality report and threshold sweep
│   ├── calibrate.py         distributions and threshold trade-off plot
│   └── shadow.py            shadow execution + optional LLM-as-judge
├── tests/
├── Dockerfile
└── docker-compose.yml
```

## Production notes and limits

- **Ledger durability:** one SQLite connection per process with WAL. For
  multi-node deployments, replace the ledger with Postgres; SQLite is ideal for
  a single gateway instance or a shared volume.
- **Latency budget:** analysis is deterministic and well under 10 ms for typical
  prompts; routing never calls a model.
- **Quality guardrail:** use shadow mode plus the judge before lowering the
  threshold. A higher threshold is the safe default because a complex prompt on
  an 8B model is a quality risk, while a simple prompt on the 70B API is only a
  cost risk.
- **Hardware cost:** local inference is treated as $0 marginal cost. Include
  GPU amortization in your own unit-economics model if you want fully loaded
  savings; the API-counterfactual figure remains the right routing comparison.
- **Not yet implemented (post-v1):** streaming SSE, Redis semantic cache,
  embedding classifier, per-user budgets, and confidence-based escalation.
  The provider and router interfaces leave room for each.

## Contributing

Bug reports, routing-quality results, and pull requests are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md) for setup and review expectations. Report
security issues privately via [SECURITY.md](SECURITY.md).

## License

MIT. See [LICENSE](LICENSE).
