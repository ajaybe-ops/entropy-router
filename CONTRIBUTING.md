# Contributing

Thanks for taking a look at Entropy Router. The project is small on purpose:
deterministic routing, two providers, and a cost ledger.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

Run the checks:

```bash
ruff check .
pytest -q
python -m eval.evaluate
python -m eval.calibrate
```

The test suite uses injected fake providers and mocked HTTP transports; it
does not require Ollama or a paid API key.

## Pull requests

- Keep the routing contract stable: `score >= threshold` goes to the 70B API.
- Add a test for behavior changes, especially fallback and cost accounting.
- Do not commit `.env`, API keys, generated SQLite databases, or model files.
- Update the README when configuration or the API contract changes.
- Run `ruff check .` and `pytest -q` before opening a PR.

## Evaluation changes

If you change the analyzer or threshold, include before/after output from:

```bash
python -m eval.evaluate
python -m eval.calibrate --no-plot
```

Quality claims should be backed by `eval/shadow.py --execute --judge`, not by
routing-label accuracy alone.
