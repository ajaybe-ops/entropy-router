"""Shadow-mode evaluation and optional LLM-as-judge.

Default run is a free, offline plan: score every golden prompt and record what
the production router *would* do while assuming all execution goes to the 8B.

To execute the shadow run against real providers:

    python -m eval.shadow --execute --limit 25
    python -m eval.shadow --execute --judge --limit 25

``--judge`` compares each local answer with a 70B reference answer and asks the
70B model for a 1..5 quality score.  This is the check that local routing did
not silently trade away answer quality.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path
from typing import Any

from router.analyzer import ComplexityAnalyzer
from router.config import Settings
from router.providers.api import APIProvider
from router.providers.base import ProviderError
from router.providers.local import OllamaProvider
from router.router import Router

from .evaluate import DEFAULT_GOLDEN, load_golden

DEFAULT_OUTPUT = Path(__file__).with_name("shadow_results.jsonl")
JUDGE_PATTERN = re.compile(r"\{.*\}", re.DOTALL)


async def judge_answers(
    api: APIProvider,
    prompt: str,
    candidate: str,
    reference: str,
) -> dict[str, Any]:
    judge_prompt = f"""You are a strict evaluator for an LLM inference system.
Compare the candidate answer to the reference answer for the user prompt.
Score correctness, completeness, and instruction-following from 1 to 5.
Return ONLY compact JSON: {{"score": <1-5>, "reason": "<one sentence>"}}

USER PROMPT:
{prompt}

REFERENCE ANSWER:
{reference[:6000]}

CANDIDATE ANSWER:
{candidate[:6000]}
"""
    result = await api.complete(
        [{"role": "user", "content": judge_prompt}],
        {"temperature": 0.0, "max_tokens": 180},
    )
    match = JUDGE_PATTERN.search(result.content)
    if not match:
        return {"score": 0, "reason": "judge returned non-JSON output"}
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"score": 0, "reason": "judge returned invalid JSON"}
    score = int(parsed.get("score", 0))
    return {
        "score": max(0, min(5, score)),
        "reason": str(parsed.get("reason", ""))[:500],
    }


async def run(args: argparse.Namespace) -> None:
    settings = Settings()
    rows = load_golden(args.golden)
    if args.limit:
        rows = rows[: args.limit]

    analyzer = ComplexityAnalyzer.from_settings(settings)
    shadow_router = Router(
        threshold=settings.threshold,
        local_enabled=True,
        shadow_mode=True,
    )

    needs_api = args.api_baseline or args.judge
    if needs_api and not settings.api_configured:
        raise SystemExit("API key is required for --api-baseline or --judge")

    local = OllamaProvider(settings) if args.execute else None
    api = APIProvider(settings) if needs_api else None

    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    try:
        with output.open("w", encoding="utf-8", newline="\n") as handle:
            for index, row in enumerate(rows, start=1):
                prompt = str(row["prompt"])
                analysis = analyzer.score(prompt)
                decision = shadow_router.decide(analysis["score"])
                record: dict[str, Any] = {
                    "id": row["id"],
                    "label": row["label"],
                    "expected_route": row["expected_route"],
                    "complexity_score": analysis["score"],
                    "entropy": analysis["entropy"],
                    "tokens": analysis["tokens"],
                    "shadow_route": decision.route,
                    "would_route": decision.would_route,
                    "reason": decision.reason,
                    "local_ok_label": bool(row.get("local_safe", False)),
                }

                if local is not None:
                    try:
                        local_result = await local.complete(
                            [{"role": "user", "content": prompt}],
                            {"temperature": 0.2, "max_tokens": 512},
                        )
                        record["local_answer"] = local_result.content
                        record["local_model"] = local_result.model

                        if api is not None:
                            api_result = await api.complete(
                                [{"role": "user", "content": prompt}],
                                {"temperature": 0.2, "max_tokens": 512},
                            )
                            record["api_answer"] = api_result.content
                            record["api_model"] = api_result.model
                            if args.judge:
                                record["judge"] = await judge_answers(
                                    api,
                                    prompt,
                                    local_result.content,
                                    api_result.content,
                                )
                                record["quality_pass"] = (
                                    record["judge"]["score"] >= 4
                                )
                    except ProviderError as exc:
                        record["error"] = exc.message
                        record["quality_pass"] = False

                results.append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                if args.execute:
                    print(f"[{index}/{len(rows)}] {row['id']} -> {decision.route}")
    finally:
        if local is not None:
            await local.aclose()
        if api is not None:
            await api.aclose()

    judged = [item for item in results if "judge" in item]
    would_api = sum(item["would_route"] == "api" for item in results)
    summary = {
        "prompts": len(results),
        "would_route_local": len(results) - would_api,
        "would_route_api": would_api,
        "would_local_pct": round(
            (len(results) - would_api) / len(results) * 100.0,
            2,
        )
        if results
        else 0.0,
        "judged": len(judged),
        "quality_pass_pct": round(
            sum(item.get("quality_pass", False) for item in judged) / len(judged) * 100.0,
            2,
        )
        if judged
        else None,
        "average_judge_score": round(
            sum(item["judge"]["score"] for item in judged) / len(judged),
            2,
        )
        if judged
        else None,
        "output": str(output),
    }
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="call the local provider (otherwise only produce a plan)",
    )
    parser.add_argument(
        "--api-baseline",
        action="store_true",
        help="also call the 70B API for a reference answer",
    )
    parser.add_argument(
        "--judge",
        action="store_true",
        help="ask the 70B API to score local answers against API answers",
    )
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if (args.api_baseline or args.judge) and not args.execute:
        parser.error("--api-baseline and --judge require --execute")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
