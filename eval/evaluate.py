"""Offline routing evaluation against the labelled golden set.

This measures routing quality against the golden expectations and the local
routing rate.  Answer quality is measured separately by ``eval/shadow.py``
using an LLM judge; keeping the two measurements separate prevents a routing
metric from being mistaken for a model-quality metric.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from router.analyzer import ComplexityAnalyzer
from router.config import Settings
from router.costs import estimate_api_cost

DEFAULT_GOLDEN = Path(__file__).with_name("golden.jsonl")


@dataclass(frozen=True, slots=True)
class ScoredPrompt:
    row: dict[str, Any]
    score: float
    tokens: int
    entropy: float
    route: str

    @property
    def expected_route(self) -> str:
        return str(self.row["expected_route"])


def load_golden(path: Path = DEFAULT_GOLDEN) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            required = {"id", "prompt", "label", "expected_route"}
            missing = required - row.keys()
            if missing:
                raise ValueError(
                    f"{path}:{line_number}: missing fields {sorted(missing)}"
                )
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: golden set is empty")
    return rows


def score_prompts(
    analyzer: ComplexityAnalyzer,
    rows: list[dict[str, Any]],
    threshold: float,
) -> list[ScoredPrompt]:
    scored: list[ScoredPrompt] = []
    for row in rows:
        analysis = analyzer.score(str(row["prompt"]))
        scored.append(
            ScoredPrompt(
                row=row,
                score=float(analysis["score"]),
                tokens=int(analysis["tokens"]),
                entropy=float(analysis["entropy"]),
                route="api" if analysis["score"] >= threshold else "local",
            )
        )
    return scored


def metrics(
    scored: list[ScoredPrompt],
    *,
    threshold: float,
    settings: Settings,
    completion_tokens: int = 256,
) -> dict[str, Any]:
    total = len(scored)
    routed_local = sum(item.route == "local" for item in scored)
    routed_api = total - routed_local
    expected_local = sum(item.expected_route == "local" for item in scored)
    matches = sum(item.route == item.expected_route for item in scored)

    true_positive = sum(
        item.route == "api" and item.row["label"] == "complex" for item in scored
    )
    false_positive = sum(
        item.route == "api" and item.row["label"] == "simple" for item in scored
    )
    false_negative = sum(
        item.route == "local" and item.row["label"] == "complex" for item in scored
    )
    true_negative = total - true_positive - false_positive - false_negative

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    baseline_cost = 0.0
    actual_cost = 0.0
    for item in scored:
        cost = estimate_api_cost(
            prompt_tokens=item.tokens,
            completion_tokens=completion_tokens,
            settings=settings,
        ).total_usd
        baseline_cost += cost
        if item.route == "api":
            actual_cost += cost
    saved = baseline_cost - actual_cost
    scale = 1000.0 / total

    simple = [item for item in scored if item.row["label"] == "simple"]
    complex_items = [item for item in scored if item.row["label"] == "complex"]

    mismatches = [
        {
            "id": item.row["id"],
            "label": item.row["label"],
            "expected_route": item.expected_route,
            "route": item.route,
            "score": item.score,
            "prompt": str(item.row["prompt"])[:160],
        }
        for item in scored
        if item.route != item.expected_route
    ]

    return {
        "threshold": threshold,
        "total_prompts": total,
        "routed_local": routed_local,
        "routed_api": routed_api,
        "local_pct": round(routed_local / total * 100.0, 2),
        "expected_local": expected_local,
        "expected_local_pct": round(expected_local / total * 100.0, 2),
        "routing_quality": round(matches / total, 4),
        "meets_local_target": routed_local / total >= 0.60,
        "meets_quality_target": matches / total >= 0.95,
        "complex_classification": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "confusion": {
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "true_negative": true_negative,
            },
        },
        "simple_local_pct": round(
            sum(item.route == "local" for item in simple) / len(simple) * 100.0,
            2,
        )
        if simple
        else 0.0,
        "complex_api_pct": round(
            sum(item.route == "api" for item in complex_items) / len(complex_items)
            * 100.0,
            2,
        )
        if complex_items
        else 0.0,
        "score_summary": {
            "simple": _score_stats(simple),
            "complex": _score_stats(complex_items),
        },
        "economics": {
            "assumed_completion_tokens": completion_tokens,
            "baseline_api_cost_usd": round(baseline_cost, 6),
            "actual_cost_usd": round(actual_cost, 6),
            "estimated_saved_usd": round(saved, 6),
            "saved_pct": round(saved / baseline_cost * 100.0, 2) if baseline_cost else 0.0,
            "saved_usd_per_1k_requests": round(saved * scale, 4),
        },
        "mismatches": mismatches,
    }


def _score_stats(items: list[ScoredPrompt]) -> dict[str, float]:
    if not items:
        return {"min": 0.0, "mean": 0.0, "max": 0.0}
    values = [item.score for item in items]
    return {
        "min": round(min(values), 4),
        "mean": round(sum(values) / len(values), 4),
        "max": round(max(values), 4),
    }


def sweep(
    scored: list[ScoredPrompt],
    *,
    settings: Settings,
    start: float = 0.30,
    stop: float = 0.80,
    step: float = 0.01,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    threshold = start
    while threshold <= stop + 1e-9:
        routed = [
            ScoredPrompt(
                row=item.row,
                score=item.score,
                tokens=item.tokens,
                entropy=item.entropy,
                route="api" if item.score >= threshold else "local",
            )
            for item in scored
        ]
        report = metrics(routed, threshold=threshold, settings=settings)
        results.append(
            {
                "threshold": round(threshold, 2),
                "local_pct": report["local_pct"],
                "routing_quality": report["routing_quality"],
                "f1": report["complex_classification"]["f1"],
                "precision": report["complex_classification"]["precision"],
                "recall": report["complex_classification"]["recall"],
            }
        )
        threshold += step
    return results


def _print_report(report: dict[str, Any]) -> None:
    print(f"threshold:              {report['threshold']:.2f}")
    print(
        f"routing:                {report['routed_local']} local / "
        f"{report['routed_api']} API "
        f"({report['local_pct']:.1f}% local)"
    )
    print(f"routing quality:        {report['routing_quality'] * 100:.2f}%")
    print(f"simple routed local:    {report['simple_local_pct']:.1f}%")
    print(f"complex routed API:     {report['complex_api_pct']:.1f}%")
    confusion = report["complex_classification"]
    print(
        "complex F1:             "
        f"{confusion['f1']:.4f} "
        f"(precision {confusion['precision']:.4f}, recall {confusion['recall']:.4f})"
    )
    print(
        "targets:                "
        f"local>=60% {'PASS' if report['meets_local_target'] else 'FAIL'}, "
        f"quality>=95% {'PASS' if report['meets_quality_target'] else 'FAIL'}"
    )
    economics = report["economics"]
    print(
        "economics:              "
        f"saved ${economics['estimated_saved_usd']:.4f} on this set, "
        f"${economics['saved_usd_per_1k_requests']:.2f}/1k requests"
    )
    if report["mismatches"]:
        print("mismatches:")
        for item in report["mismatches"]:
            print(
                f"  {item['id']} score={item['score']:.4f} "
                f"expected={item['expected_route']} got={item['route']} "
                f"{item['prompt']!r}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--sweep", action="store_true", help="sweep thresholds")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--completion-tokens", type=int, default=256)
    args = parser.parse_args()

    settings = Settings(_env_file=None)
    threshold = settings.threshold if args.threshold is None else args.threshold
    rows = load_golden(args.golden)
    analyzer = ComplexityAnalyzer.from_settings(settings)
    scored = score_prompts(analyzer, rows, threshold)

    if args.sweep:
        results = sweep(scored, settings=settings)
        best_f1 = max(
            results,
            key=lambda item: (item["f1"], item["threshold"]),
        )
        payload = {"best_f1": best_f1, "sweep": results}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print("threshold  local%  quality  precision  recall     F1")
            for item in results:
                marker = " *" if item["threshold"] == best_f1["threshold"] else ""
                print(
                    f"{item['threshold']:>9.2f} "
                    f"{item['local_pct']:>7.1f} "
                    f"{item['routing_quality'] * 100:>8.2f} "
                    f"{item['precision']:>10.4f} "
                    f"{item['recall']:>7.4f} "
                    f"{item['f1']:>6.4f}{marker}"
                )
            print(
                f"\nbest F1: {best_f1['f1']:.4f} at threshold "
                f"{best_f1['threshold']:.2f} "
                f"({best_f1['local_pct']:.1f}% local)"
            )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return

    report = metrics(
        scored,
        threshold=threshold,
        settings=settings,
        completion_tokens=args.completion_tokens,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_report(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
