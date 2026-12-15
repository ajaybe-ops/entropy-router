"""Plot score distributions and calibrate the routing threshold.

Example:
    python -m eval.calibrate
    python -m eval.calibrate --plot eval/plots/scores.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from router.analyzer import ComplexityAnalyzer
from router.config import Settings

from .evaluate import DEFAULT_GOLDEN, load_golden, score_prompts, sweep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--plot", type=Path, default=Path("eval/plots/score_distribution.png"))
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    settings = Settings(_env_file=None)
    rows = load_golden(args.golden)
    analyzer = ComplexityAnalyzer.from_settings(settings)
    scored = score_prompts(analyzer, rows, settings.threshold)

    results = sweep(scored, settings=settings)
    # F1 is flat across a plateau on this set. Prefer the highest threshold on
    # that plateau: it protects quality by escalating borderline prompts while
    # preserving the same local-routing rate.
    best_f1 = max(
        results,
        key=lambda item: (item["f1"], item["threshold"]),
    )
    best_quality = max(
        (item for item in results if item["local_pct"] >= 60.0),
        key=lambda item: (item["routing_quality"], item["threshold"]),
        default=None,
    )

    simple_scores = [
        item.score for item in scored if item.row["label"] == "simple"
    ]
    complex_scores = [
        item.score for item in scored if item.row["label"] == "complex"
    ]

    print(f"simple  n={len(simple_scores):3d} "
          f"min={min(simple_scores):.3f} mean={sum(simple_scores)/len(simple_scores):.3f} "
          f"max={max(simple_scores):.3f}")
    print(f"complex n={len(complex_scores):3d} "
          f"min={min(complex_scores):.3f} mean={sum(complex_scores)/len(complex_scores):.3f} "
          f"max={max(complex_scores):.3f}")
    print(
        f"best F1: {best_f1['f1']:.4f} at {best_f1['threshold']:.2f} "
        f"({best_f1['local_pct']:.1f}% local)"
    )
    if best_quality:
        print(
            "best quality with >=60% local: "
            f"threshold {best_quality['threshold']:.2f}, "
            f"quality {best_quality['routing_quality'] * 100:.2f}%, "
            f"local {best_quality['local_pct']:.1f}%"
        )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "best_f1": best_f1,
                    "best_quality_at_60pct_local": best_quality,
                    "sweep": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if args.no_plot:
        return

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plot")
        return

    args.plot.parent.mkdir(parents=True, exist_ok=True)
    figure, (score_axis, curve_axis) = plt.subplots(
        1,
        2,
        figsize=(13, 5),
        gridspec_kw={"width_ratios": [1.4, 1]},
    )

    bins = [index / 20 for index in range(21)]
    score_axis.hist(
        simple_scores,
        bins=bins,
        alpha=0.65,
        label=f"simple (n={len(simple_scores)})",
        color="#1f9d55",
    )
    score_axis.hist(
        complex_scores,
        bins=bins,
        alpha=0.60,
        label=f"complex (n={len(complex_scores)})",
        color="#d94841",
    )
    score_axis.axvline(
        settings.threshold,
        color="black",
        linestyle="--",
        label=f"threshold {settings.threshold:.2f}",
    )
    score_axis.set_title("Complexity score distribution")
    score_axis.set_xlabel("score")
    score_axis.set_ylabel("prompts")
    score_axis.legend()

    thresholds = [item["threshold"] for item in results]
    curve_axis.plot(
        thresholds,
        [item["f1"] for item in results],
        label="complex F1",
        color="#3b6ea8",
    )
    curve_axis.plot(
        thresholds,
        [item["routing_quality"] for item in results],
        label="routing quality",
        color="#1f9d55",
    )
    curve_axis.plot(
        thresholds,
        [item["local_pct"] / 100 for item in results],
        label="local share",
        color="#d94841",
    )
    curve_axis.axhline(0.60, color="#d94841", linestyle=":", linewidth=1)
    curve_axis.axhline(0.95, color="#1f9d55", linestyle=":", linewidth=1)
    curve_axis.axvline(
        settings.threshold,
        color="black",
        linestyle="--",
        linewidth=1,
    )
    curve_axis.set_title("Threshold trade-off")
    curve_axis.set_xlabel("threshold")
    curve_axis.set_ylim(0, 1.02)
    curve_axis.legend(loc="lower left")

    figure.tight_layout()
    figure.savefig(args.plot, dpi=160)
    print(f"wrote {args.plot}")


if __name__ == "__main__":
    main()
