"""Presentation of persisted /metrics values; no measurement or API calls."""
from __future__ import annotations


def _metric(metric: dict) -> str:
    if metric.get("status") != "evaluated" or metric.get("value") is None:
        return "Not evaluated"
    text = f"{metric['value']:.4f}"
    low, high = metric.get("ci_low"), metric.get("ci_high")
    if low is not None and high is not None:
        text += f" [{low:.4f}, {high:.4f}]"
    return text


def comparison_rows(runs: list[dict]) -> list[dict]:
    """Only served runs, using stored scores and their matched protocol."""
    rows = []
    for run in sorted(runs, key=lambda item: item["model_family"], reverse=True):
        if not run.get("configured_for_serving"):
            continue
        source = run.get("evaluation") or {}
        rows.append({
            "Model": run["model_family"].upper(),
            "Run": run["run_id"],
            "Sampler": (source.get("sampler") or {}).get("label", "Protocol unavailable"),
            "Generated / real": (
                f"{source['n_generated']} / {source['n_reference']}"
                if source else "Unknown"
            ),
            "FID ↓ [95% interval]": _metric(run.get("fid") or {}),
            "IS [95% interval]": _metric(run.get("inception_score") or {}),
        })
    return rows


def timing_rows(runs: list[dict]) -> list[dict]:
    """Expose measurement conditions; these are local benchmarks, not HTTP latency."""
    rows = []
    for run in runs:
        if not run.get("configured_for_serving"):
            continue
        timing = (run.get("evaluation") or {}).get("timing") or {}
        conditions = timing.get("conditions") or {}
        measurement = (timing.get("model") or {}).get("generation_plus_png")
        if not measurement:
            continue
        rows.append({
            "Model": run["model_family"].upper(),
            "Platform / device": f"{conditions.get('platform', 'unknown')} / {conditions.get('device', 'unknown')}",
            "Mode": conditions.get("mode", "unknown"),
            "Images / trial": conditions.get("n_images", "unknown"),
            "Trials / warmups": f"{conditions.get('repeats', 'unknown')} / {conditions.get('warmup', 'unknown')}",
            "Generation + PNG ms/image": f"{measurement['ms_per_image']:.3f}",
            "Images/second": f"{measurement['images_per_second']:.3f}",
        })
    return rows
