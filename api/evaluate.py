"""Run FID/IS evaluation and speed measurements by hand.

    python -m api.evaluate download-weights         # once; explicit download, SHA-256 checked
    python -m api.evaluate smoke vae ddpm           # 64 images each: proves the pipeline, nothing else
    python -m api.evaluate run vae ddpm --device mps --fid-bootstrap 500
    python -m api.evaluate timing vae ddpm --device cpu
    python -m api.evaluate persist <result.json>    # shows what would be written
    python -m api.evaluate persist <result.json> --yes

Only ``persist --yes`` contacts the database. Results go to artifacts/evaluations/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from api import evaluation
from api.evaluation import EvaluationError
from api.model_registry import FAMILIES, REPO_ROOT, LoadedModel, _build, read_checkpoint_bytes


def load_local_model(family: str, checkpoint: Path) -> LoadedModel:
    """A checkpoint from disk, without a database lookup (``persist`` verifies the run)."""
    try:
        data, sha256 = read_checkpoint_bytes(checkpoint)
        nets, config, schedule = _build(family, data)
    except Exception as exc:
        raise EvaluationError(f"cannot load the {family} checkpoint ({type(exc).__name__})") from None
    return LoadedModel(family, None, sha256, nets, config, schedule)


def _checkpoint(family: str, override: Optional[Path]) -> Path:
    if override:
        return override
    raw = os.environ.get(f"GENSTUDIO_{family.upper()}_CHECKPOINT", "").strip()
    path = Path(raw) if raw else REPO_ROOT / "artifacts" / f"mnist_{family}" / "full" / "best.pt"
    return path if path.is_absolute() else REPO_ROOT / path


def _models(args) -> list:
    return [
        load_local_model(f, _checkpoint(f, getattr(args, f"{f}_checkpoint")))
        for f in dict.fromkeys(args.families)
    ]


def download_weights(path: Path) -> None:
    if path.is_file():
        evaluation.verify_weights(path)
        print(f"already present and verified: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with urllib.request.urlopen(evaluation.WEIGHTS_URL, timeout=60) as response, open(partial, "wb") as out:
        while block := response.read(1 << 20):
            out.write(block)
    if hashlib.sha256(partial.read_bytes()).hexdigest() != evaluation.WEIGHTS_SHA256:
        partial.unlink()
        raise EvaluationError("the download does not match the pinned SHA-256")
    os.replace(partial, path)
    print(f"downloaded and verified: {path}")


def _peak_memory_gb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1e9 if sys.platform == "darwin" else 1e6)


def _evaluate(args, settings: evaluation.Settings) -> None:
    started = time.perf_counter()
    records = evaluation.run_evaluation(
        _models(args), settings,
        check=evaluation.make_check(args.max_seconds),
        progress=lambda message: print(message, file=sys.stderr, flush=True),
    )
    label = "SMOKE ONLY - not a model quality result" if settings.smoke else (
        "canonical protocol" if records[0]["canonical"] else "NON-CANONICAL protocol"
    )
    print(f"== {label} ==")
    for record in records:
        m = record["metrics"]
        print(json.dumps({
            "family": record["model"]["family"], "sampler": record["sampler"]["label"],
            "n": settings.n_samples, "fid": m["fid"], "inception_score": m["inception_score"],
            "reference_inception_score": m["reference_inception_score"],
            "seconds": {k: round(v, 2) for k, v in record["seconds"].items()},
        }, indent=2))
    print(f"wall {time.perf_counter() - started:.1f}s, peak process memory {_peak_memory_gb():.2f} GB")
    print(f"files: {evaluation.RESULTS_DIR}/<newest folder>/result_<family>.json")


def _cross_check(args) -> None:
    """Smoke images through ``torch_fidelity.calculate_metrics`` itself, on CPU."""
    import torch
    import torch_fidelity

    class Images(torch.utils.data.Dataset):
        def __init__(self, data):
            self.data = data

        def __len__(self):
            return len(self.data)

        def __getitem__(self, i):
            return self.data[i]

    settings = evaluation.Settings(n_samples=args.n, smoke=True, generation_batch=32, feature_batch=32)
    reference = evaluation.reference_images(
        evaluation.load_test_dataset(), evaluation.select_reference_indices(args.n)
    )
    extractor = evaluation.load_extractor("cpu")
    for model in _models(args):
        images = evaluation.to_uint8_rgb(evaluation.generate_images(model, settings, lambda: None))
        official = torch_fidelity.calculate_metrics(
            input1=Images(images), input2=Images(reference), cuda=False, fid=True, isc=True,
            batch_size=32, cache=False, verbose=False, save_cpu_ram=True,
            feature_extractor_weights_path=str(evaluation.weights_path()),
        )
        pool, logits = evaluation.extract_features(extractor, images, 32, "cpu", lambda: None)
        ref_pool, _ = evaluation.extract_features(extractor, reference, 32, "cpu", lambda: None)
        print(json.dumps({
            "family": model.family,
            "calculate_metrics": {"fid": official["frechet_inception_distance"],
                                  "isc": official["inception_score_mean"]},
            "this_module": {"fid": evaluation.compute_fid(pool, ref_pool),
                            "isc": evaluation.compute_isc(logits)[0]},
        }))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download-weights")

    def models(name):
        sub = commands.add_parser(name)
        sub.add_argument("families", nargs="+", choices=FAMILIES)
        sub.add_argument("--vae-checkpoint", type=Path)
        sub.add_argument("--ddpm-checkpoint", type=Path)
        sub.add_argument("--max-seconds", type=float, help="abort (cooperatively) after this long")
        return sub

    for name, n, batch in (("smoke", 64, 32), ("run", evaluation.CANONICAL_N, 250)):
        sub = models(name)
        sub.add_argument("--n", type=int, default=n, help="generated AND reference images")
        sub.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu", help="features")
        sub.add_argument("--generation-device", choices=["cpu", "mps", "cuda"], default="cpu")
        sub.add_argument("--generation-batch", type=int, default=batch)
        sub.add_argument("--feature-batch", type=int, default=32 if name == "smoke" else 50)
        sub.add_argument("--bootstrap", type=int, default=50 if name == "smoke" else 1000)
        sub.add_argument("--fid-bootstrap", type=int, default=0)
    models("cross-check").add_argument("--n", type=int, default=64)
    timing = models("timing")
    timing.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    timing.add_argument("--mode", choices=["batch", "per_image"], default="batch")
    timing.add_argument("--images", type=int, default=64)
    timing.add_argument("--repeats", type=int, default=7)
    timing.add_argument("--warmup", type=int, default=2)

    persist = commands.add_parser("persist")
    persist.add_argument("result", type=Path)
    persist.add_argument("--timing", type=Path, help="attach a timing file for the same checkpoint")
    persist.add_argument("--yes", action="store_true", help="actually write to the database")
    return parser


def main(argv: Optional[list] = None) -> None:
    args = _parser().parse_args(argv)
    try:
        if args.command == "download-weights":
            download_weights(evaluation.weights_path())
        elif args.command in ("smoke", "run"):
            _evaluate(args, evaluation.Settings(
                n_samples=args.n, smoke=args.command == "smoke",
                generation_batch=args.generation_batch, feature_batch=args.feature_batch,
                bootstrap=args.bootstrap, fid_bootstrap=args.fid_bootstrap,
                generation_device=args.generation_device, feature_device=args.device,
            ))
        elif args.command == "cross-check":
            _cross_check(args)
        elif args.command == "timing":
            from api.benchmark import run_benchmark

            report = run_benchmark(
                _models(args), n_images=args.images, repeats=args.repeats, warmup=args.warmup,
                device=args.device, mode=args.mode, check=evaluation.make_check(args.max_seconds),
            )
            evaluation.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            path = evaluation.RESULTS_DIR / f"timing_{args.device}_{args.mode}_{stamp}.json"
            path.write_text(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2))
            print(f"saved: {path}")
        else:
            record = json.loads(args.result.read_text())
            timing = json.loads(args.timing.read_text()) if args.timing else None
            evaluation.validate_for_persistence(record)
            if not args.yes:
                print(json.dumps({k: record[k] for k in ("evaluation_id", "model", "sampler", "canonical", "metrics")},
                                 indent=2))
                print("nothing written; repeat with --yes to persist")
                return
            from api import db  # loads .env

            print(json.dumps(evaluation.persist_record(record, db, timing)))
    except EvaluationError as exc:
        raise SystemExit(str(exc))
    except Exception as exc:  # no URLs or credentials in the message
        if args.command != "persist":
            raise
        raise SystemExit(f"persistence failed ({type(exc).__name__}, code={getattr(exc, 'code', None)})")


if __name__ == "__main__":
    main()
