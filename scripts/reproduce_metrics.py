"""Export/recompute final model FID/IS from cached Inception outputs; no network/DB.

Export is explicit and reads the already-completed 10,000-image evaluation.
Reproduction recomputes the point estimates using torch-fidelity. It does NOT
regenerate images, re-extract features, or reproduce bootstrap intervals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("vae", "ddpm")
N = 10_000
DIM = 2048


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def packed_statistics(features: np.ndarray) -> dict:
    from torch_fidelity.metric_fid import fid_features_to_statistics
    if features.shape != (N, DIM) or features.dtype != np.float32 or not np.isfinite(features).all():
        raise ValueError("expected 10,000 finite float32 Inception-2048 feature rows")
    stats = fid_features_to_statistics(torch.from_numpy(features))
    return {"mu": stats["mu"], "sigma_lower": stats["sigma"][np.tril_indices(DIM)]}


def unpack_statistics(arrays) -> dict:
    mu, lower = arrays["mu"], arrays["sigma_lower"]
    if mu.shape != (DIM,) or lower.shape != (DIM * (DIM + 1) // 2,):
        raise ValueError("invalid packed covariance dimensions")
    if not np.isfinite(mu).all() or not np.isfinite(lower).all():
        raise ValueError("non-finite FID statistics")
    sigma = np.zeros((DIM, DIM), dtype=lower.dtype)
    indices = np.tril_indices(DIM)
    sigma[indices] = lower
    sigma[(indices[1], indices[0])] = lower
    return {"mu": mu, "sigma": sigma}


def check_record(record: dict, family: str) -> None:
    if record.get("smoke") is not False or record.get("canonical") is not True:
        raise ValueError("only final canonical evaluations may be exported")
    if record["model"]["family"] != family:
        raise ValueError("wrong model family")
    protocol = record["protocol"]
    if protocol["generation"]["n"] != N or protocol["reference"]["n"] != N:
        raise ValueError("expected the final 10,000-image protocol")
    if sha256(ROOT / "models" / family / "best.pt") != record["model"]["checkpoint_sha256"]:
        raise ValueError("evaluation checkpoint differs from committed checkpoint")


def source_for_family(source: Path, family: str, ddpm_source: Path | None = None) -> Path:
    """Keep an unchanged VAE evaluation while replacing only the DDPM result."""
    if family not in FAMILIES:
        raise ValueError("unknown model family")
    return ddpm_source if family == "ddpm" and ddpm_source is not None else source


def export_evidence(source: Path, output: Path, ddpm_source: Path | None = None) -> None:
    if output.exists():
        raise ValueError(f"refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".metric-export-", dir=output.parent))
    try:
        entries = {}
        comparison_keys = []
        for family in FAMILIES:
            selected_source = source_for_family(source, family, ddpm_source)
            record = json.loads((selected_source / f"result_{family}.json").read_text())
            check_record(record, family)
            comparison_keys.append(record["comparison_key"])
            cache = selected_source / f"features_{family}.npz"
            with np.load(cache, allow_pickle=False) as features:
                logits = features["logits"]
                if logits.shape != (N, 1008) or logits.dtype != np.float32 or not np.isfinite(logits).all():
                    raise ValueError("expected 10,000 finite unbiased Inception logits")
                reference = packed_statistics(features["reference_pool"])
                generated = packed_statistics(features["pool"])
                np.savez_compressed(temporary / f"{family}.npz", **generated, logits=logits)
                # Retain each extraction exactly. The protocol/reference pixels
                # must match, but floating-point feature values can vary by run.
                np.savez_compressed(temporary / f"reference_{family}.npz", **reference)
            (temporary / f"result_{family}.json").write_text(json.dumps(record, indent=2) + "\n")
            entries[family] = {"source_cache_sha256": sha256(cache),
                               "checkpoint_sha256": record["model"]["checkpoint_sha256"],
                               "reference_file": f"reference_{family}.npz"}
        if len(set(comparison_keys)) != 1:
            raise ValueError("the VAE and DDPM evaluation protocols are not comparable")
        files = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in temporary.iterdir()}
        if any(item["bytes"] >= 95_000_000 for item in files.values()):
            raise ValueError("evidence file exceeds safe ordinary Git file size; do not commit it")
        manifest = {"schema": "genstudio.metric-evidence/2", "scope": "point metrics from cached features",
                    "n": N, "fid_dim": DIM, "families": entries, "files": files,
                    "versions": {"torch-fidelity": "0.4.0", "numpy": "1.26.4", "torch": "2.4.1"}}
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.rename(output)
        print(f"Exported {output}; total {sum(v['bytes'] for v in files.values()) / 1e6:.1f} MB")
        print("This is reproducible metric evidence, not a new evaluation or transcript.")
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def verify_files(directory: Path, manifest: dict) -> None:
    for name, details in manifest["files"].items():
        if Path(name).name != name:
            raise ValueError("invalid evidence filename")
        path = directory / name
        if path.stat().st_size != details["bytes"] or sha256(path) != details["sha256"]:
            raise ValueError(f"evidence hash/size mismatch: {name}")


def reproduce(directory: Path) -> None:
    import importlib.metadata
    from torch_fidelity.metric_fid import fid_statistics_to_metric
    from torch_fidelity.metric_isc import isc_features_to_metric
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["schema"] not in ("genstudio.metric-evidence/1", "genstudio.metric-evidence/2"):
        raise ValueError("unknown evidence schema")
    for package, expected in manifest["versions"].items():
        actual = importlib.metadata.version(package).split("+")[0]
        if actual != expected:
            raise ValueError(f"{package}: expected {expected}, found {actual}")
    verify_files(directory, manifest)
    torch.set_num_threads(4)
    comparisons = []
    for family in FAMILIES:
        record = json.loads((directory / f"result_{family}.json").read_text())
        check_record(record, family)
        comparisons.append(record["comparison_key"])
        reference_file = manifest["families"][family].get("reference_file", "reference.npz")
        if Path(reference_file).name != reference_file or reference_file not in manifest["files"]:
            raise ValueError("invalid or unverified reference filename")
        with np.load(directory / reference_file, allow_pickle=False) as arrays:
            reference = unpack_statistics(arrays)
        with np.load(directory / f"{family}.npz", allow_pickle=False) as arrays:
            generated = unpack_statistics(arrays)
            logits = arrays["logits"]
            if logits.shape != (N, 1008) or not np.isfinite(logits).all():
                raise ValueError("invalid cached logits")
            fid = float(fid_statistics_to_metric(reference, generated, False)["frechet_inception_distance"])
            isc = isc_features_to_metric(torch.from_numpy(logits),
                                         record["protocol"]["isc"]["splits"], True,
                                         record["protocol"]["isc"]["shuffle_seed"])
        expected_fid = record["metrics"]["fid"]["value"]
        expected_is = record["metrics"]["inception_score"]["value"]
        score = float(isc["inception_score_mean"])
        # Numerical eigensolvers differ by operating system. This tolerance is
        # much smaller than the stored bootstrap intervals; inputs stay exact.
        if not math.isclose(fid, expected_fid, rel_tol=1e-5, abs_tol=1e-4):
            raise ValueError(f"{family} FID differs: {fid} vs {expected_fid}")
        if not math.isclose(score, expected_is, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"{family} IS differs: {score} vs {expected_is}")
        print(f"{family}: FID={fid:.8f}, IS={score:.8f}; final reported point metrics reproduced")
    if len(set(comparisons)) != 1:
        raise ValueError("the two reported protocols are not comparable")
    print("Scope: cached final model Inception statistics/logits; no image regeneration or bootstrap rerun.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--source", type=Path, required=True)
    export.add_argument("--output", type=Path, default=ROOT / "evaluation_evidence")
    export.add_argument("--ddpm-source", type=Path, help="new DDPM-only evaluation; reuse VAE from --source")
    verify = commands.add_parser("verify")
    verify.add_argument("--evidence", type=Path, default=ROOT / "evaluation_evidence")
    args = parser.parse_args()
    if args.command == "export":
        export_evidence(args.source, args.output, args.ddpm_source)
    else:
        reproduce(args.evidence)


if __name__ == "__main__":
    main()
