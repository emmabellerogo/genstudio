"""Register trained MNIST checkpoints as rows in ``runs``. Run by hand.

    .venv/bin/python -m api.register_models vae ddpm --dry-run   # prints rows, no database
    .venv/bin/python -m api.register_models vae ddpm             # writes to Supabase

The row is built from the checkpoint and the ``config.json`` / ``metrics.json``
beside it, which must agree. FID and IS are left null until evaluated. A checkpoint
is identified by its SHA-256: if a run with that family and hash exists it is
reused, never duplicated (migration 005 also enforces this in the database).

``runs`` is publicly readable, so only the settings listed in ``CONFIG_KEYS`` are
stored: local paths in config.json are never uploaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

from api.model_registry import DATASET, FAMILIES, REPO_ROOT, read_checkpoint_bytes

DEFAULT_CHECKPOINTS = {f: REPO_ROOT / "artifacts" / f"mnist_{f}" / "full" / "best.pt" for f in FAMILIES}
UNIQUE_VIOLATION = "23505"

CONFIG_KEYS = {
    "vae": (
        "seed", "batch_size", "lr", "max_epochs", "latent_dim", "beta", "patience", "min_delta",
        "resolved_device", "torch_version", "model_config", "selection_metric",
    ),
    "ddpm": (
        "seed", "val_seed", "batch_size", "lr", "max_epochs", "ema_decay", "grad_clip", "select_on",
        "patience", "min_delta", "resolved_device", "torch_version", "model_config",
        "n_parameters", "selection_metric",
    ),
}


class RegistrationError(RuntimeError):
    pass


def build_registration(family: str, checkpoint: Path) -> dict:
    """``{model_family, hyperparameters, training_duration}`` from the files on disk."""
    import io

    import torch

    checkpoint = Path(checkpoint)
    try:
        data, sha256 = read_checkpoint_bytes(checkpoint)
        config = json.loads((checkpoint.parent / "config.json").read_text())
        metrics = json.loads((checkpoint.parent / "metrics.json").read_text())
        payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        saved, extra = payload["model_config"], payload["extra"]
        summary = metrics["summary"]
        duration = float(summary["total_training_seconds"])
        epochs_run = int(summary["epochs_run"])
    except Exception as exc:
        raise RegistrationError(
            f"cannot read {checkpoint.name} with config.json and metrics.json beside it ({type(exc).__name__})"
        ) from exc

    if config.get("smoke") or extra.get("smoke"):
        raise RegistrationError("this is a smoke-test run, not a trained model")
    if (family == "ddpm") != ("ema_state_dict" in payload):
        raise RegistrationError(f"this checkpoint is not a {family} checkpoint")
    normalise = lambda d: json.loads(json.dumps(d))  # tuples -> lists
    if normalise(saved) != normalise(config.get("model_config")):
        raise RegistrationError("config.json does not describe this checkpoint's architecture")
    if extra.get("best_epoch") != summary.get("best_epoch"):
        raise RegistrationError("metrics.json and the checkpoint disagree on the best epoch")

    training_metrics = {"best_epoch": extra["best_epoch"], "epochs_run": epochs_run}
    if family == "vae":
        training_metrics["units"] = "nats per image"
        training_metrics["validation"] = extra["val"]
    else:
        training_metrics["units"] = "noise-prediction MSE"
        training_metrics["validation"] = {
            "loss_raw": extra["val_loss_raw"], "loss_ema": extra["val_loss_ema"],
        }
    hyperparameters = {
        **{k: config[k] for k in CONFIG_KEYS[family] if k in config},
        "checkpoint_sha256": sha256,
        "dataset": DATASET,
        "dataset_details": {
            "image_shape": [1, 28, 28],
            "n_train": config.get("n_train"),
            "n_val": config.get("n_val"),
            "split_seed": config.get("seed"),
            "test_set": "official 10,000 images, not used for training or selection",
        },
        "training_metrics": training_metrics,
    }
    if family == "ddpm" and config.get("resumes"):
        # Resume preserves the original config file. The finished metrics summary
        # and explicit resume history describe the effective stopping settings.
        hyperparameters["initial_training_settings"] = {
            k: config[k] for k in ("max_epochs", "patience", "min_delta") if k in config
        }
        hyperparameters["resume_history"] = [
            {k: item[k] for k in ("from_epoch", "max_epochs", "device") if k in item}
            for item in config["resumes"]
        ]
        final_resume = config["resumes"][-1]
        if "max_epochs" in final_resume:
            hyperparameters["max_epochs"] = final_resume["max_epochs"]
        stopping = summary.get("early_stopping") or {}
        for key in ("patience", "min_delta"):
            if key in stopping:
                hyperparameters[key] = stopping[key]
        training_metrics["stopped_early"] = summary.get("stopped_early")
        training_metrics["early_stopping"] = stopping
    return {"model_family": family, "hyperparameters": hyperparameters, "training_duration": duration}


def register(row: dict, database) -> tuple[int, bool]:
    """``(run_id, created)``. Safe to repeat."""
    family, sha256 = row["model_family"], row["hyperparameters"]["checkpoint_sha256"]

    def existing() -> Optional[int]:
        found = database.find_runs_by_checkpoint(family, sha256)
        if len(found) > 1:
            ids = ", ".join(str(r["id"]) for r in found)
            raise RegistrationError(f"several {family} runs already have this checkpoint (ids {ids}); resolve by hand")
        if found and (found[0].get("hyperparameters") or {}).get("dataset") != row["hyperparameters"]["dataset"]:
            raise RegistrationError(f"run {found[0]['id']} has this checkpoint but a different dataset")
        return found[0]["id"] if found else None

    run_id = existing()
    if run_id is not None:
        return run_id, False
    try:
        return database.insert_model_run(**row)["id"], True
    except Exception as exc:
        if getattr(exc, "code", None) == UNIQUE_VIOLATION:  # registered concurrently
            run_id = existing()
            if run_id is not None:
                return run_id, False
        raise RegistrationError(
            f"the insert failed ({type(exc).__name__}, code={getattr(exc, 'code', None)}); "
            "it is safe to run this command again"
        ) from exc


def _env_path(path: Path) -> str:
    path = Path(path).resolve()
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("families", nargs="+", choices=FAMILIES)
    parser.add_argument("--vae-checkpoint", type=Path, default=DEFAULT_CHECKPOINTS["vae"])
    parser.add_argument("--ddpm-checkpoint", type=Path, default=DEFAULT_CHECKPOINTS["ddpm"])
    parser.add_argument("--dry-run", action="store_true", help="print the rows; do not contact the database")
    args = parser.parse_args(argv)
    paths = {"vae": args.vae_checkpoint, "ddpm": args.ddpm_checkpoint}
    families = list(dict.fromkeys(args.families))
    try:
        rows = {f: build_registration(f, paths[f]) for f in families}  # all valid before any write
        if args.dry_run:
            print(json.dumps(rows, indent=2))
            return
        from api import db  # loads .env

        lines = []
        for family in families:
            run_id, created = register(rows[family], db)
            print(f"# {family}: {'registered new' if created else 'already registered as'} run {run_id}")
            block = [
                f"GENSTUDIO_{family.upper()}_CHECKPOINT={_env_path(paths[family])}",
                f"GENSTUDIO_{family.upper()}_RUN_ID={run_id}",
            ]
            print("\n".join(block))
            lines += block
    except RegistrationError as exc:
        raise SystemExit(str(exc))
    except Exception as exc:  # no URLs or credentials in the message
        raise SystemExit(f"database unavailable or not configured ({type(exc).__name__}); safe to run again")
    print(f"\nAdd these {len(lines)} lines to .env (or the Render environment).")


if __name__ == "__main__":
    main()
