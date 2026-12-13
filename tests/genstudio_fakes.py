"""Tiny checkpoints and an in-memory stand-in for the Supabase client."""
from __future__ import annotations

import json
import re
import uuid
from types import SimpleNamespace

import torch

from api.mnist_ddpm import DDPMConfig, UNet, save_checkpoint as save_ddpm
from api.mnist_vae import MnistVAE, VAEConfig, save_checkpoint as save_vae

VAE_CONFIG = VAEConfig(latent_dim=4, hidden1=16, hidden2=8)
DDPM_CONFIG = DDPMConfig(timesteps=20, base_channels=8, channel_mults=(1,), attention=False)


def write_run_dirs(root) -> dict:
    """Untrained tiny VAE and DDPM with the config/metrics files a real run has."""
    torch.manual_seed(0)
    paths = {f: root / f / "best.pt" for f in ("vae", "ddpm")}
    save_vae(
        paths["vae"], MnistVAE(VAE_CONFIG),
        extra={"best_epoch": 2, "val": {"neg_elbo": 1.5}, "smoke": False},
    )
    raw, ema = UNet(DDPM_CONFIG), UNet(DDPM_CONFIG)  # different weights, to tell them apart
    save_ddpm(
        paths["ddpm"], raw, ema, DDPM_CONFIG,
        extra={"best_epoch": 3, "val_loss_raw": 0.5, "val_loss_ema": 0.4, "smoke": False},
    )
    model_configs = {
        "vae": dict(VAE_CONFIG.__dict__),
        "ddpm": DDPM_CONFIG.__dict__ | {"channel_mults": [1]},
    }
    for family, epoch in (("vae", 2), ("ddpm", 3)):
        folder = paths[family].parent
        config = {
            "seed": 42, "n_train": 8, "n_val": 2, "model_config": model_configs[family],
            "data_dir": "/Users/someone/private/data", "output_dir": "/Users/someone/private",
        }
        (folder / "config.json").write_text(json.dumps(config))
        summary = {"best_epoch": epoch, "epochs_run": epoch, "total_training_seconds": 12.5}
        (folder / "metrics.json").write_text(json.dumps({"summary": summary}))
    return paths


class ApiError(Exception):
    def __init__(self, code):
        super().__init__(f"fake database error {code}")
        self.code = code


class _Query:
    def __init__(self, fake, name):
        self.fake, self.name = fake, name
        self.filters, self.orders, self.window = [], [], None
        self.columns, self.row = "*", None

    def select(self, columns, count=None):
        self.columns = columns
        return self

    def insert(self, row):
        self.row = dict(row)
        return self

    def eq(self, column, value):
        self.filters.append((column, lambda v: v == value))
        return self

    def in_(self, column, values):
        self.filters.append((column, lambda v: v in values))
        return self

    def order(self, column, desc=False):
        self.orders.append((column, desc))
        return self

    def limit(self, n):
        self.window = (0, n)
        return self

    def range(self, first, last):
        self.window = (first, last + 1)
        return self

    def execute(self):
        rows = self.fake.tables[self.name]
        if self.row is not None:
            row = {"created_at": self.fake.now(), **self.row}
            row.setdefault("id", len(rows) + 1)
            rows.append(row)
            return SimpleNamespace(data=[row])

        def value(row, column):
            if "->>" in column:
                outer, inner = column.split("->>")
                return (row.get(outer) or {}).get(inner)
            return row.get(column)

        found = [r for r in rows if all(test(value(r, c)) for c, test in self.filters)]
        for column, desc in reversed(self.orders):
            found.sort(key=lambda r: r[column], reverse=desc)
        total = len(found)
        if self.window:
            found = found[slice(*self.window)]
        found = [dict(r) for r in found]
        if self.name == "samples" and re.search(r"runs\(", self.columns):
            for r in found:
                r["runs"] = next((dict(x) for x in self.fake.tables["runs"] if x["id"] == r["run_id"]), None)
                r["provenance_manifests"] = next(
                    (dict(m) for m in self.fake.tables["provenance_manifests"] if m["sample_id"] == r["id"]), None
                )
        return SimpleNamespace(data=found, count=total)


class FakeSupabase:
    def __init__(self):
        self.tables = {
            name: [] for name in ("runs", "samples", "provenance_manifests", "reconstruction_inputs", "datasets")
        }
        self.rpc_calls = 0
        self.rpc_failures: dict[int, str] = {}  # call number -> "lost_reply" or "down"
        self._clock = 0

    def now(self):
        self._clock += 1
        return f"2026-01-01T00:00:{self._clock % 60:02d}.{self._clock:06d}+00:00"

    def table(self, name):
        return _Query(self, name)

    def add_run(self, **row):
        return self.table("runs").insert(row).execute().data[0]

    def rpc(self, name, params):
        def execute():
            self.rpc_calls += 1
            failure = self.rpc_failures.get(self.rpc_calls)
            if failure == "down":
                raise ApiError("PGRST000")
            sample_id = params["p_sample_id"]
            if not any(s["id"] == sample_id for s in self.tables["samples"]):  # idempotent, like 003
                uuid.UUID(sample_id)
                self.tables["samples"].append(
                    {
                        "id": sample_id,
                        "run_id": params["p_run_id"],
                        "sample_hash": params["p_sample_hash"],
                        "generation_seed": params["p_generation_seed"],
                        "denoising_steps_or_latent_summary": params["p_summary"],
                        "thumbnail_b64": params["p_thumbnail_b64"],
                        "created_at": self.now(),
                    }
                )
                envelope = params["p_signed_manifest"]
                self.tables["provenance_manifests"].append(
                    {
                        "sample_id": sample_id,
                        "signed_manifest_json": envelope,
                        "signature_alg": envelope["signature_alg"],
                        "signed_at": envelope["payload"]["created_at"],
                    }
                )
            if failure == "lost_reply":
                raise TimeoutError("reply lost after commit")
            return SimpleNamespace(data=sample_id)

        return SimpleNamespace(execute=execute)
