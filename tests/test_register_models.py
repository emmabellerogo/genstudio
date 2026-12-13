"""Registration CLI, against an in-memory database."""
from __future__ import annotations

import json

import pytest

from api.register_models import RegistrationError, build_registration, main, register
from tests.genstudio_fakes import ApiError, FakeSupabase, write_run_dirs


class Database:
    """The two ``api.db`` calls registration makes."""

    def __init__(self):
        self.rows = []

    def find_runs_by_checkpoint(self, family, sha256):
        return [
            r for r in self.rows
            if r["model_family"] == family and r["hyperparameters"]["checkpoint_sha256"] == sha256
        ]

    def insert_model_run(self, **row):
        self.rows.append({"id": len(self.rows) + 1, **row})
        return self.rows[-1]


@pytest.fixture
def paths(tmp_path):
    return write_run_dirs(tmp_path)


def test_row_uses_actual_values_and_leaks_no_paths(paths):
    for family, path in paths.items():
        row = build_registration(family, path)
        assert row["training_duration"] == 12.5 and "fid" not in row and "is_score" not in row
        hyper = row["hyperparameters"]
        assert hyper["dataset"] == "mnist" and len(hyper["checkpoint_sha256"]) == 64
        assert "/Users/" not in json.dumps(row) and str(path.parent) not in json.dumps(row)


def test_registering_twice_reuses_the_run(paths):
    database = Database()
    row = build_registration("vae", paths["vae"])
    assert register(row, database) == (1, True)
    assert register(row, database) == (1, False)
    assert len(database.rows) == 1


def test_concurrent_registration_resolves_to_the_winner(paths):
    database = Database()
    row = build_registration("vae", paths["vae"])
    insert = database.insert_model_run

    def lose_the_race(**values):
        insert(**values)
        raise ApiError("23505")

    database.insert_model_run = lose_the_race
    assert register(row, database) == (1, False)


def test_existing_duplicates_are_not_guessed_between(paths):
    database = Database()
    row = build_registration("vae", paths["vae"])
    database.insert_model_run(**row), database.insert_model_run(**row)
    with pytest.raises(RegistrationError, match="several"):
        register(row, database)


@pytest.mark.parametrize(
    "filename,change",
    [
        ("config.json", {"smoke": True}),
        ("config.json", {"model_config": {"latent_dim": 5}}),
        ("metrics.json", {"summary": {"best_epoch": 9, "epochs_run": 9, "total_training_seconds": 1}}),
    ],
)
def test_inconsistent_or_smoke_runs_are_refused(paths, filename, change):
    path = paths["vae"].parent / filename
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    with pytest.raises(RegistrationError):
        build_registration("vae", paths["vae"])


def test_wrong_family_is_refused(paths):
    with pytest.raises(RegistrationError):
        build_registration("ddpm", paths["vae"])


def test_dry_run_never_touches_the_database(paths, capsys, monkeypatch):
    import api.register_models as cli

    monkeypatch.setattr(cli, "register", lambda *a: pytest.fail("dry run wrote"))
    main(["vae", "ddpm", "--dry-run", "--vae-checkpoint", str(paths["vae"]),
          "--ddpm-checkpoint", str(paths["ddpm"])])
    assert set(json.loads(capsys.readouterr().out)) == {"vae", "ddpm"}


def test_query_helpers_filter_by_checkpoint(paths, monkeypatch):
    from api import db

    fake = FakeSupabase()
    monkeypatch.setattr(db, "get_client", lambda: fake)
    row = build_registration("vae", paths["vae"])
    assert register(row, db) == (1, True) and register(row, db) == (1, False)
